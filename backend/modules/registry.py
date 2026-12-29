"""Registre des modules « tableau de données » (un module = un jeu de données du groupe).

Un module est un dossier `backend/modules/<id>/` qui contient :
    module.json   : titre, classes, variables du formulaire (schéma), modèle déployé, exemples de texte
    data.csv      : le jeu de travail (variables + colonne cible)
    results.json  : résultats des 16 modèles (fabriqué par `tools/build_results.py`)

Le backend découvre tout seul les dossiers : pour AJOUTER UNE PARTIE, il suffit de déposer un nouveau dossier
(voir `backend/modules/README_MODULE.md`). Aucun code à modifier, ni côté Python, ni côté Angular.

Routes (toutes sous /api/modules) :
    GET  /api/modules                 liste des modules + chiffres clés
    GET  /api/modules/{id}            fiche du module (formulaire, exemples, notes sur les données)
    GET  /api/modules/{id}/results    comparaison des 16 modèles, statistiques, matrices de confusion, importances
    POST /api/modules/{id}/predict    prédiction d'un patient : avis du modèle déployé + avis des 16 modèles
"""
from __future__ import annotations

import json
import math
import sys
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sklearn.base import clone
from sklearn.pipeline import Pipeline

MODULES_DIR = Path(__file__).resolve().parent
# les modèles sauvegardés contiennent des classes de ml_kit.py : il doit être importable sous ce nom
if str(MODULES_DIR) not in sys.path:
    sys.path.insert(0, str(MODULES_DIR))

DISCLAIMER = "Educational research prototype. Not a clinical diagnostic tool."
router = APIRouter(prefix="/api/modules", tags=["modules"])


class PredictRequest(BaseModel):
    features: dict[str, float | int | None]


class Module:
    """Un module chargé depuis son dossier. Les modèles sont entraînés à la demande (puis mis en cache)."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.meta: dict[str, Any] = json.loads((folder / "module.json").read_text(encoding="utf-8"))
        self.id: str = self.meta["id"]
        results_path = folder / "results.json"
        self.results: dict[str, Any] | None = (
            json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else None
        )
        if self.results and self.meta.get("builder", {}).get("type") == "study":
            benchmark = folder / "benchmark.json"
            if benchmark.is_file():
                self.results["holdout"].update(json.loads(benchmark.read_text(encoding="utf-8")))
        self._models: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self.features: list[dict[str, Any]] = self.meta["features"]
        self.columns = [f["name"] for f in self.features]

    # ------------------------------------------------------------------ modèles
    @property
    def cache_file(self) -> Path:
        return self.folder / ".cache" / f"models_sklearn_{sklearn.__version__}.joblib"

    def models(self) -> dict[str, Any]:
        with self._lock:
            if self._models is None:
                self._models = self._load_or_train()
            return self._models

    def _load_or_train(self) -> dict[str, Any]:
        kind = self.meta.get("builder", {}).get("type")
        if kind in ("heart", "study", "diabetes"):
            saved = joblib.load(self.folder / f"{kind}.joblib")
            if saved["version"] != sklearn.__version__:
                raise RuntimeError("Rebuild the saved pipelines with the pinned sklearn version")
            return saved["models"]
        if self.cache_file.is_file():
            try:
                return joblib.load(self.cache_file)
            except Exception:  # version incompatible, fichier abîmé...
                self.cache_file.unlink(missing_ok=True)
        models = self._train_all()
        self.cache_file.parent.mkdir(exist_ok=True)
        joblib.dump(models, self.cache_file)
        return models

    def _train_all(self) -> dict[str, Any]:
        """Entraîne chaque modèle sur TOUT le jeu, avec le réglage final enregistré dans results.json."""
        builder = self.meta.get("builder", {})
        if builder.get("type") == "python":  # module avec son propre code : build.py -> build_models(folder)
            import importlib.util

            spec = importlib.util.spec_from_file_location(f"module_{self.id}_build", self.folder / builder["file"])
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            return mod.build_models(self.folder)

        import ml_kit as kit  # builder par défaut : les 16 variantes du groupe

        key = builder["key"]
        X, y = kit.charger_jeu(key)
        assert list(X.columns) == self.columns, "Les variables de module.json doivent suivre l'ordre de data.csv"
        params = {m["name"]: m["params_final"] for m in (self.results or {}).get("models", [])}
        models = {}
        for name, (est, _grid, _default) in kit.variantes().items():
            pipe = Pipeline([("pre", kit.pretraitement(key, self.columns)), ("modele", clone(est))])
            pipe.set_params(**{f"modele__{k}": v for k, v in params.get(name, {}).items()})
            models[name] = pipe.fit(X, y)
        return models

    # ------------------------------------------------------------------ prédiction
    def validate(self, values: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
        unknown = set(values) - set(self.columns)
        if unknown:
            raise ValueError(f"Unknown features: {sorted(unknown)}")
        row: dict[str, float] = {}
        missing: list[str] = []
        for f in self.features:
            v = values.get(f["name"])
            if v is None:
                if f.get("required"):
                    raise ValueError(f"Missing feature: {f['label']}")
                missing.append(f["name"])
                row[f["name"]] = np.nan
                continue
            if isinstance(v, bool) or not math.isfinite(float(v)):
                raise ValueError(f"Invalid value for {f['label']}")
            v = float(v)
            if f["type"] == "choice":
                if not any(math.isclose(v, float(o["value"]), abs_tol=1e-9) for o in f["options"]):
                    raise ValueError(f"{f['label']}: value {v:g} is not one of the allowed options")
            elif not f["min"] <= v <= f["max"]:
                raise ValueError(f"{f['label']} must be between {f['min']:g} and {f['max']:g}")
            row[f["name"]] = v
        filled = len(self.columns) - len(missing)
        if filled < self.meta.get("min_filled", 1):
            raise ValueError(f"Please fill at least {self.meta['min_filled']} fields (only {filled} given).")
        return pd.DataFrame([row], columns=self.columns), missing

    def predict(self, values: dict[str, Any]) -> dict[str, Any]:
        X, missing = self.validate(values)
        models = self.models()
        deployed = self.meta["deployed_model"]
        class_names = {c["id"]: c["name"] for c in self.meta["classes"]}
        family = {m["name"]: m["family"] for m in (self.results or {}).get("models", [])}

        votes = []
        for name, pipe in models.items():
            p1 = float(pipe.predict_proba(X)[0, 1])
            votes.append({"name": name, "family": family.get(name, ""), "probability": p1, "class_id": int(p1 >= 0.5)})
        if self.meta.get("builder", {}).get("type") == "study":
            from services.tabpfn_client import probability
            p_tab = probability(self.id, X.iloc[0].to_dict())
            votes.append({"name": "TabPFN", "family": family["TabPFN"],
                          "probability": p_tab, "class_id": int(p_tab >= 0.5)})
            weights = self.results["holdout"]["weights"]
            blend = sum(weights[v["name"]] * v["probability"] for v in votes)
            votes.append({"name": deployed, "family": family[deployed],
                          "probability": blend, "class_id": int(blend >= 0.5)})
        main = next((v for v in votes if v["name"] == deployed), None)
        if main is None:  # modele deploye indisponible (bibliotheque bloquee) : on prend le meilleur disponible
            main = votes[0]
            deployed = main["name"]
        p1 = main["probability"]
        by_family: dict[str, list[float]] = {}
        for v in votes:
            by_family.setdefault(v["family"], []).append(v["probability"])
        extra = {}
        if self.results and "holdout" in self.results:
            primary = next(m for m in self.results["models"] if m["name"] == deployed)
            threshold = primary["screening"]["threshold"]
            extra["screening"] = {"threshold": threshold, "class_id": int(p1 >= threshold)}
        return {
            **extra,
            "module": self.id,
            "dataset": self.meta["dataset_name"],
            "model": deployed,
            "prediction": {"class_id": main["class_id"], "disease": class_names[main["class_id"]]},
            "probabilities": sorted(
                [{"class_id": c, "disease": class_names[c], "probability": pr} for c, pr in ((0, 1 - p1), (1, p1))],
                key=lambda d: -d["probability"],
            ),
            "votes": sorted(votes, key=lambda v: -v["probability"]),
            "agreement": {"positive": sum(v["class_id"] == 1 for v in votes), "total": len(votes)},
            "families": [{"family": k, "mean_probability": float(np.mean(v)), "n_models": len(v)} for k, v in by_family.items()],
            "missing_features": missing,
            "disclaimer": DISCLAIMER,
        }

    # ------------------------------------------------------------------ vues JSON
    def summary(self) -> dict[str, Any]:
        r = self.results or {}
        dep = next((m for m in r.get("models", []) if m["name"] == self.meta["deployed_model"]), None)
        if dep and "holdout" in r:
            accuracy, f1 = dep["test"]["accuracy"], dep["test"]["f1"]
        else:
            accuracy = dep["metrics"]["accuracy"]["mean"] if dep else None
            f1 = dep["metrics"]["f1"]["mean"] if dep else None
        return {
            "id": self.id,
            "title": self.meta["title"],
            "subtitle": self.meta.get("subtitle", ""),
            "eyebrow": self.meta.get("eyebrow", ""),
            "nav_label": self.meta.get("nav_label", self.meta["title"]),
            "nav_group": self.meta.get("nav_group", ""),
            "dataset_name": self.meta["dataset_name"],
            "description": self.meta["description"],
            "n_samples": r.get("dataset", {}).get("n"),
            "n_features": len(self.features),
            "n_classes": len(self.meta["classes"]),
            "n_models": len(r.get("models", [])),
            "benchmark_count": len(r.get("holdout", {}).get("benchmark", [])),
            "deployed_model": self.meta["deployed_model"],
            "accuracy": accuracy,
            "f1": f1,
            "majority_baseline": r.get("dataset", {}).get("majority_baseline"),
            **self._kpis(dep, r),
        }

    @staticmethod
    def _kpis(dep, r) -> dict[str, Any]:
        """Modules « foie » : la carte d'accueil montre le ROC-AUC (validation croisée et jeu de test) au lieu de l'accuracy."""
        if dep and "holdout" in r:
            return {"kpis": [{"label": "Test accuracy", "value": dep["test"]["accuracy"]},
                             {"label": "Test F1", "value": dep["test"]["f1"]}]}
        if dep and r.get("primary_metric") == "auc":
            return {"kpis": [{"label": "ROC-AUC, 15-fold CV", "value": dep["metrics"]["auc"]["mean"]},
                             {"label": "ROC-AUC, locked test", "value": (dep.get("test") or {}).get("auc")}]}
        return {}

    def detail(self) -> dict[str, Any]:
        d = {k: v for k, v in self.meta.items() if k != "builder"}
        d["examples"] = (self.results or {}).get("examples", [])
        d["summary"] = self.summary()
        return d


_registry: dict[str, Module] = {}


def load_registry() -> dict[str, Module]:
    """(Re)découvre les modules : tout dossier qui contient un module.json (sauf ceux qui commencent par _)."""
    _registry.clear()
    for folder in sorted(MODULES_DIR.iterdir()):
        if folder.is_dir() and not folder.name.startswith(("_", ".")) and (folder / "module.json").is_file():
            try:
                module = Module(folder)
                _registry[module.id] = module
            except Exception as error:  # un module cassé ne doit pas empêcher les autres de démarrer
                print(f"[modules] {folder.name} ignoré : {error}")
    return _registry


def warm_up() -> None:
    """Entraîne (ou recharge) les modèles de chaque module en tâche de fond, pour que la 1re prédiction soit rapide."""

    def work() -> None:
        for module in _registry.values():
            try:
                module.models()
                print(f"[modules] {module.id} : {len(module.models())} modèles prêts")
            except Exception as error:
                print(f"[modules] {module.id} : entraînement impossible ({error})")

    threading.Thread(target=work, daemon=True).start()


load_registry()
warm_up()


def registry_ids() -> list[str]:
    return list(_registry)


def _clean(value: Any) -> Any:
    """Remplace NaN / infini par None : JSON n'accepte pas ces valeurs."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _get(module_id: str) -> Module:
    module = _registry.get(module_id)
    if module is None:
        raise HTTPException(status_code=404, detail=f"Unknown module: {module_id}")
    return module


@router.get("")
def list_modules():
    return [m.summary() for m in _registry.values()]


@router.get("/{module_id}")
def module_detail(module_id: str):
    return _get(module_id).detail()


@router.get("/{module_id}/results")
def module_results(module_id: str):
    module = _get(module_id)
    if module.results is None:
        raise HTTPException(status_code=404, detail="No results.json for this module yet")
    return _clean({k: v for k, v in module.results.items() if k != "oof_probability_deployed"})


@router.post("/{module_id}/predict")
def module_predict(module_id: str, request: PredictRequest):
    try:
        return _get(module_id).predict(request.features)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
