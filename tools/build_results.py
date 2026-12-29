"""build_results.py : fabrique `results.json` d'un module (ce que la page « Comparison » affiche).

Ce que fait le script, pour un module (ex. fusion ou d14) :
  1. lit les JSON du réglage (un par modèle, produits par `lancer_reglage.py` du groupe) ;
  2. REJOUE les 10 plis externes (5 plis x 2 répétitions, graine 42) avec le réglage choisi dans chaque pli,
     pour récupérer les prédictions -> matrices de confusion, probabilités hors-échantillon, importance des variables ;
  3. VÉRIFIE qu'on retrouve exactement l'accuracy de chaque pli enregistrée dans les JSON (sinon le script s'arrête) ;
  4. calcule IC95 (correction de Nadeau-Bengio), test de Friedman, tests t corrigés + Holm contre la référence.

Usage :
    python tools/build_results.py fusion --tuning ../rendu_final/resultats/fusion
    python tools/build_results.py d14    --tuning ../rendu_final/resultats/d14
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

MODULES = Path(__file__).resolve().parents[1] / "backend" / "modules"
sys.path.insert(0, str(MODULES))
import ml_kit as kit  # noqa: E402

METRIQUES = ["accuracy", "precision", "recall", "f1", "auc", "auprc"]
K_NB = 0.25  # rapport test/entraînement d'un pli externe 5 plis = 1/4 (Nadeau & Bengio, 2003)

FAMILLE = {
    "Classical bagging": "bagging", "Random forest": "bagging", "Extra trees": "bagging", "Dagging": "bagging",
    "Random subspace": "bagging", "Classical boosting": "boosting", "AdaBoost": "boosting", "CatBoost": "boosting",
    "XGBoost": "boosting", "LightGBM": "boosting", "LogitBoost": "boosting", "Classical stacking": "stacking",
    "Two-level stacking": "stacking", "Multi-level stacking": "stacking", "Decision tree": "tree",
    "Régression logistique (référence)": "reference",
}
REFERENCE = "Régression logistique (référence)"


def slug(nom):
    return "".join(c if c.isalnum() else "_" for c in nom.replace("é", "e")).strip("_")


def holm(pvals):
    """Correction de Holm (pas à pas descendant) ; NaN -> 1."""
    p = np.array([1.0 if np.isnan(v) else v for v in pvals])
    ordre = np.argsort(p)
    m = len(p)
    out = np.empty(m)
    courant = 0.0
    for rang, i in enumerate(ordre):
        courant = max(courant, (m - rang) * p[i])
        out[i] = min(1.0, courant)
    return out


def t_corrige(d):
    """Test t apparié corrigé (Nadeau & Bengio) sur les différences par pli."""
    d = np.asarray(d, float)
    if d.std(ddof=1) == 0:  # mêmes scores dans tous les plis : aucune différence (p = 1), ou différence constante (p = 0)
        return 1.0 if d.mean() == 0 else 0.0
    t = d.mean() / np.sqrt((1 / len(d) + K_NB) * d.var(ddof=1))
    return float(2 * stats.t.sf(abs(t), len(d) - 1))


def ic95(v):
    v = np.asarray(v, float)
    demi = stats.t.ppf(0.975, len(v) - 1) * np.sqrt((1 / len(v) + K_NB) * v.var(ddof=1))
    return [float(v.mean() - demi), float(v.mean() + demi)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module", help="nom du dossier dans backend/modules/ (ex. fusion, d14)")
    ap.add_argument("--tuning", required=True, help="dossier des JSON du réglage (un par modèle)")
    ap.add_argument("--deploye", help="nom du modèle déployé (défaut : celui de module.json)")
    args = ap.parse_args()

    dossier = MODULES / args.module
    meta = json.loads((dossier / "module.json").read_text(encoding="utf-8"))
    cle = meta["builder"]["key"]  # clé du jeu dans ml_kit.JEUX / ml_kit.DOSSIERS
    deploye = args.deploye or meta["deployed_model"]

    X, y = kit.charger_jeu(cle)
    V = kit.variantes()
    tuning = {p.stem: json.loads(p.read_text()) for p in Path(args.tuning).glob("*.json")}
    ext = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=kit.SEED)
    plis_idx = list(ext.split(X, y))
    n_rep = 2

    modeles, oof_deploye = [], None
    imp_deploye = None
    t0 = time.time()
    for nom, (est, _grille, _defaut) in V.items():
        j = tuning[slug(nom)]
        assert j["variante"] == nom, (j["variante"], nom)
        conf = np.zeros((2, 2), int)
        proba_oof = np.zeros(len(y))
        imp_plis = []
        for k, (tr, te) in enumerate(plis_idx):
            pipe = Pipeline([("pre", kit.pretraitement(cle, list(X.columns))), ("modele", clone(est))])
            pipe.set_params(**{f"modele__{c}": v for c, v in j["params_par_pli"][k].items()})
            pipe.fit(X.iloc[tr], y.iloc[tr])
            proba = pipe.predict_proba(X.iloc[te])[:, 1]
            pred = (proba >= 0.5).astype(int)
            acc = float((pred == y.iloc[te].values).mean())
            attendu = j["plis"][k]["accuracy"]
            assert abs(acc - attendu) < 1e-9, f"{nom} pli {k} : {acc} != {attendu} (versions de bibliothèques ?)"
            conf += confusion_matrix(y.iloc[te], pred, labels=[0, 1])
            proba_oof[te] += proba / n_rep
            if nom == deploye:
                r = permutation_importance(pipe, X.iloc[te], y.iloc[te], scoring="accuracy", n_repeats=10,
                                           random_state=kit.SEED)
                imp_plis.append(r.importances_mean)
        print(f"[{args.module}] {nom:36s} OK ({time.time() - t0:5.0f} s)", flush=True)

        mat = {m: [p[m] for p in j["plis"]] for m in METRIQUES}
        modeles.append({
            "id": slug(nom), "name": nom, "family": FAMILLE[nom],
            "metrics": {m: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "ic95": ic95(v)}
                        for m, v in mat.items()},
            "fold_accuracy": mat["accuracy"],
            "confusion": conf.tolist(), "repeats": n_rep,
            "params_final": j["params_final"], "grid": j["grille"], "grid_size": int(np.prod([len(v) for v in j["grille"].values()])) if j["grille"] else 1,
            "inner_cv": j["cv_interne_final"], "default_cv": j["cv_defaut"],
            "optimism_points": float(100 * (j["cv_interne_final"] - np.mean(mat["accuracy"]))),
            "tuning_seconds": j["secondes"],
        })
        if nom == deploye:
            oof_deploye = proba_oof
            imp = np.array(imp_plis)
            imp_deploye = [{"feature": c, "importance": float(imp[:, i].mean()), "sd": float(imp[:, i].std(ddof=1))}
                           for i, c in enumerate(X.columns)]
            imp_deploye.sort(key=lambda d: -d["importance"])

    # --- statistiques ---------------------------------------------------------------------------------------------
    acc = {m["name"]: np.array(m["fold_accuracy"]) for m in modeles}
    chi2, p_fr = stats.friedmanchisquare(*acc.values())
    meilleur = max(modeles, key=lambda m: m["metrics"]["accuracy"]["mean"])["name"]

    def contre(ref):
        autres = [m["name"] for m in modeles if m["name"] != ref]
        brut = [t_corrige(acc[a] - acc[ref]) for a in autres]
        corr = holm(brut)
        return {a: {"diff_points": float(100 * (acc[a] - acc[ref]).mean()), "p_raw": b, "p_holm": float(c)}
                for a, b, c in zip(autres, brut, corr)}

    # --- patients d'exemple (vraies lignes, probabilités hors-échantillon du modèle déployé) ---------------------------
    n_reel = kit.JEUX[cle]["n_reel"] or len(y)
    vides = X.isna().sum(axis=1).values
    idx = np.arange(len(y))
    sains = idx[(y.values == 0) & (idx < n_reel)]
    malades = idx[(y.values == 1) & (idx < n_reel)]
    typ_sain = min(sains, key=lambda i: (oof_deploye[i] > 0.1, vides[i], oof_deploye[i]))
    typ_mal = min(malades, key=lambda i: (oof_deploye[i] < 0.9, vides[i], -oof_deploye[i]))
    dur = min(idx[idx < n_reel], key=lambda i: abs(oof_deploye[i] - 0.5))

    def ligne(i, titre, note):
        return {"title": titre, "note": note, "row": int(i), "true_class": int(y.iloc[i]),
                "held_out_probability": float(oof_deploye[i]),
                "values": {c: (None if pd.isna(X.iloc[i][c]) else float(X.iloc[i][c])) for c in X.columns}}

    exemples = [
        ligne(typ_mal, meta["examples_text"]["positive"], "Real row of the dataset, found correctly when held out of training."),
        ligne(typ_sain, meta["examples_text"]["negative"], "Real row of the dataset, found correctly when held out of training."),
        ligne(dur, "Hardest case of the dataset", f"Real row; the deployed model gave it probability {oof_deploye[dur]:.2f} when it was held out of training."),
    ]

    resultats = {
        "examples": exemples,
        "module": args.module, "deployed_model": deploye, "best_model": meilleur,
        "protocol": {"outer": "5 folds x 2 repeats (10 outer folds), seed 42", "inner": "5-fold GridSearchCV on accuracy, ties -> simplest setting",
                     "preprocessing": "impossible values -> NaN, winsorisation 1/99 %, median/mode imputation, Min-Max (fitted on training part only)",
                     "ci": "95 % interval with Nadeau-Bengio correction (variance factor 1/n + 0.25)",
                     "positive_class": meta["classes"][1]["name"], "folds": len(plis_idx)},
        "dataset": {"n": int(len(y)), "positives": int(y.sum()), "majority_baseline": float(max(y.mean(), 1 - y.mean())),
                    "missing_cells": int(X.isna().sum().sum()),
                    "missing_by_feature": {c: float(X[c].isna().mean()) for c in X.columns if X[c].isna().any()}},
        "models": modeles,
        "stats": {"friedman": {"chi2": float(chi2), "p": float(p_fr), "n_models": len(modeles), "n_folds": 10},
                  "reference": REFERENCE, "vs_reference": contre(REFERENCE), "vs_best": contre(meilleur)},
        "importance": imp_deploye,
        "oof_probability_deployed": [float(v) for v in oof_deploye],
        "notebook_tables_note": "tuning JSON copied from lancer_reglage.py of the group",
    }
    (dossier / "results.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=1))
    print("écrit", dossier / "results.json", f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
