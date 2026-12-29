"""build_liver_results.py : fabrique `results.json` d'un module « foie » (d5, d6, d7) à partir des notebooks de l'ami.

Les chiffres de validation croisée (15 plis par défaut, validation imbriquée à 5 plis, réglages choisis) viennent des
notebooks REJOUÉS (fichier state.pkl). Le script :
  1. reconstruit les mêmes lignes d'entraînement / de test (graine 42) à partir de data.csv ;
  2. ré-entraîne chaque modèle avec liver_kit.py (le code que le backend utilisera) sur l'entraînement et le score sur le
     jeu de test verrouillé ; il COMPARE avec les scores du notebook (écart affiché) ;
  3. calcule IC95 (correction de Nadeau-Bengio), test de Friedman, tests t corrigés + Holm, importances, exemples.

Usage :  python tools/build_liver_results.py d5 <dossier_state> <notebook.ipynb>
"""
import json
import pickle
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

MODULES = Path(__file__).resolve().parents[1] / "backend" / "modules"
sys.path.insert(0, str(MODULES))
import liver_kit as lk  # noqa: E402

K_NB = 0.25
REF = "Logistic Regression (baseline)"
TREE = "Decision Tree (reference)"
MAP = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "auc", "auprc": "auprc"}


def holm(p):
    p = np.array([1.0 if np.isnan(v) else v for v in p])
    order = np.argsort(p)
    m, cur, out = len(p), 0.0, np.empty(len(p))
    for rank, i in enumerate(order):
        cur = max(cur, (m - rank) * p[i])
        out[i] = min(1.0, cur)
    return out


def t_corr(d):
    d = np.asarray(d, float)
    if d.std(ddof=1) == 0:
        return 1.0 if d.mean() == 0 else 0.0
    t = d.mean() / np.sqrt((1 / len(d) + K_NB) * d.var(ddof=1))
    return float(2 * stats.t.sf(abs(t), len(d) - 1))


def ic95(v):
    v = np.asarray(v, float)
    half = stats.t.ppf(0.975, len(v) - 1) * np.sqrt((1 / len(v) + K_NB) * v.var(ddof=1))
    return [float(v.mean() - half), float(v.mean() + half)]


def py(x):
    """JSON propre : numpy -> python, tuples -> listes."""
    if isinstance(x, dict):
        return {str(k): py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [py(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    return x


def grids_from_notebook(nb_path):
    nb = json.load(open(nb_path, encoding="utf-8"))
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and s.lstrip().startswith("grids = {"):
            head = s.split("INNER =")[0]
            ns = {"stacking_models": {"Classical Stacking": 0, "Two-Level Stacking": 0, "Multi-Level Stacking": 0}}
            exec(head, ns)
            return {k: {p.replace("clf__", ""): v for p, v in g.items()} for k, g in ns["grids"].items()}
    raise RuntimeError("grille introuvable")


def main():
    mid, state_dir, nb_path = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    folder = MODULES / mid
    meta, data, _ = lk.load_module(folder)
    spec = lk.SPECS[meta["builder"]["spec"]]
    feats = [f["name"] for f in meta["features"]]
    st = pickle.load(open(state_dir / "state.pkl", "rb"))
    tr, te = st["X_tr"].index, st["X_te"].index
    Xtr, ytr, Xte, yte = data.loc[tr, feats], data.loc[tr, "target"], data.loc[te, feats], data.loc[te, "target"]
    assert (ytr.values == st["y_tr"].values).all() and (yte.values == st["y_te"].values).all(), "split différent du notebook"
    grids = grids_from_notebook(nb_path)
    ann_h, ann_a = st["ann_best"]
    ann_h = list(ann_h) if not np.isscalar(ann_h) else [ann_h]
    ann_grid = {"hidden_layer_sizes": [[8], [16], [16, 8], [32, 16]], "alpha": [0.1, 1.0, 10.0]}

    base = pd.concat([st["base_all"], st["ann_base"]], ignore_index=True)
    tuned = pd.concat([st["tuned"], st["ann_tuned"]], ignore_index=True)
    all_m = lk.all_models(tuple(ann_h), ann_a)
    names = [n for n in all_m]
    family = {n: all_m[n][1] for n in names}

    params = {}
    for n in names:
        if n in lk.ANN_NAMES:
            params[n] = {"hidden_layer_sizes": ann_h, "alpha": ann_a}
        else:
            params[n] = {k.replace("clf__", ""): v for k, v in st["best_params"].get(n, {}).items()}
    params = py(params)
    pseudo = {"models": [{"name": n, "params_final": params[n]} for n in names],
              "ann_settings": {"hidden_layer_sizes": ann_h, "alpha": ann_a}}

    # ---------------------------------------------------------------- jeu de test verrouillé
    t0 = time.time()
    test, conf, probs, fitted = {}, {}, {}, {}
    for n in names:
        pipe = lk.fitted_pipeline(n, spec, pseudo, Xtr, ytr)
        pr = pipe.predict_proba(Xte)[:, 1]
        q = (pr >= 0.5).astype(int)
        test[n] = {"accuracy": accuracy_score(yte, q), "precision": precision_score(yte, q, zero_division=0),
                   "recall": recall_score(yte, q), "f1": f1_score(yte, q), "auc": roc_auc_score(yte, pr),
                   "auprc": average_precision_score(yte, pr), "specificity": recall_score(yte, q, pos_label=0),
                   "balanced_accuracy": balanced_accuracy_score(yte, q)}
        conf[n] = confusion_matrix(yte, q, labels=[0, 1]).tolist()
        probs[n], fitted[n] = pr, pipe
        print(f"[{mid}] test {n:32s} AUC {test[n]['auc']:.3f} ({time.time() - t0:4.0f} s)", flush=True)
    # comparaison avec le notebook
    ref_auc = st["test_res"]["roc_auc"].to_dict()
    ref_auc.update({k: v for k, v in st["ann_test"]["ROC-AUC"].to_dict().items() if k in lk.ANN_NAMES})
    diffs = {n: round(test[n]["auc"] - ref_auc[n], 3) for n in names if n in ref_auc}
    print(f"[{mid}] écart AUC test (liver_kit - notebook) :", {k: v for k, v in diffs.items() if abs(v) > 0.0015} or "aucun > 0.0015")

    # ---------------------------------------------------------------- CV par défaut (15 plis) et validation imbriquée
    allw = base.pivot(index="fold", columns="model", values="roc_auc")[names]
    models = []
    for n in names:
        b = base[base.model == n].sort_values("fold")
        t = tuned[tuned.model == n]
        mdict = {MAP[k]: {"mean": float(b[k].mean()), "sd": float(b[k].std(ddof=1)), "ic95": ic95(b[k])} for k in MAP}
        tuned_d = ({"auc": float(t["roc_auc"].mean()), "accuracy": float(t["accuracy"].mean()), "f1": float(t["f1"].mean()),
                    "balanced_accuracy": float(t["balanced_accuracy"].mean()), "recall": float(t["recall"].mean()),
                    "specificity": float(t["specificity"].mean()), "auprc": float(t["auprc"].mean()), "n_folds": int(len(t))}
                   if len(t) else None)
        g = grids.get(n) if n not in lk.ANN_NAMES else ann_grid
        models.append({
            "id": "".join(c if c.isalnum() else "_" for c in n).strip("_"), "name": n, "family": family[n], "metrics": mdict,
            "fold_accuracy": [float(v) for v in b["accuracy"]], "confusion": conf[n], "repeats": 3,
            "params_final": params[n], "grid": g or {}, "grid_size": int(np.prod([len(v) for v in g.values()])) if g else 1,
            "inner_cv": tuned_d["auc"] if tuned_d else float(mdict["auc"]["mean"]),
            "default_cv": float(mdict["auc"]["mean"]),
            "optimism_points": 0.0, "tuning_seconds": 0.0,
            "tuned": tuned_d, "test": test[n],
        })

    non_ref = [n for n in names if n not in (TREE, REF)]
    deployed = max(non_ref, key=lambda n: next(m for m in models if m["name"] == n)["tuned"]["auc"])
    best = max(names, key=lambda n: allw[n].mean())
    chi2, p_fr = stats.friedmanchisquare(*[allw[n].values for n in names])

    def against(ref):
        others = [n for n in names if n != ref]
        raw = [t_corr(allw[a].values - allw[ref].values) for a in others]
        adj = holm(raw)
        return {a: {"diff_points": float(100 * (allw[a] - allw[ref]).mean()), "p_raw": r, "p_holm": float(h)}
                for a, r, h in zip(others, raw, adj)}

    # ---------------------------------------------------------------- importances (jeu de test, modèle déployé)
    dep = fitted[deployed]
    imp = permutation_importance(dep, Xte, yte, scoring="roc_auc", n_repeats=30, random_state=lk.SEED)
    importance = sorted([{"feature": c, "importance": float(imp.importances_mean[i]), "sd": float(imp.importances_std[i])}
                         for i, c in enumerate(feats)], key=lambda d: -d["importance"])

    # ---------------------------------------------------------------- exemples (probabilités hors-échantillon sur tout le jeu)
    Xall, yall = data[feats], data["target"]
    oof = np.zeros(len(yall))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=lk.SEED).split(Xall, yall):
        m = lk.fitted_pipeline(deployed, spec, pseudo, Xall.iloc[a], yall.iloc[a])
        oof[b] = m.predict_proba(Xall.iloc[b])[:, 1]
    miss = Xall.isna().sum(axis=1).values
    idx = np.arange(len(yall))
    pos, neg = idx[yall.values == 1], idx[yall.values == 0]
    typ_pos = min(pos, key=lambda i: (oof[i] < 0.8, miss[i], -oof[i]))
    typ_neg = min(neg, key=lambda i: (oof[i] > 0.3, miss[i], oof[i]))
    hard = min(idx, key=lambda i: abs(oof[i] - 0.5))

    def row(i, title, note):
        return {"title": title, "note": note, "row": int(i), "true_class": int(yall.iloc[i]), "held_out_probability": float(oof[i]),
                "values": {c: (None if pd.isna(Xall.iloc[i][c]) else float(Xall.iloc[i][c])) for c in feats}}

    real = "Real row of the dataset; probability given when it was held out of training (5-fold)."
    examples = [row(typ_pos, meta["examples_text"]["positive"], real), row(typ_neg, meta["examples_text"]["negative"], real),
                row(hard, "Hardest case of the dataset", real)]

    pt = float(yte.mean())
    results = {
        "examples": examples, "module": mid, "deployed_model": deployed, "best_model": best, "primary_metric": "auc",
        "ann_settings": {"hidden_layer_sizes": ann_h, "alpha": ann_a},
        "protocol": {
            "outer": "5 folds x 3 repeats (15 folds, same for every model) on the 80 % training part, seed 42; models with their default settings",
            "inner": "3-fold GridSearchCV on ROC-AUC inside a nested cross-validation with 5 outer folds; the final settings come from a search on the whole training part",
            "preprocessing": ("median imputation, log1p on the skewed columns, standardisation" if spec["kind"] != "none"
                              else "median imputation and standardisation for numbers, most-frequent imputation and one-hot encoding for categories")
                             + "; ratios between blood tests are computed in the pipeline; all fitted on the training part of each fold only",
            "ci": "95 % interval with Nadeau-Bengio correction (variance factor 1/n + 0.25), on the 15 default-setting folds",
            "positive_class": meta["classes"][1]["name"], "folds": 15, "cv_name": "the repeated cross-validation (5 folds x 3 repeats)",
            "ranking_metric": "ROC-AUC", "selection": "the deployed model has the best nested-CV ROC-AUC among the non-reference models (chosen on training data only)"},
        "dataset": {"n": int(len(yall)), "positives": int(yall.sum()), "majority_baseline": float(max(yall.mean(), 1 - yall.mean())),
                    "missing_cells": int(Xall.isna().sum().sum()),
                    "missing_by_feature": {c: float(Xall[c].isna().mean()) for c in feats if Xall[c].isna().any()},
                    "cv_n": int(len(ytr))},
        "test_set": {"n": int(len(yte)), "positives": int(yte.sum()), "majority_baseline": float(max(pt, 1 - pt)),
                     "note": "Locked 20 % of the rows, used once at the end. Models fitted on the training part with their final settings."},
        "models": models,
        "stats": {"friedman": {"chi2": float(chi2), "p": float(p_fr), "n_models": len(names), "n_folds": 15},
                  "reference": REF, "vs_reference": against(REF), "vs_best": against(best), "metric": "ROC-AUC"},
        "importance": importance,
        "oof_probability_deployed": [float(v) for v in oof],
        "notebook_tables_note": "CV tables replayed from the group's notebooks (state.pkl); test scores re-computed with liver_kit.py",
    }
    results = py(results)
    (folder / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    meta["deployed_model"] = deployed
    dm = next(m for m in models if m["name"] == deployed)
    meta["data_notes"] = [n for n in meta["data_notes"] if not n.startswith("Deployed model:")] + [
        f"Deployed model: {deployed}. It has the best nested-CV ROC-AUC ({dm['tuned']['auc']:.3f}) among the models "
        f"other than the references, chosen on training data only; its score on the locked test set is {dm['test']['auc']:.3f}."]
    (folder / "module.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{mid}] écrit results.json | déployé : {deployed} | meilleur AUC 15 plis : {best} | notebook sel={st.get('sel')} ann_sel={st.get('ann_sel')}")


if __name__ == "__main__":
    main()
