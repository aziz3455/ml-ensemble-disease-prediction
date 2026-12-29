"""Regenerate D4/D11 portable component comparisons on the supplied splits."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import sklearn
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from modules.study_models import Sigmoid
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from modules.failure_features import DomainFeatureEngineer as Failure
from modules.retina_features import DomainFeatureEngineer as Retina, make_lr_preprocessor
from train_heart import score, write_json

ROOT = Path(__file__).parent / "modules"
LR, CB = "Logistic regression", "CatBoost"
PREP = ["StandardScaler", "RobustScaler", "Clip_1_99_plus_YeoJohnson"]
D4 = {
    LR: dict(feature_set="all_new", preprocessing="RobustScaler", penalty="l1",
             C=1.0266033041293365, class_weight="balanced"),
    CB: dict(feature_set="clinical_flags", depth=5, learning_rate=0.010209255629812493,
             l2_leaf_reg=9.902951757115124),
}


def data(key):
    folder = ROOT / key
    df = pd.read_parquet(folder / "data.parquet")
    split = json.loads((folder / "splits.json").read_text())
    target = df.pop(split["target"])
    train, test = split["dev_idx"], split["test_idx"]
    if sorted(train + test) != list(range(len(df))) or "time" in df or df.isna().any().any():
        raise ValueError("Unexpected schema or split")
    folds = [(f["train_idx"], f["val_idx"]) for f in split["cv_folds"]]
    if sorted(v for _, val in folds for v in val) != sorted(train) or any(
            sorted(t + v) != sorted(train) for t, v in folds):
        raise ValueError("Invalid development folds")
    return df, target, train, test, folds


def build(key, name, params, groups=()):
    kw = params.copy()
    fs = kw.pop("feature_set")
    engineer = Failure(fs) if key == "d4" else Retina(fs, groups)
    if name == CB:
        return make_pipeline(engineer, CatBoostClassifier(
            **kw, iterations=250 if key == "d4" else 300, thread_count=2,
            verbose=False, allow_writing_files=False, random_state=42))
    l1 = kw.pop("penalty") == "l1"
    prep = make_lr_preprocessor(kw.pop("preprocessing"))
    if key == "d4" and isinstance(prep, sklearn.pipeline.Pipeline):
        prep.steps.insert(1, ("nonconstant", VarianceThreshold()))
    return make_pipeline(engineer, prep, LogisticRegression(
        **kw, solver="liblinear" if l1 else "lbfgs", l1_ratio=1.0 if l1 else 0.0,
        random_state=42, max_iter=3000 if key == "d4" else 2000))


def ablate(x, y, folds):
    def evaluate(fs):
        scores = []
        for tr, val in folds:
            for model in (make_pipeline(make_lr_preprocessor(PREP[2]), LogisticRegression(max_iter=2000, random_state=42)),
                          RandomForestClassifier(n_estimators=200, random_state=42),
                          CatBoostClassifier(verbose=False, random_state=42, thread_count=2, allow_writing_files=False)):
                est = make_pipeline(Retina(fs), model).fit(x.iloc[tr], y.iloc[tr])
                p = est.predict_proba(x.iloc[val])[:, 1]
                scores.append([roc_auc_score(y.iloc[val], p), log_loss(y.iloc[val], p)])
        return np.mean(scores, axis=0)

    baseline = evaluate("raw")
    retained = []
    for fs in ("diffs", "ratios", "zeros", "curve"):
        auc, loss = evaluate(fs) - baseline
        print(fs, auc, loss, flush=True)
        if auc > .001 or loss < -.002:
            retained.append(fs)
    return tuple(retained or ["ratios"])


def tune(name, x, y, groups, seed=42):
    def objective(trial):
        trial.suggest_categorical("feature_set", ["raw", "clean_hybrid", "pruned_engineered"])
        if name == LR:
            trial.suggest_categorical("preprocessing", PREP)
            trial.suggest_float("C", .001, 100., log=True)
            trial.suggest_categorical("penalty", ["l1", "l2"])
        else:
            trial.suggest_int("depth", 3, 8)
            trial.suggest_float("learning_rate", .01, .3, log=True)
            trial.suggest_float("l2_leaf_reg", 1., 10.)
        estimator = build("d11", name, trial.params, groups)
        cv = StratifiedKFold(3, shuffle=True, random_state=seed)
        return cross_val_score(estimator, x, y, cv=cv, scoring="roc_auc", error_score="raise").mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=20)
    return study.best_params


def failure_selection(x, y, train):
    # Reproduce the three local Optuna searches per component in D4 cell 12.
    subset = ["raw", "clean_clinical", "cardiorenal", "clinical_flags", "log_transforms",
              "all_new", "clinical_pair", "clinical_pair_log"]
    configs = []
    for fold, (tr, _) in enumerate(failure_folds(y, train, 9042)):
        config = {}
        for name in (LR, CB):
            def objective(trial):
                trial.suggest_categorical("feature_set", subset)
                if name == LR:
                    trial.suggest_categorical("preprocessing", PREP)
                    trial.suggest_categorical("penalty", ["l1", "l2"])
                    trial.suggest_float("C", .001, 100., log=True)
                    trial.suggest_categorical("class_weight", [None, "balanced"])
                else:
                    trial.suggest_int("depth", 2, 5)
                    trial.suggest_float("learning_rate", .01, .2, log=True)
                    trial.suggest_float("l2_leaf_reg", 2., 15.)
                cv = StratifiedKFold(3, shuffle=True, random_state=9142 + fold)
                model = build("d4", name, trial.params)
                return cross_val_score(model, x.iloc[tr], y.iloc[tr], cv=cv,
                                       scoring="roc_auc", error_score="raise").mean()

            sampler = optuna.samplers.TPESampler(seed=9142 + fold)
            search = optuna.create_study(direction="maximize", sampler=sampler)
            if name == LR:
                search.enqueue_trial(dict(feature_set="raw", preprocessing=PREP[0],
                                          penalty="l2", C=1., class_weight=None))
            search.optimize(objective, n_trials=12)
            config[name] = search.best_params
        configs.append(config)
    return configs


def failure_folds(y, train, seed):
    idx = np.asarray(train)
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    return [(idx[t], idx[v]) for t, v in cv.split(idx, y.iloc[train])]


def retina_folds(x, y, folds, groups):
    params = []
    for k, (tr, _) in enumerate(folds, 1):
        print(f"D11 inner selection {k}/5", flush=True)
        params.append({name: tune(name, x.iloc[tr], y.iloc[tr], groups, 42 + k)
                       for name in (LR, CB)})
    write_json(ROOT / "d11" / "inner.json", params)


def select():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    x, y, train, _, _ = data("d4")
    write_json(ROOT / "d4" / "selection.json", failure_selection(x, y, train))
    x, y, train, _, folds = data("d11")
    groups = ablate(x, y, folds)
    retina_folds(x, y, folds, groups)
    params = {name: tune(name, x.iloc[train], y.iloc[train], groups) for name in (LR, CB)}
    write_json(ROOT / "d11" / "selection.json", dict(groups=groups, params=params))


def weights(matrix, y):
    n = matrix.shape[1]
    solution = minimize(lambda w: log_loss(y, matrix @ w), np.full(n, 1/n),
                        bounds=[(0, 1)] * n, method="SLSQP",
                        constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.x / solution.x.sum()


def export(key):
    folder = ROOT / key
    x, y, train, test, folds = data(key)
    selection = ({"params": D4, "groups": []} if key == "d4" else
                 json.loads((folder / "selection.json").read_text()))
    if key == "d4":
        local = json.loads((folder / "selection.json").read_text())
        folds = failure_folds(y, train, 9042)
    else:
        local = json.loads((folder / "inner.json").read_text())
    models, rows = {}, []
    oof = np.full((len(x), 2), np.nan)
    for column, name in enumerate((LR, CB)):
        def create():
            return build(key, name, selection["params"][name], tuple(selection["groups"]))

        for index, (tr, val) in enumerate(folds):
            estimator = build(key, name, local[index][name], tuple(selection["groups"]))
            estimator.fit(x.iloc[tr], y.iloc[tr])
            oof[val, column] = estimator.predict_proba(x.iloc[val])[:, 1]
        models[name] = create().fit(x.iloc[train], y.iloc[train])
        if key == "d4":
            logits = Sigmoid.logits(oof[:, column])
            for tr, val in failure_folds(y, train, 9073):
                cal = LogisticRegression(max_iter=1000).fit(logits[tr], y.iloc[tr])
                oof[val, column] = cal.predict_proba(logits[val])[:, 1]
            cal = LogisticRegression(max_iter=1000).fit(logits[train], y.iloc[train])
            models[name] = Sigmoid(models[name], cal)

    tab = json.loads((folder / "tabpfn.json").read_text())
    tab_probability = np.asarray(tab.pop("probabilities"))
    if tab_probability.shape != (len(x),) or not np.all((0 <= tab_probability) & (tab_probability <= 1)):
        raise ValueError("Invalid TabPFN prediction vector")
    oof = np.column_stack([oof, tab_probability])
    if key == "d4":
        folds = failure_folds(y, train, 9083)
    meta = np.full(len(x), np.nan)
    for tr, val in folds:
        meta[val] = oof[val] @ weights(oof[tr], y.iloc[tr])
    w = weights(oof[train], y.iloc[train])
    main = "SLSQP Super Learner"
    predictions = {name: model.predict_proba(x.iloc[test])[:, 1] for name, model in models.items()}
    predictions["TabPFN"] = tab_probability[test]
    blend_weights = dict(zip(predictions, w.tolist()))
    predictions[main] = np.column_stack(list(predictions.values())) @ w
    # The first feasible ROC point maximizes specificity, then threshold.
    _, recall, cutoffs = roc_curve(y.iloc[train], meta[train], drop_intermediate=False)
    threshold = float(cutoffs[recall >= .95][0])
    for name, p in predictions.items():
        fpr, tpr, _ = roc_curve(y.iloc[test], p)
        row = dict(name=name, family={LR: "reference", CB: "boosting", "TabPFN": "neural", main: "stacking"}[name],
                   test=score(y.iloc[test], p, .5), roc=list(zip(fpr.tolist(), tpr.tolist())))
        if name == main:
            row["screening"] = score(y.iloc[test], p, threshold)
        rows.append(row)
        print(key, name, row["test"], row.get("screening", ""))
    examples = []
    for label in [0, 1]:
        idx = next(i for i in test if y.iloc[i] == label)
        sample = x.iloc[[idx]]
        examples.append(dict(title=f"Test row {idx + 1}", row=idx + 1, true_class=label,
                             note="From the locked test split.", values=sample.iloc[0].to_dict(),
                             held_out_probability=float(predictions[main][test.index(idx)])))
    protocol = dict(outer=f"Locked split: {len(train)} development / {len(test)} test",
                    inner=("Three-fold local tuning, sigmoid calibration and blend cross-fitting" if key == "d4"
                           else "Five development folds with local three-fold Optuna selection after development-wide feature ablation"),
                    preprocessing=("Clinical ratios, flags, transformations and sigmoid calibration" if key == "d4"
                                   else "Development-only feature ablation and 20 Optuna trials per component; raw probabilities"),
                    ci="Not estimated for this single split",
                    positive_class="Death recorded during follow-up" if key == "d4" else "Retinopathy present")
    dataset = dict(n=len(y), positives=int(y.sum()), majority_baseline=float(y.value_counts(normalize=True).max()),
                   missing_cells=0, missing_by_feature={})
    report = dict(test_n=len(test), benchmark=[], weights=blend_weights, tabpfn=tab,
                  threshold_goal="95% development recall", selection=selection)
    write_json(folder / "results.json", dict(module=key, deployed_model=main, dataset=dataset,
               examples=examples, protocol=protocol, models=rows, holdout=report))
    joblib.dump(dict(version=sklearn.__version__, models=models), folder / "study.joblib", compress=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="Repeat D4 local selection and D11 feature ablation and tuning")
    if parser.parse_args().tune:
        select()
    for dataset_id in ("d4", "d11"):
        export(dataset_id)
