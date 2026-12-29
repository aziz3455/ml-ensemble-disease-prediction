"""Build the diabetes demo pipelines separately from the notebook CV tables."""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_heart import ROOT, score, write_json

SEED = 42


def folds(frame, labels):
    # Different labels can share the same questionnaire, even after deduplication.
    groups = frame.groupby(list(frame.columns), dropna=False).ngroup()
    options = dict(n_splits=5, shuffle=True, random_state=SEED)
    if groups.duplicated().any():
        return StratifiedGroupKFold(**options).split(frame, labels, groups)
    return StratifiedKFold(**options).split(frame, labels)


def build(key):
    folder = ROOT / key
    meta = json.loads((folder / "module.json").read_text(encoding="utf-8"))
    benchmark = json.loads((folder / "benchmark.json").read_text(encoding="utf-8"))
    data = pd.read_csv(folder / "data.csv")
    y = data.pop("target")
    if key == "d10":
        data = data.drop(columns="RegularMedicine")
    if list(data) != [field["name"] for field in meta["features"]]:
        raise ValueError(f"{key}: form and dataset do not match")
    train_idx, test_idx = next(folds(data, y))
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    labels, truth = y.iloc[train_idx], y.iloc[test_idx]
    primary = meta["deployed_model"]
    estimators = {"Random Forest": RandomForestClassifier(300, random_state=SEED)}
    if key == "d8":
        estimators["Extra Trees"] = ExtraTreesClassifier(300, random_state=SEED)
    else:
        estimators["Logistic regression"] = LogisticRegression(max_iter=2000)
    models, rows = {}, []
    for name, estimator in estimators.items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)
        models[name] = pipe.fit(train, labels)
        probability = pipe.predict_proba(test)[:, 1]
        fpr, tpr, _ = roc_curve(truth, probability)
        family = "reference" if name == "Logistic regression" else "bagging"
        row = dict(name=name, family=family, test=score(truth, probability, .5),
                   roc=list(zip(fpr.tolist(), tpr.tolist())))
        if name == primary:
            oof = cross_val_predict(pipe, train, labels, cv=folds(train, labels),
                                    method="predict_proba")[:, 1]
            # Highest cutoff that retains at least 85% of training positives.
            positives = np.sort(oof[labels.to_numpy() == 1])
            threshold = positives[len(positives) - int(np.ceil(.85 * len(positives)))]
            row["screening"] = score(truth, probability, threshold)
            print(key, len(test), name, row["test"], row["screening"])
        rows.append(row)

    examples = []
    scores = pd.Series(models[primary].predict_proba(test)[:, 1], index=test.index)
    for cls, predicted in [(0, 0), (1, 1), (0, 1), (1, 0)]:
        matches = truth[(truth == cls) & ((scores >= .5) == predicted)]
        if matches.empty:
            continue
        index = matches.index[0]
        examples.append(dict(title=f"Test row {index + 1}", row=int(index + 1),
                             true_class=cls, note="Examples cover correct and incorrect predictions at 0.50.",
                             held_out_probability=float(scores[index]),
                             values=json.loads(test.loc[index].to_json())))
    missing = data.isna().mean()
    summary = dict(n=len(y), positives=int(y.sum()),
                   majority_baseline=float(y.value_counts(normalize=True).max()),
                   missing_cells=int(data.isna().sum().sum()),
                   missing_by_feature=missing[missing > 0].to_dict())
    protocol = dict(outer=f"First of five stratified folds: {len(train)} train / {len(test)} test (seed 42)",
                    inner="Five training folds for the alternative cutoff. Identical profiles stay together",
                    preprocessing="Median imputation and standardization fitted on training rows only",
                    ci="Not estimated for the live split", positive_class="Diabetes present")
    note = "Notebook means over 5 folds repeated 3 times, ranked by ROC-AUC. These are not live test scores."
    if key == "d10":
        note += " The notebook used 17 inputs including regular medication and did not group matching profiles."
    joblib.dump(dict(version=sklearn.__version__, models=models), folder / "diabetes.joblib", compress=3)
    write_json(folder / "results.json", dict(module=key, deployed_model=primary, dataset=summary,
               examples=examples, protocol=protocol, models=rows,
               holdout=dict(benchmark=benchmark, benchmark_note=note, test_n=len(test),
                            threshold_goal="85% recall on training folds")))


if __name__ == "__main__":
    for dataset in ("d8", "d9", "d10"):
        build(dataset)
