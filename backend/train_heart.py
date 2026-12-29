"""Reproduce the two live heart models and attach the 12-model notebook benchmark."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_predict, train_test_split

from modules.heart import INVALID, PRIMARY, SEED, classifiers, folds, pipeline

ROOT = Path(__file__).resolve().parent / "modules"


def score(y, probability, threshold):
    pred = probability >= threshold
    return dict(threshold=float(threshold), accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred), recall=recall_score(y, pred),
                f1=f1_score(y, pred), auc=roc_auc_score(y, probability),
                confusion=confusion_matrix(y, pred).tolist())


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def build(dataset):
    folder = ROOT / dataset
    benchmark = json.loads((folder / "benchmark.json").read_text(encoding="utf-8"))
    data = pd.read_csv(folder / "data.csv", sep=";")
    data.columns = data.columns.str.strip()
    for key, invalid in INVALID[dataset].items():
        data.loc[data[key] == invalid, key] = np.nan
    if dataset == "d2":
        data["target"] = 1 - data["target"]
    data = data.drop_duplicates().reset_index(drop=True)
    y = data.pop("target")
    train, test, labels, truth = train_test_split(data, y, test_size=.2, stratify=y, random_state=SEED)
    fitted, results = {}, []
    for name, estimator in classifiers().items():
        model = pipeline(dataset, estimator).fit(train, labels)
        fitted[name] = model
        prob = model.predict_proba(test)[:, 1]
        metrics = score(truth, prob, .5)
        fpr, tpr, _ = roc_curve(truth, prob)
        row = dict(name=name, family="reference" if name == PRIMARY else "stacking",
                   test=metrics, roc=list(zip(fpr.tolist(), tpr.tolist())))
        if name == PRIMARY:
            oof = cross_val_predict(model, train, labels, cv=folds(), method="predict_proba")[:, 1]
            grid = np.arange(.20, .61, .01)
            threshold = max(grid, key=lambda t: fbeta_score(labels, oof >= t, beta=2))
            row["screening"] = score(truth, prob, round(float(threshold), 2))
            print(dataset, "F2 operating point", row["screening"])
        results.append(row)
        print(dataset, name, metrics)

    examples = []
    for cls in (0, 1):
        index = truth[truth == cls].index[0]
        sample = test.loc[[index]]
        examples.append(dict(title=f"Test row {index + 1}", row=int(index + 1),
                             true_class=cls, note="From the 20% test split.",
                             held_out_probability=float(fitted[PRIMARY].predict_proba(sample)[0, 1]),
                             values=json.loads(sample.iloc[0].to_json())))
    summary = dict(n=len(y), positives=int(y.sum()), majority_baseline=float(y.value_counts(normalize=True).max()),
                   missing_cells=int(data.isna().sum().sum()), missing_by_feature=data.isna().mean().loc[lambda s: s > 0].to_dict())
    protocol = dict(outer=f"Stratified split: {len(train)} train / {len(test)} test (seed 42)",
                    inner="Notebook C = 0.1; five-fold stacking and out-of-fold F2 threshold search on training rows",
                    preprocessing="Derived categories and heart-rate ratio; median and mode imputation, scaling and one-hot encoding",
                    ci="Not estimated for this single split", positive_class="Disease present")
    joblib.dump({"version": sklearn.__version__, "models": fitted}, folder / "heart.joblib", compress=3)
    write_json(folder / "results.json", dict(module=dataset, deployed_model=PRIMARY,
               dataset=summary, examples=examples, protocol=protocol, models=results,
               holdout=dict(benchmark=benchmark, test_n=len(test))))


if __name__ == "__main__":
    for key in INVALID:
        build(key)
