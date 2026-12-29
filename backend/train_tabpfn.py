"""Run inside the isolated TabPFN interpreter. Never use test rows for selection."""
import argparse
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from modules.tabpfn_runtime import ROOT, checkpoint, classifier, features, load


def predict(path, n, x, y, tr, val):
    model = classifier(path, n)
    model.fit(x[tr], y[tr])
    return model.predict_proba(x[val])[:, 1]


def generate(path, key):
    frame, labels, splits = load(key)
    y = labels.to_numpy(dtype=int)
    dev, test = np.array(splits["dev_idx"]), np.array(splits["test_idx"])
    # Fix the notebook CPU estimator budget irrespective of accelerator.
    count = 2 if key == "d4" else 4
    if key == "d4":
        choices = ["raw", "clean_clinical", "cardiorenal", "clinical_flags", "log_transforms",
                   "all_new", "clinical_pair", "clinical_pair_log"]
        outer = StratifiedKFold(3, shuffle=True, random_state=9042)
        folds = [(dev[t], dev[v], 9142 + i) for i, (t, v) in enumerate(outer.split(dev, y[dev]))]
    else:
        choices = ["raw", "clean_hybrid", "pruned_engineered"]
        folds = [(np.array(f["train_idx"]), np.array(f["val_idx"]), 43 + i)
                 for i, f in enumerate(splits["cv_folds"])]
    matrices = {fs: features(key, fs, frame) for fs in choices}

    def select(tr, seed):
        inner = StratifiedKFold(3, shuffle=True, random_state=seed)
        def auc(fs):
            return np.mean([roc_auc_score(y[tr[v]], predict(path, 2, matrices[fs], y, tr[t], tr[v]))
                            for t, v in inner.split(tr, y[tr])])
        return max(choices, key=auc)

    selected = "cardiorenal" if key == "d4" else select(dev, 42)
    probabilities = np.full(len(frame), np.nan)
    print(key, "final feature set:", selected, flush=True)
    probabilities[test] = predict(path, count, matrices[selected], y, dev, test)
    print(key, "holdout AUC:", roc_auc_score(y[test], probabilities[test]), flush=True)
    fold_sets = []
    for tr, val, seed in folds:
        fs = select(tr, seed)
        fold_sets.append(fs)
        print(key, "fold", len(fold_sets), fs, flush=True)
        probabilities[val] = predict(path, count, matrices[fs], y, tr, val)
    output = dict(feature_set=selected, n_estimators=count, local_sets=fold_sets,
                  probabilities=probabilities.tolist())
    (ROOT / key / "tabpfn.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", default=["d4", "d11"])
    path = checkpoint()
    for key in parser.parse_args().datasets:
        if key not in ("d4", "d11"):
            parser.error("Expected d4 or d11")
        generate(path, key)
