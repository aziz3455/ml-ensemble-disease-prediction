"""Line-delimited JSON worker, isolated from the API's sklearn installation."""
import json
import sys
from contextlib import redirect_stdout
from functools import lru_cache

import pandas as pd

from modules.tabpfn_runtime import ROOT, checkpoint, classifier, features, load


@lru_cache(maxsize=1)
def fitted(key):
    config = json.loads((ROOT / key / "tabpfn.json").read_text())
    x, y, split = load(key)
    dev = split["dev_idx"]
    name = config["feature_set"]
    model = classifier(checkpoint(), config["n_estimators"]).set_params(fit_mode="fit_with_cache")
    model.fit(features(key, name, x.iloc[dev]), y.iloc[dev].to_numpy(dtype=int))
    return model, name, x.columns


def predict(key, row):
    if key not in ("d4", "d11"):
        raise ValueError("Unexpected study")
    model, name, columns = fitted(key)
    x = pd.DataFrame([row], columns=columns)
    return float(model.predict_proba(features(key, name, x))[0, 1])


if __name__ == "__main__":
    for line in sys.stdin:
        with redirect_stdout(sys.stderr):
            request = json.loads(line)
            probability = predict(request["key"], request["row"])
        print(json.dumps(probability, allow_nan=False), flush=True)
