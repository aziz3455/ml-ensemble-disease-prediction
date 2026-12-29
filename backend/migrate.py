"""One-time conversion. Run only on the author's confirmed trusted exports."""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from models.bagged_elm import BaggedELMClassifier
from services.bundles import ROOT

HASHES = {
    "d15": "98bfdc853fd6917f659b4309b0d42672fd0cd374d53c86f3eadb4d52b9f92aeb",
    "d16": "97069f43a9c825598b7f03f7356e0e94f01df9266a8ea5c3a0a16bc072ef275a",
}


def inputs(dataset, artifact):
    rng = np.random.default_rng(42)
    if dataset == "d15":
        x = pd.DataFrame(rng.normal(size=(12, 768)).astype("float32"),
                         columns=artifact["visual_columns"])
        x["age"] = [45, np.nan, 0, 120] * 3
        x["sex"] = ["male", "female", "unknown"] * 4
        x["localization"] = ["trunk", "face", "unknown", "foot"] * 3
    else:
        x = pd.DataFrame(rng.integers(4, size=(32, 34)), columns=artifact["feature_names"])
        x["family history"] %= 2
        x["age"] = [27, np.nan, 0, 120] * 8
    return x[list(artifact["feature_names"])]


def baseline(dataset, artifact):
    pipeline = artifact["pipeline"]
    x = inputs(dataset, artifact)
    transformed = pipeline[:-1].transform(x)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return transformed, pipeline.predict(x), pipeline.predict_proba(x)


def check(dataset, path):
    old_x, old_y, old_p = np.load(str(path) + ".npz", allow_pickle=False).values()
    new_x, new_y, new_p = baseline(dataset, joblib.load(path))
    np.testing.assert_array_equal(new_x, old_x)
    np.testing.assert_array_equal(np.asarray(new_y, dtype=str), old_y)
    np.testing.assert_allclose(new_p, old_p, atol=1e-12, rtol=1e-12)


def migrate(dataset, directory):
    import cloudpickle

    original = (ROOT.parent / "legacy" / f"{dataset}_model.pkl").read_bytes()
    if hashlib.sha256(original).hexdigest() != HASHES[dataset]:
        raise ValueError("Not the audited export")
    artifact = cloudpickle.loads(original)
    path = directory / f"{dataset}_model.joblib"
    x, y, p = baseline(dataset, artifact)
    np.savez(str(path) + ".npz", x, np.asarray(y, dtype=str), p)
    if dataset == "d15":
        pipeline = artifact["pipeline"]
        name, old = pipeline.steps[-1]
        adapter = BaggedELMClassifier()
        vars(adapter).update(vars(old))
        pipeline.steps[-1] = (name, adapter)
    joblib.dump(artifact, path, compress=3)
    subprocess.run([sys.executable, "-B", __file__, "--check", dataset, str(path)], check=True)
    print(dataset, "fresh-process preprocessing, classes and probabilities matched")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", nargs=2)
    parser.add_argument("--trusted-exports", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(*args.check)
    elif args.trusted_exports:
        with TemporaryDirectory(dir=ROOT) as temp:
            paths = [migrate(dataset, Path(temp)) for dataset in HASHES]
            for path in paths:
                path.replace(ROOT / path.name)
    else:
        parser.error("Only use --trusted-exports after confirming provenance.")
