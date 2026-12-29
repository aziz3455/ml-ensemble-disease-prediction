"""Shared, offline-capable TabPFN 3.5 fitting code for an isolated interpreter."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

from modules.failure_features import DomainFeatureEngineer as Failure
from modules.retina_features import DomainFeatureEngineer as Retina

ROOT = Path(__file__).resolve().parent
FILE = "tabpfn-v3.5-20260909.safetensors"
DIGEST = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
REVISION = "06bf2ba35c80a92a3b9abb436b99cf49e7a0365e"
URL = f"https://huggingface.co/Prior-Labs/tabpfn_3_5/resolve/{REVISION}/{FILE}"


def checkpoint():
    path = Path(os.getenv("TABPFN_DIR", "/assets")) / FILE
    if not path.exists():
        if os.getenv("TABPFN_DOWNLOAD") != "1":
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            with urlopen(URL, timeout=90) as response, pending.open("wb") as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
            verify(pending)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    else:
        verify(path)
    return path


def verify(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Incorrect TabPFN 3.5 checkpoint")


def load(key):
    folder = ROOT / key
    split = json.loads((folder / "splits.json").read_text())
    x = pd.read_parquet(folder / "data.parquet")
    y = x.pop(split["target"])
    if "time" in x or set(split["dev_idx"]) & set(split["test_idx"]):
        raise ValueError("Unsafe predictors or overlapping indices")
    return x, y, split


def classifier(path, n):
    device = os.getenv("TABPFN_DEVICE", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    estimator = TabPFNClassifier.create_default_for_version(
        ModelVersion.V3_5, n_estimators=n, random_state=42, device=device)
    return estimator.set_params(model_path=str(path))


def features(key, name, x):
    if key == "d4":
        transform = Failure(name)
    else:
        params = json.loads((ROOT / key / "selection.json").read_text())
        transform = Retina(name, tuple(params["groups"]))
    return transform.fit_transform(x).to_numpy(dtype=np.float32)

