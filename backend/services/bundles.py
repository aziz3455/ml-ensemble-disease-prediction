"""Load each trusted bundle independently; never accept an artifact from an HTTP client."""
import logging
from functools import cache
from pathlib import Path
from threading import Lock

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
LOGGER = logging.getLogger(__name__)
LOCK = Lock()


class Unavailable(RuntimeError):
    pass


@cache
def _load(dataset):
    artifact = joblib.load(ROOT / f"{dataset}_model.joblib")
    pipeline = artifact["pipeline"]
    if not artifact["model_name"] or not artifact["dataset"]:
        raise ValueError("Missing model metadata")
    if not np.array_equal(artifact["classes"], pipeline.classes_):
        raise ValueError("Class order mismatch")
    if list(artifact["feature_names"]) != list(pipeline.feature_names_in_):
        raise ValueError("Feature order mismatch")
    if dataset == "d15":
        if list(artifact["visual_columns"]) != [f"panderm_{i}" for i in range(768)]:
            raise ValueError("Unexpected visual features")
        if list(artifact["classes"]) != ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]:
            raise ValueError("Invalid D15 labels")
        values = [artifact[key] for key in ("temperature", "confidence_threshold", "melanoma_bias")]
        if not np.isfinite(values).all() or values[0] <= 0 or not 0 <= values[1] <= 1:
            raise ValueError("Invalid D15 calibration")
    if dataset == "d16":
        if len(artifact["feature_names"]) != 34 or list(artifact["classes"]) != list(range(1, 7)):
            raise ValueError("Invalid D16 schema")
        if not all(artifact["class_names"][label] for label in artifact["classes"]):
            raise ValueError("Invalid D16 class names")
    return artifact


def bundle(dataset):
    try:
        with LOCK:
            return _load(dataset)
    except Exception as exc:
        LOGGER.exception("Cannot load %s", dataset)
        raise Unavailable(f"{dataset.upper()} classifier unavailable.") from exc
