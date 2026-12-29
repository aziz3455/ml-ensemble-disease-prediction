"""Serialize access to a single cached extractor per API process."""
import atexit
import json
import logging
import os
import select
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from . import panderm_worker as worker
from .bundles import Unavailable

_lock = threading.Lock()
_process = None
_state = "not initialized"


def status():
    if not Path(os.getenv("PANDERM_PYTHON", sys.executable)).is_file():
        return "unavailable"
    if _process is not None and _process.poll() is not None:
        return "unavailable"
    if _state == "not initialized" and os.getenv("PANDERM_DOWNLOAD") != "1":
        if not worker.SOURCE.is_file() or not worker.WEIGHTS.is_file():
            return "missing assets"
    return _state


@atexit.register
def close():
    global _process
    if _process is not None:
        _process.kill()
        _process.wait()
        _process = None


def _request(data):
    global _process
    if _process is None or _process.poll() is not None:
        _process = subprocess.Popen(
            [os.getenv("PANDERM_PYTHON", sys.executable), "-B", worker.__file__],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
    _process.stdin.write(f"{len(data)}\n".encode() + data)
    _process.stdin.flush()
    if not select.select([_process.stdout], [], [], 1200)[0]:
        raise TimeoutError("PanDerm timed out")
    return json.loads(_process.stdout.readline())


def extract_visual_features(data):
    global _state
    with _lock:
        try:
            _state = "initializing" if _process is None else "running"
            result = _request(data)
            embedding = np.asarray(result["embedding"], dtype=np.float32)
            if embedding.shape != (768,) or not np.isfinite(embedding).all():
                raise ValueError("Invalid embedding")
            _state = result["device"]
            return embedding, _state
        except Exception as exc:
            close()
            _state = "unavailable"
            logging.exception("PanDerm failed")
            raise Unavailable("PanDerm unavailable. Check assets, device and backend logs.") from exc
