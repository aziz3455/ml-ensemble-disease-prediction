"""One serialized TabPFN worker per API process; keep the main sklearn unchanged."""
import atexit
import json
import logging
import os
from pathlib import Path
import select
import subprocess
import sys
import threading

from fastapi import HTTPException

_lock = threading.Lock()
_worker = None


@atexit.register
def close():
    global _worker
    if _worker is not None:
        _worker.stdin.close()
        try:
            _worker.wait(timeout=3)
        except subprocess.TimeoutExpired:
            _worker.kill()
            _worker.wait()
        _worker.stdout.close()
        _worker = None


def probability(key, row):
    global _worker
    with _lock:
        try:
            if _worker is None or _worker.poll() is not None:
                env = dict(os.environ, TABPFN_DISABLE_TELEMETRY="1")
                env.setdefault("OMP_NUM_THREADS", "4")
                if env.get("TABPFN_PACKAGES"):
                    env["PYTHONPATH"] = env["TABPFN_PACKAGES"]
                script = Path(__file__).resolve().parents[1] / "tabpfn_worker.py"
                _worker = subprocess.Popen(
                    [os.getenv("TABPFN_PYTHON", sys.executable), "-B", str(script)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
            _worker.stdin.write(json.dumps(dict(key=key, row=row), allow_nan=False).encode() + b"\n")
            _worker.stdin.flush()
            if not select.select([_worker.stdout], [], [], 1200)[0]:
                raise TimeoutError("TabPFN worker timed out")
            p = float(json.loads(_worker.stdout.readline()))
            if not 0 <= p <= 1:
                raise ValueError("Invalid probability")
            return p
        except Exception as exc:
            close()
            logging.exception("TabPFN inference failed")
            raise HTTPException(503, "TabPFN unavailable. Check the isolated runtime and checkpoint.") from exc
