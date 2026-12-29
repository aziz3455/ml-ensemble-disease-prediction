#!/bin/bash
set -eu
cd "$(dirname "$0")/backend"
export PANDERM_DEVICE="${PANDERM_DEVICE:-cuda}"
export PANDERM_PYTHON="${PANDERM_PYTHON:-$HOME/panderm_env/bin/python}"
export PANDERM_DIR="${PANDERM_DIR:-$PWD/../../PanDerm}"
exec "${API_PYTHON:-$HOME/ml_env/bin/python}" -B -m uvicorn main:app --port 8000
