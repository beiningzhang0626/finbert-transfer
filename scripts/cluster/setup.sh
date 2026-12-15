#!/usr/bin/env bash
# Create the Python environment on the cluster (pinned versions, see requirements-lock.txt).
#
#   bash scripts/cluster/setup.sh            # CUDA 12.6 wheels
#   bash scripts/cluster/setup.sh cu130      # CUDA 13.0 wheels (newer driver)
#
# With conda: the env `finsent` (via setup_env.sh). Without conda: a venv in .venv (needs python3.11, or PYTHON=...).
set -euo pipefail
cd "$(dirname "$0")/../.."

TORCH="${1:-cu126}"
if command -v conda >/dev/null 2>&1; then
  bash setup_env.sh "$TORCH"
else
  PYBIN="${PYTHON:-python3.11}"
  command -v "$PYBIN" >/dev/null 2>&1 || { echo "neither conda nor $PYBIN found; load a Python 3.11 module or set PYTHON=..."; exit 1; }
  "$PYBIN" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install "torch==2.14.1" --index-url "https://download.pytorch.org/whl/$TORCH"
  .venv/bin/python -m pip install -r requirements-lock.txt
  .venv/bin/python scripts/check_env.py --no-models
  echo
  echo "Done. Python for every command in this project: $(pwd)/.venv/bin/python"
fi
