#!/usr/bin/env bash
# Create the `finsent` conda environment with the pinned packages (Linux / macOS).
#
#   bash setup_env.sh            # NVIDIA GPU (CUDA 12.6 wheels)
#   bash setup_env.sh cu130      # newer driver, CUDA 13.0 wheels
#   bash setup_env.sh cpu        # no NVIDIA GPU (use this on macOS)
#
# At the end it prints the python to use for every project command.
set -euo pipefail
cd "$(dirname "$0")"

TORCH="${1:-cu126}"
TORCH_VERSION="2.14.1"
ENV_NAME="${ENV_NAME:-finsent}"

command -v conda >/dev/null 2>&1 || { echo "conda was not found on PATH (install Miniconda first)"; exit 1; }
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -n "$ENV_NAME" python=3.11 -y
fi
PREFIX="$(conda run -n "$ENV_NAME" python -c 'import sys; print(sys.prefix)')"
PY="$PREFIX/bin/python"
echo "environment: $PREFIX"

"$PY" -m pip install --upgrade pip
if [ "$(uname)" = "Darwin" ]; then
  "$PY" -m pip install "torch==$TORCH_VERSION"            # macOS wheels come from PyPI
else
  "$PY" -m pip install "torch==$TORCH_VERSION" --index-url "https://download.pytorch.org/whl/$TORCH"
fi
"$PY" -m pip install -r requirements-lock.txt
"$PY" scripts/check_env.py --no-models

echo
echo "Done. Use this Python for every command in this project:"
echo "  $PY"
