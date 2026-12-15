#!/usr/bin/env bash
# Run one stage of the cluster work. Order and gates: CLAUDE.md.
#
#   bash scripts/cluster/run_stage.sh prefetch   # needs internet: model snapshots -> models/
#   bash scripts/cluster/run_stage.sh check      # packages, GPU, data, models, tests
#   bash scripts/cluster/run_stage.sh parity     # retrain four round-1 runs into outputs/parity/ and compare
#   bash scripts/cluster/run_stage.sh smoke      # tiny end-to-end run of the round-2 pipeline, then removed
#   bash scripts/cluster/run_stage.sh head       # round 2, head-only stage: train, evaluate, summarize
#
# Python: $PY if set, else .venv/bin/python, else the conda env `finsent`. Output is also written to logs/.
set -euo pipefail
cd "$(dirname "$0")/../.."

STAGE="${1:?usage: run_stage.sh prefetch|check|parity|smoke|head}"
if [ -z "${PY:-}" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python
  else PY="$(conda run -n "${ENV_NAME:-finsent}" python -c 'import sys; print(sys.executable)')"; fi
fi
mkdir -p logs
LOG="logs/${STAGE}_$(date +%Y%m%d_%H%M%S).log"
[ "$STAGE" = prefetch ] || export HF_HUB_OFFLINE=1   # every stage but prefetch must work without internet
R2="--config configs/round2.yaml"
SMOKE="--config configs/smoke.yaml"

{
  echo "stage $STAGE, python $PY, host $(hostname), $(date)"
  case "$STAGE" in
    prefetch) "$PY" scripts/fetch_models.py ;;
    check)    "$PY" scripts/check_env.py $R2 && "$PY" -m pytest -q tests ;;
    parity)   "$PY" scripts/parity_check.py ;;
    smoke)    "$PY" scripts/run_experiments.py $SMOKE && "$PY" scripts/evaluate.py $SMOKE \
              && "$PY" scripts/summarize.py $SMOKE && "$PY" scripts/secondary.py $SMOKE \
              && rm -rf outputs/smoke reports/smoke && echo "smoke OK" ;;
    head)     "$PY" scripts/run_experiments.py $R2 && "$PY" scripts/evaluate.py $R2 \
              && "$PY" scripts/summarize.py $R2 && "$PY" scripts/secondary.py $R2 ;;
    *) echo "unknown stage $STAGE"; exit 2 ;;
  esac
} 2>&1 | tee "$LOG"
