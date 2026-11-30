#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
TASK_PYTHON=${HDRUGNET_PYTHON:-"$TASK_ROOT/.venv/bin/python"}
mkdir -p results
"$TASK_PYTHON" scripts/check_environment.py
"$TASK_PYTHON" scripts/confirm_learning_rates.py --gpus "${HDRUGNET_GPUS:-0}" "$@" 2>&1 | tee -a "${HDRUGNET_CONFIRM_LOG:-results/confirmation_launcher.log}"
