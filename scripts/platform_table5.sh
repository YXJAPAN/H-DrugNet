#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$TASK_ROOT"
TASK_PYTHON=${HDRUGNET_PYTHON:-"$TASK_ROOT/.venv/bin/python"}
export PYTHONPATH="$TASK_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p results
"$TASK_PYTHON" scripts/check_environment.py
"$TASK_PYTHON" scripts/run_table5.py "$@" 2>&1 | tee -a results/table5_launcher.log
