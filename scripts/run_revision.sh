#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$TASK_ROOT"
TASK_PYTHON=${HDRUGNET_PYTHON:-"$TASK_ROOT/.venv/bin/python"}
export PYTHONPATH="$TASK_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
"$TASK_PYTHON" scripts/check_environment.py
"$TASK_PYTHON" scripts/run_suite.py "$@"
