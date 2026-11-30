#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$TASK_ROOT"
TASK_PYTHON=${HDRUGNET_PYTHON:-"$TASK_ROOT/.venv/bin/python"}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$TASK_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p results
"$TASK_PYTHON" scripts/postprocess_revision.py "$@" 2>&1 | tee -a results/reviewer_postprocessing_launcher.log
