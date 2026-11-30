#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$TASK_ROOT"
TASK_PYTHON=${HDRUGNET_PYTHON:-"$TASK_ROOT/.venv/bin/python"}
exec "$TASK_PYTHON" "$TASK_ROOT/scripts/auto_confirmation_v100.py" "$@"
