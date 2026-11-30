#!/usr/bin/env bash
# Platform task entry; checkpoints and output remain on the shared project mount.
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec bash "$TASK_ROOT/scripts/run_tuning.sh" \
  --gpus "${HDRUGNET_GPUS:-0}" \
  --output "$TASK_ROOT/experiments/validation_tuning" \
  --max-hours 4 "$@"
