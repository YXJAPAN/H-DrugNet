#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export HDRUGNET_CONFIRM_LOG="$TASK_ROOT/results/confirmation_v100_a_launcher.log"
exec bash "$TASK_ROOT/scripts/platform_confirmation.sh" \
  --gpus 0,1 --folds 0,3,4,5,6 \
  --output "$TASK_ROOT/experiments/lr_confirmation_v100_a" \
  --min-free-gib 14 --job-timeout-hours 2 "$@"
