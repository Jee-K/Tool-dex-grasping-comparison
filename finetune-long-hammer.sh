#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$PROJECT_DIR/train-continuous-extensive.sh" \
  --checkpoint "$PROJECT_DIR/artifacts/continuous-pose/extensive-v1/full/final.pt" \
  --curriculum finetune --finetune-updates 10000 --timing-profile long \
  --output "$PROJECT_DIR/artifacts/continuous-pose/long-window-v1" "$@"
