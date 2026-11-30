#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES WANDB_MODE=disabled PYTHONUNBUFFERED=1
exec "$PROJECT_DIR/python.sh" "$PROJECT_DIR/scripts/train_continuous_pose.py" \
  --kit_args="--disable omni.kit.telemetry" "$@"
