#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export DISPLAY="${DISPLAY:-:1}" OMNI_KIT_ACCEPT_EULA=YES WANDB_MODE=disabled PYTHONUNBUFFERED=1
exec "$PROJECT_DIR/python.sh" "$PROJECT_DIR/scripts/evaluate_secure_pickup.py" \
  --kit_args="--disable omni.kit.telemetry" --controller learned \
  --checkpoint "$PROJECT_DIR/artifacts/secure-grasp/overnight-v1/final.pt" \
  --secure-latch --num-envs 1 --seed 805 --visualizer kit --realtime \
  --output "$PROJECT_DIR/artifacts/secure-grasp/watch-overnight" "$@"
