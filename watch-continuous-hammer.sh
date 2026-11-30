#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CHECKPOINT_FILE="$PROJECT_DIR/artifacts/continuous-pose/long-window-v1/latest-checkpoint.txt"
if [[ ! -f "$CHECKPOINT_FILE" ]]; then
  CHECKPOINT_FILE="$PROJECT_DIR/artifacts/continuous-pose/extensive-v1/latest-checkpoint.txt"
fi
if [[ -f "$CHECKPOINT_FILE" ]]; then
  IFS= read -r POSE_CHECKPOINT < "$CHECKPOINT_FILE"
else
  POSE_CHECKPOINT="$PROJECT_DIR/artifacts/continuous-pose/ppo-v3/final.pt"
fi
export DISPLAY="${DISPLAY:-:1}" OMNI_KIT_ACCEPT_EULA=YES WANDB_MODE=disabled PYTHONUNBUFFERED=1
exec "$PROJECT_DIR/train-continuous-hammer.sh" --mode evaluate --checkpoint "$POSE_CHECKPOINT" \
  --num-envs 1 --reset-mode tabletop --eval-reset-mode tabletop --seed 805 \
  --upright-degrees 90 --swing-degrees 25 --visualizer kit --realtime \
  --output "$PROJECT_DIR/artifacts/continuous-pose/watch-latest" "$@"
