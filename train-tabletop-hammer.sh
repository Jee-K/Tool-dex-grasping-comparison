#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$PROJECT_DIR/native-grasp.sh" --scene tabletop --mode train --num-envs 128 \
  --checkpoint-load-mode weights --hammer-xy-bounds .40 .65 -.18 .12 \
  --hammer-yaw-range 180 --goal-xy-range .03 --goal-height-range .10 .14 "$@"
