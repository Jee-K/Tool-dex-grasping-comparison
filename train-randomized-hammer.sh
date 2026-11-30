#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# One policy, many independent environments on this instance's single L40S.
# Overrides placed after these defaults take precedence.
exec "$PROJECT_DIR/native-grasp.sh" --mode train --num-envs 128 \
  --hammer-xy-range 0.01 --goal-xy-range 0.015 --goal-height-range 0.09 0.12 "$@"
