#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$PROJECT_DIR/train-tabletop-v4.sh" --reference-policy --mode evaluate \
  --checkpoint "$PROJECT_DIR/artifacts/tabletop-grasp/v5-reference-prior/final.pt" \
  --seed 789 --output "$PROJECT_DIR/artifacts/tabletop-grasp/best-evaluation" "$@"
