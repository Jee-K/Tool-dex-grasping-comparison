#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$PROJECT_DIR/train-tabletop-v4.sh" \
  --residual-reference "$PROJECT_DIR/artifacts/tabletop-grasp/v5-reference-prior/final.pt" "$@"
