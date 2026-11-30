#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$PROJECT_DIR/vendor/simtoolreal/.venv_isaacsim/bin/python" "$PROJECT_DIR/scripts/view_grasp_robustness.py" "$@"
