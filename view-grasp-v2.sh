#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
exec "$PROJECT_DIR/vendor/simtoolreal/.venv_isaacsim/bin/python" scripts/view_grasp_v2.py "$@"
