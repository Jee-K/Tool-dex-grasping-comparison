#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$PROJECT_DIR/artifacts/services"
echo "$$" > "$PROJECT_DIR/artifacts/services/replay.pid"
exec "$PROJECT_DIR/vendor/simtoolreal/.venv_isaacsim/bin/python" \
    "$PROJECT_DIR/scripts/replay_policy.py" "$@"
