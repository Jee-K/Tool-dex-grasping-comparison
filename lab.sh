#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR/vendor/IsaacLab"
exec "$HOME/.local/bin/uv" run --locked --extra isaacsim --extra video isaaclab "$@"
