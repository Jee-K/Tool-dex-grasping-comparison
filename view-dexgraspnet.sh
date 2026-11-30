#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if curl --silent --fail http://127.0.0.1:8086/ >/dev/null; then
  echo 'Recorded results viewer is running: http://127.0.0.1:8086'
  exit 0
fi
exec "$PROJECT_DIR/vendor/simtoolreal/.venv_isaacsim/bin/python" \
  "$PROJECT_DIR/scripts/view_dexgraspnet_benchmark.py" --port 8086 "$@"
