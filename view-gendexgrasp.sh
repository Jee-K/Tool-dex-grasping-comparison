#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if curl --silent --fail http://127.0.0.1:8087/ >/dev/null; then
  echo 'Recorded GenDexGrasp results viewer is running: http://127.0.0.1:8087'
  exit 0
fi
exec "$PROJECT_DIR/vendor/simtoolreal/.venv_isaacsim/bin/python" \
  "$PROJECT_DIR/scripts/view_dexgraspnet_benchmark.py" \
  --method GenDexGrasp --results "$PROJECT_DIR/artifacts/gendexgrasp/benchmark-v2" --port 8087 "$@"
