#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$PROJECT_DIR/artifacts/grip-retention/curriculum-v2"
if [[ ! -f "$RUN_DIR/last-passed-checkpoint.txt" ]]; then
  echo 'No learned checkpoint has passed its gate yet. Check ./grip-training-status.sh.' >&2
  exit 1
fi
IFS= read -r GRIP_CHECKPOINT < "$RUN_DIR/last-passed-checkpoint.txt"
GRIP_ANGLE="$(python3 - "$RUN_DIR/results.json" "$GRIP_CHECKPOINT" <<'PY'
import json,sys
print(next(r['angle'] for r in reversed(json.load(open(sys.argv[1]))) if r['checkpoint']==sys.argv[2] and r['passed']))
PY
)"
export DISPLAY="${DISPLAY:-:1}" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
exec "$PROJECT_DIR/train-grip-retention.sh" --controller learned --checkpoint "$GRIP_CHECKPOINT" \
  --num-envs 1 --rotation-degrees "$GRIP_ANGLE" --visualizer kit --realtime \
  --output "$PROJECT_DIR/artifacts/grip-retention/watch-latest" "$@"
