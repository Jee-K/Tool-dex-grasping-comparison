#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES
exec "$HOME/.local/bin/uv" run --project "$PROJECT_DIR/vendor/IsaacLab" \
  --locked --extra isaacsim --extra video \
  --with torch-geometric==2.7.0 --with urdf-parser-py==0.0.4 \
  python "$PROJECT_DIR/scripts/preview_hand.py" \
  --mount ur5e --tools --motion open --interface --camera --policy dexgrasp-zero \
  --pregrasp-start --pregrasp-method checkpoint "$@"
