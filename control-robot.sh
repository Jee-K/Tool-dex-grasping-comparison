#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES
exec "$PROJECT_DIR/preview-hand.sh" --mount ur5e --tools --motion open --interface --camera "$@"
