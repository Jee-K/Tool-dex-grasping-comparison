#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
export OMNI_KIT_ACCEPT_EULA=YES
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
exec "$PROJECT_DIR/python.sh" scripts/replay_grasp_isaac.py "$@"
