#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
cd "$PROJECT_DIR/vendor/simtoolreal"
exec .venv_isaacsim/bin/python "$PROJECT_DIR/scripts/run_simtoolreal_psyonic.py" "$@"
