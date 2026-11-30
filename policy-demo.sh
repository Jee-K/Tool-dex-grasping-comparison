#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
mkdir -p "$PROJECT_DIR/artifacts/services"
echo "$$" > "$PROJECT_DIR/artifacts/services/live.pid"
cd "$PROJECT_DIR/vendor/simtoolreal"
exec .venv_isaacsim/bin/python dextoolbench/eval_interactive_isaacsim.py \
    --config-path pretrained_policy/config.yaml \
    --checkpoint-path pretrained_policy/model.pth "$@"
