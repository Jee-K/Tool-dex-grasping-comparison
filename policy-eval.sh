#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
cd "$PROJECT_DIR/vendor/simtoolreal"
exec .venv_isaacsim/bin/python dextoolbench/eval_isaacsim.py \
    --config_path pretrained_policy/config.yaml \
    --checkpoint_path pretrained_policy/model.pth "$@"
