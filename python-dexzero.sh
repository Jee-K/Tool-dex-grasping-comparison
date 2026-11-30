#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OPENBLAS_NUM_THREADS="${ISAAC_BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${ISAAC_BLAS_THREADS:-1}"
export MKL_NUM_THREADS="${ISAAC_BLAS_THREADS:-1}"
exec "$HOME/.local/bin/uv" run --project "$PROJECT_DIR/vendor/IsaacLab" --locked --extra isaacsim --extra video --with 'torch-geometric==2.7.0' --with 'urdf-parser-py==0.0.4' python "$@"
