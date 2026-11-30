#!/usr/bin/env bash
# Run or resume the calibrated five-method, five-tool comparison on this EC2 instance.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"
exec .venv-dexgraspnet/bin/python -u scripts/run_grasp_comparison_v3.py "$@"
