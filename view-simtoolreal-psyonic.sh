#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$PROJECT_ROOT/vendor/simtoolreal/.venv_isaacsim/bin/python" "$PROJECT_ROOT/scripts/view_simtoolreal_psyonic.py" "$@"
