#!/usr/bin/env bash
# Isaac Gym Preview 4 env: ONLY for native validation of original method validators.
set -euo pipefail
P="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/.venv-isaacgym"
export PATH="$P/bin:$PATH"
export LD_LIBRARY_PATH="$("$P/bin/python" -c 'import sysconfig;print(sysconfig.get_config_var("LIBDIR"))'):${LD_LIBRARY_PATH:-}"
exec "$P/bin/python" "$@"
