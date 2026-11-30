#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 - "$PROJECT_DIR" <<'PY'
import json,os,sys
from pathlib import Path
root=Path(sys.argv[1])/'artifacts/grip-retention/curriculum-v2'
status=root/'status.json'
if not status.exists():raise SystemExit('No supervisor status yet')
value=json.loads(status.read_text())
try:os.kill(value['pid'],0);alive=True
except ProcessLookupError:alive=False
print('Supervisor:',value['state'],'process alive:',alive)
print('Updated:',value['updated_utc'],'rotation:',value.get('rotation_degrees','-'))
if value.get('log'):print('Worker log:',value['log'])
results=root/'results.json'
if results.exists():
 for row in json.loads(results.read_text()):
  print(f"{row['angle']:2d}deg chunk {row['chunk']}: pickup={row['pickups']}/128; hold={row['holds']}/{row['pickups']}; full={row['full_successes']}; passed={row['passed']}")
passed=root/'last-passed-checkpoint.txt'
if passed.exists():print('Last passed checkpoint:',passed.read_text().strip())
PY
