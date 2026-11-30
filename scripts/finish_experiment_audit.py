"""Finalize reports only after all queued repaired evaluation and load cases complete."""
import json,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1'
assert json.loads((O/'final-robustness-status.json').read_text())['state']=='complete'
for script in ('check_experiment_audit.py','summarize_experiment_audit.py','archive_experiment_audit.py'):
 subprocess.run([str(R/'.venv-dexgraspnet/bin/python'),str(R/'scripts'/script)],cwd=R,check=True)
(O/'completion.json').write_text(json.dumps(dict(state='complete',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),results='RESULTS.txt',verification='verification.json',source_manifest='source-archive/manifest.json'),indent=2))
