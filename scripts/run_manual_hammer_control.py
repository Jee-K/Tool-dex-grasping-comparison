"""Separate known-geometry capability check; never count it as a method result."""
import json,os,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1';env=os.environ.copy();env.update(OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1')
for profile in ('legacy','firm'):
 e=env.copy();e['GRASP_CONTROL_PROFILE']=profile;base=O/'manual-hammer-control'/profile/'hammer/static';base.mkdir(parents=True,exist_ok=True)
 jobs=[('static',[R/'python.sh','scripts/evaluate_dexgraspnet_isaac.py','--kit_args=--disable omni.kit.telemetry','--method','GeometryControl','--object','hammer','--grasps',O/'manual-hammer-control-generation/hammer/grasps.npz','--protocol','static','--trials','3','--output',base],base/'evaluation.json')]
 for label,cmd,expected in jobs:
  if not expected.exists():
   for attempt in range(1,4):
    with (O/f'manual-control-{profile}-{label}-{attempt}.log').open('a') as f:p=subprocess.run(list(map(str,cmd)),cwd=R,env=e,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode==0:break
   else:raise RuntimeError(profile)
 report=json.loads((base/'evaluation.json').read_text());dest=O/'manual-hammer-control'/profile/'hammer/loads'
 if report['successes'] and not (dest/'evaluation.json').exists():
  cmd=[R/'python.sh','scripts/evaluate_grasp_control_ablation.py','--kit_args=--disable omni.kit.telemetry','--method','GeometryControl','--object','hammer','--baseline',base,'--output',dest,'--profile',profile]
  for attempt in range(1,4):
   with (O/f'manual-control-{profile}-loads-{attempt}.log').open('a') as f:p=subprocess.run(list(map(str,cmd)),cwd=R,env=e,stdout=f,stderr=subprocess.STDOUT)
   if p.returncode==0:break
  else:raise RuntimeError(profile+' loads')
(O/'manual-control-status.json').write_text(json.dumps(dict(state='complete',source='Three fixed preserved geometry-designed wraps; not learned policy and not an off-the-shelf method result',profiles=['legacy','firm'])))
