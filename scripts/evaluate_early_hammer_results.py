"""Evaluate the priority hammer cases first; later suites reuse these exact outputs."""
import json,subprocess,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1';env=os.environ.copy();env.update(OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1')
variants=[('legacy','graspit-auto32-mu08-60cpu',O/'final-corrected/graspit-auto32-mu08-60cpu',O/'corrected-robustness/final-graspit-auto32-mu08-60cpu'),('firm','graspit-auto32-mu08-60cpu',O/'limitedrange-firm-physics',O/'corrected-robustness/limitedrange-firm'),('firm-full','graspit-auto-fullrange32-mu08-60cpu',O/'fullrange-firm-physics',O/'corrected-robustness/fullrange-firm')]
results=[]
for profile,generation,physics,loads in variants:
 e=env.copy();e['GRASP_CONTROL_PROFILE']=profile;e['GRASP_HAND_RANGE']='manufacturer' if profile=='firm-full' else 'legacy';base=physics/'hammer/static';base.mkdir(parents=True,exist_ok=True)
 if not (base/'evaluation.json').exists():
  cmd=[R/'python.sh','scripts/evaluate_dexgraspnet_isaac.py','--kit_args=--disable omni.kit.telemetry','--method','GraspIt','--object','hammer','--grasps',O/generation/'hammer/grasps.npz','--protocol','static','--trials','32','--output',base]
  for attempt in range(1,4):
   with (O/f'early-hammer-{profile}-static-{attempt}.log').open('a') as f:p=subprocess.run(list(map(str,cmd)),cwd=R,env=e,stdout=f,stderr=subprocess.STDOUT)
   if p.returncode==0:break
  else:raise RuntimeError(profile)
 report=json.loads((base/'evaluation.json').read_text());dest=loads/'hammer'
 if report['successes'] and not (dest/'evaluation.json').exists():
  cmd=[R/'python.sh','scripts/evaluate_grasp_control_ablation.py','--kit_args=--disable omni.kit.telemetry','--method','GraspIt','--object','hammer','--baseline',base,'--output',dest,'--profile',profile]
  for attempt in range(1,4):
   with (O/f'early-hammer-{profile}-loads-{attempt}.log').open('a') as f:p=subprocess.run(list(map(str,cmd)),cwd=R,env=e,stdout=f,stderr=subprocess.STDOUT)
   if p.returncode==0:break
  else:raise RuntimeError(profile+' loads')
 row=dict(profile=profile,selected=report['selected_grasps'],retained=report['successes'],initialized_grasp_not_pickup=True,physics=str(base))
 if (dest/'evaluation.json').exists():
  d=json.loads((dest/'evaluation.json').read_text());by={}
  for x in d['records']:by.setdefault(x['source_trial'],[]).append(x)
  row.update(all18=sum(all(x['success'] for x in rows) for rows in by.values()),all6gravity=sum(all(x['success'] for x in rows if x['group']=='gravity') for rows in by.values()),loads=str(dest))
 results.append(row);(O/'early-hammer-results.json').write_text(json.dumps(dict(state='running',rows=results),indent=2));print(row,flush=True)
(O/'early-hammer-results.json').write_text(json.dumps(dict(state='complete',rows=results),indent=2))
