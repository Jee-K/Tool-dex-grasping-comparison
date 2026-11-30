"""Load-test every retained final repaired-pipeline state; original failures stay failures."""
import json,subprocess,os,time,fcntl
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1';tools=json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text())
env=os.environ.copy();env.update(OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1')
rows=[]
for label,method in [('dexgraspnet','DexGraspNet'),('gendexgrasp','GenDexGrasp'),('graspit','GraspIt'),('dro-grasp','DRO-Grasp'),('dexgraspnet-matched32','DexGraspNet'),('graspit-auto32-mu08-60cpu','GraspIt')]:
 for asset in tools:
  name=asset['name'];base=O/'final-corrected'/label/name/'static';report=json.loads((base/'evaluation.json').read_text());out=O/'corrected-robustness'/('final-'+label)/name
  if report['successes'] and not (out/'evaluation.json').exists():
   cmd=[R/'python.sh','scripts/evaluate_grasp_control_ablation.py','--kit_args=--disable omni.kit.telemetry','--method',method,'--object',name,'--baseline',base,'--output',out,'--profile','legacy']
   for attempt in range(1,4):
    with (O/f'final-robustness-{label}-{name}-{attempt}.log').open('a') as f:p=subprocess.run(list(map(str,cmd)),cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode==0:break
   else:raise RuntimeError(f'Final robustness failed {label}/{name}')
  rows.append(dict(variant=label,object=name,retained=report['successes']));print('FINAL ROBUSTNESS',rows[-1],flush=True)
(O/'final-robustness-status.json').write_text(json.dumps(dict(state='complete',cases=len(rows),rows=rows),indent=2))
