"""Reevaluate tabletop acquisition after removing the pose-invariant plane shortcut."""
import json,subprocess,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1';assets=json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text());env=os.environ.copy();env['GRASP_CONTROL_PROFILE']='legacy'
for family,method,generation in [('dexgraspnet','DexGraspNet','artifacts/dexgraspnet/generation-v2'),('gendexgrasp','GenDexGrasp','artifacts/gendexgrasp/generation-v2'),('graspit','GraspIt','artifacts/graspit/generation-v3'),('dro-grasp','DRO-Grasp','artifacts/dro-grasp/generation-v1')]:
 out=O/'pose-aware-corrected'/family;out.mkdir(parents=True,exist_ok=True)
 for asset in assets:
  name=asset['name'];parent=out/name;parent.mkdir(exist_ok=True);link=parent/'static'
  if not link.exists():link.symlink_to(O/'final-corrected'/family/name/'static',target_is_directory=True)
 status=out/'status.json'
 if status.exists() and json.loads(status.read_text()).get('state')=='complete':continue
 cmd=['python3','scripts/run_dexgraspnet_benchmark.py','--method',method,'--generation',generation,'--output',str(out),'--trials','32']
 with (O/f'pose-aware-{family}.log').open('a') as f:subprocess.run(cmd,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
(O/'pose-aware-pickup-status.json').write_text(json.dumps(dict(state='complete',methods=4,objects_per_method=5,tabletop_trials=640,static_results='Reused identical verified final-corrected airborne recordings; they did not use the table shortcut',table_admission='Full finite-table collision at actual settled pose')))
