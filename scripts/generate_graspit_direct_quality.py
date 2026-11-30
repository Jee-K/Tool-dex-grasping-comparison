"""Native-reference-validated epsilon+volume objective; fixed starts, no physics selection."""
import concurrent.futures,json,subprocess,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];A=R/'artifacts/experiment-audit-v1';tools=json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text())
jobs=[(x,full) for full in (False,True) for x in tools]
def run(job):
 asset,full=job;name=asset['name'];out=A/('graspit-auto-fullrange32-mu08-60cpu' if full else 'graspit-auto32-mu08-60cpu');out.mkdir(exist_ok=True)
 if (out/name/'generation.json').exists():return str(out/name)
 env=os.environ.copy();env['GRASP_HAND_RANGE']='manufacturer' if full else 'legacy'
 model='graspit-model-full' if full else 'graspit-model-auto'
 cmd=['.venv-dexgraspnet/bin/python','scripts/generate_graspit_psyonic.py','--object',name,'--starts','32','--steps','6000','--cpu-seconds','60','--energy-type','AUTO_GRASP_QUALITY_ENERGY','--require-positive-epsilon','--friction','0.8','--initialize-from','artifacts/graspit/generation-v3','--binary','artifacts/experiment-audit-v1/graspit-budget-build/ability_graspit_batch','--model',str(A/model/'Ability.xml'),'--output',str(out)]
 with (out/(name+'.log')).open('a') as f:subprocess.run(cmd,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 return str(out/name)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
 for result in pool.map(run,jobs):print('DIRECT QUALITY COMPLETE',result,flush=True)
for full in (False,True):
 out=A/('graspit-auto-fullrange32-mu08-60cpu' if full else 'graspit-auto32-mu08-60cpu');(out/'status.json').write_text(json.dumps(dict(state='complete',tools=5,starts=32,maximum_steps=6000,cpu_seconds_per_start=60,friction=.8,hand_range='manufacturer' if full else 'legacy',energy='AUTO_GRASP_QUALITY_ENERGY',reference='graspit-native-mug-auto-quality/report.json')))
