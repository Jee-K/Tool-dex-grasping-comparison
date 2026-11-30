"""Separate manufacturer-range tool ablation; wait for teacher CPU workers to finish."""
import concurrent.futures,json,subprocess,time,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];A=R/'artifacts/experiment-audit-v1';O=A/'graspit-fullrange64-mu08-6000';O.mkdir(exist_ok=True)
while not (A/'matched-friction-generation-status.json').exists():time.sleep(5)
env=os.environ.copy();env['GRASP_HAND_RANGE']='manufacturer'
def run(asset):
 name=asset['name']
 if (O/name/'generation.json').exists():return name
 cmd=['.venv-dexgraspnet/bin/python','scripts/generate_graspit_psyonic.py','--object',name,'--starts','64','--steps','6000','--energy-type','GUIDED_AUTO_GRASP_QUALITY_ENERGY','--require-positive-epsilon','--friction','0.8','--initialize-from','artifacts/graspit/generation-v3','--binary','artifacts/experiment-audit-v1/graspit-friction-build/ability_graspit_batch','--model','artifacts/experiment-audit-v1/graspit-model-full/Ability.xml','--output',str(O)]
 with (O/(name+'.log')).open('a') as f:subprocess.run(cmd,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 return name
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for name in pool.map(run,json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text())):print('FULL RANGE COMPLETE',name,flush=True)
(O/'status.json').write_text(json.dumps(dict(state='complete',tools=5,starts=64,steps=6000,friction=.8,hand_range='manufacturer')))
