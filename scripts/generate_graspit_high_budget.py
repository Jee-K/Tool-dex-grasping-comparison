"""Bounded 6000-step matched-friction tool search; separate from 1000-step diagnostic."""
import concurrent.futures,json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1/graspit-quality64-mu08-6000';O.mkdir(exist_ok=True)
def run(asset):
 name=asset['name']
 if (O/name/'generation.json').exists():return name
 cmd=['.venv-dexgraspnet/bin/python','scripts/generate_graspit_psyonic.py','--object',name,'--starts','64','--steps','6000','--energy-type','GUIDED_AUTO_GRASP_QUALITY_ENERGY','--require-positive-epsilon','--friction','0.8','--initialize-from','artifacts/graspit/generation-v3','--binary','artifacts/experiment-audit-v1/graspit-friction-build/ability_graspit_batch','--model','artifacts/experiment-audit-v1/graspit-model-auto/Ability.xml','--output',str(O)]
 with (O/(name+'.log')).open('a') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 return name
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 for name in pool.map(run,json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text())):print('HIGH BUDGET COMPLETE',name,flush=True)
(O/'status.json').write_text(json.dumps(dict(state='complete',tools=5,starts=64,steps=6000,friction=.8)))
