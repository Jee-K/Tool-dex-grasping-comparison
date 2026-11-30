"""Fixed search budgets with native friction matched to benchmark, tools excluded from teacher."""
import concurrent.futures,json,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1'
tools=json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text());general=json.loads((R/'artifacts/dro-grasp/general-assets/manifest.json').read_text())
jobs=[(x,'tools') for x in tools]+[(x,'general') for x in general]
def run(job):
 asset,kind=job;name=asset['name'];out=O/('graspit-quality64-mu08' if kind=='tools' else 'general-quality128-mu08');out.mkdir(exist_ok=True)
 if (out/name/'generation.json').exists():return str(out/name)
 manifest='artifacts/dexgraspnet/assets/manifest.json' if kind=='tools' else 'artifacts/dro-grasp/general-assets/manifest.json'
 prior='artifacts/graspit/generation-v3' if kind=='tools' else 'artifacts/dro-grasp/teacher-generation-v3'
 cmd=['.venv-dexgraspnet/bin/python','scripts/generate_graspit_psyonic.py','--object',name,'--manifest',manifest,'--starts','64' if kind=='tools' else '128','--steps','1000','--energy-type','GUIDED_AUTO_GRASP_QUALITY_ENERGY','--require-positive-epsilon','--friction','0.8','--initialize-from',prior,'--binary','artifacts/experiment-audit-v1/graspit-friction-build/ability_graspit_batch','--model','artifacts/experiment-audit-v1/graspit-model-auto/Ability.xml','--output',str(out)]
 with (out/(name+'.log')).open('a') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 return str(out/name)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for result in pool.map(run,jobs):print('MATCHED FRICTION GENERATION COMPLETE',result,flush=True)
(O/'matched-friction-generation-status.json').write_text(json.dumps(dict(state='complete',tools=5,general_objects=12,friction=.8)))
