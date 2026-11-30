"""Eight fixed, evenly spaced non-tool starts per object using native epsilon objective."""
import concurrent.futures,json,subprocess,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];A=R/'artifacts/experiment-audit-v1';O=A/'direct-general8';O.mkdir(exist_ok=True);S=A/'direct-general-seeds8';S.mkdir(exist_ok=True)
assets=json.loads((R/'artifacts/dro-grasp/general-assets/manifest.json').read_text());assert not {'hammer','drill','screwdriver','scissors','clamp'}&{x['name'] for x in assets}
# Keep total CPU concurrency bounded: start after all ten tool-generation cases.
while any(not (A/folder/name['name']/'generation.json').exists() for folder in ('graspit-auto32-mu08-60cpu','graspit-auto-fullrange32-mu08-60cpu') for name in json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text())):time.sleep(5)
for asset in assets:
 name=asset['name'];src=R/'artifacts/dro-grasp/teacher-generation-v3'/name/'grasps.npz';data=dict(np.load(src));n=len(data['motors']);indices=np.round(np.linspace(0,n-1,8)).astype(int);out=S/name;out.mkdir(exist_ok=True)
 selected={k:(v[indices] if v.ndim>0 and len(v)==n else v) for k,v in data.items()};np.savez_compressed(out/'grasps.npz',**selected)
 (out/'seed-policy.json').write_text(json.dumps(dict(source=str(src),indices=indices.tolist(),selection='Evenly spaced original generation indices, independent of all physical outcomes'),indent=2))
def run(asset):
 name=asset['name']
 if (O/name/'generation.json').exists():return name
 cmd=['.venv-dexgraspnet/bin/python','scripts/generate_graspit_psyonic.py','--object',name,'--manifest','artifacts/dro-grasp/general-assets/manifest.json','--starts','8','--steps','6000','--cpu-seconds','60','--energy-type','AUTO_GRASP_QUALITY_ENERGY','--friction','0.8','--initialize-from',str(S),'--binary','artifacts/experiment-audit-v1/graspit-budget-build/ability_graspit_batch','--model','artifacts/experiment-audit-v1/graspit-model-auto/Ability.xml','--output',str(O)]
 # All legal proposals are physically tested; epsilon is recorded, not a data label.
 with (O/(name+'.log')).open('a') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 return name
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
 for name in pool.map(run,assets):print('DIRECT GENERAL COMPLETE',name,flush=True)
(O/'status.json').write_text(json.dumps(dict(state='complete',objects=12,starts_per_object=8,maximum_iterations=6000,cpu_seconds_per_start=60,tools_excluded=True,hand_range='legacy',energy='AUTO_GRASP_QUALITY_ENERGY')))
