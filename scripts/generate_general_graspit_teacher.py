"""Non-tool quality-guided Ability teacher; fixed split, bounded CPU parallelism."""
import concurrent.futures,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/experiment-audit-v1/general-quality128';OUT.mkdir(exist_ok=True)
assets=json.loads((ROOT/'artifacts/dro-grasp/general-assets/manifest.json').read_text())
assert not {'hammer','screwdriver','drill','clamp','scissors'}&{x['name'] for x in assets}
def run(asset):
    name=asset['name']
    if (OUT/name/'generation.json').exists():return name
    cmd=['.venv-dexgraspnet/bin/python','scripts/generate_graspit_psyonic.py','--object',name,'--manifest','artifacts/dro-grasp/general-assets/manifest.json',
         '--starts','128','--steps','1000','--energy-type','GUIDED_AUTO_GRASP_QUALITY_ENERGY','--require-positive-epsilon',
         '--initialize-from','artifacts/dro-grasp/teacher-generation-v3','--binary','artifacts/experiment-audit-v1/graspit-batch-build/ability_graspit_batch',
         '--model','artifacts/experiment-audit-v1/graspit-model-auto/Ability.xml','--output',str(OUT)]
    with (OUT/(name+'.log')).open('a') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    return name
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for result in pool.map(run,assets):print('GENERAL TEACHER COMPLETE',result,flush=True)
(OUT/'status.json').write_text(json.dumps(dict(state='complete',objects=12,starts_per_object=128,tools_excluded=True),indent=2)+'\n')
