"""Generate non-tool Ability labels and retain only shared-physics hold successes."""
import argparse,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/dro-grasp';OUT.mkdir(parents=True,exist_ok=True)
manifest=OUT/'general-assets/manifest.json';environment=os.environ.copy()
p=argparse.ArgumentParser();p.add_argument('--version',default='v1');a=p.parse_args()
generation=OUT/f'teacher-generation-{a.version}';physics=OUT/f'teacher-physics-{a.version}'
environment.update(OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1')
def status(**fields):
    fields.update(pid=os.getpid(),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (OUT/('data-status.json' if a.version=='v1' else f'data-status-{a.version}.json')).write_text(json.dumps(fields,indent=2)+'\n')
def run(command,log):
    print('COMMAND',list(map(str,command)),flush=True)
    with log.open('a',buffering=1) as stream:
        return subprocess.run(list(map(str,command)),cwd=ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT).returncode
while not manifest.exists():status(state='waiting_for_general_assets');time.sleep(5)
assets=json.loads(manifest.read_text());assert len(assets)==12
assert not {'hammer','screwdriver','drill','clamp','scissors'} & {x['name'] for x in assets}
if not all((generation/x['name']/'generation.json').exists() for x in assets):
    iterations=1500 if a.version=='v2' else 3000
    status(state='generating_ability_grasp_labels',objects=len(assets),candidates_per_object=64,iterations=iterations)
    command=[ROOT/'.venv-dexgraspnet/bin/python',ROOT/'scripts/generate_dexgraspnet_psyonic.py','--object','all','--manifest',manifest,
             '--batch-size','64','--iterations',str(iterations),'--samples','512' if a.version=='v1' else '2000',
             '--seed','91','--output',generation]
    if a.version!='v1':command+=['--initialize-from',OUT/('structured-seeds' if a.version=='v3' else 'teacher-generation-v1'),'--penetration-weight','800']
    if a.version=='v3':command+=['--table-weight','0','--tactile-contacts-only']
    if run(command,OUT/f'teacher-generation-{a.version}.log'):status(state='failed',stage='label_generation');raise SystemExit(1)
for asset in assets:
    name=asset['name'];directory=physics/name;directory.mkdir(parents=True,exist_ok=True)
    if (directory/'evaluation.json').exists():continue
    for attempt in range(1,5):
        status(state='validating_grasp_labels',object=name,attempt=attempt)
        command=[ROOT/'python.sh',ROOT/'scripts/evaluate_dexgraspnet_isaac.py','--kit_args=--disable omni.kit.telemetry',
                 '--method','DexGraspNet','--object',name,'--asset-manifest',manifest,'--grasps',generation/name/'grasps.npz',
                 '--protocol','static','--trials','64','--seed','191','--output',directory]
        if run(command,directory/f'attempt-{attempt}.log')==0:break
    else:status(state='failed',stage='label_physics',object=name);raise SystemExit(1)
counts={x['name']:json.loads((physics/x['name']/'evaluation.json').read_text())['successes'] for x in assets}
status(state='complete',retained_grasps_by_object=counts,total_retained=sum(counts.values()))
print('DRO LABELS COMPLETE',counts,flush=True)
