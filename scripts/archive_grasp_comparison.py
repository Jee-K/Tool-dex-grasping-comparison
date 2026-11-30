"""Archive exact local adapters, pinned upstream revisions and final provenance."""
import hashlib,json,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/comparison-v1';report=json.loads((OUT/'comparison.json').read_text());assert report['state']=='complete'
archive=OUT/'source-archive';archive.mkdir(exist_ok=True)
patterns=['*dexgrasp*.py','*gendexgrasp*.py','*dro*.py','*graspit*.py','*dexzero*.py','*grasp_comparison*.py','grasp_benchmark_shared.py','native_grasp_task.py','ur5_kinematics.py','robot_interface.py','robot_collision.py','secure_grasp_metrics.py','pose_reaching_math.py']
selected={p for pattern in patterns for p in (ROOT/'scripts').glob(pattern)}
for p in selected:shutil.copy2(p,archive/p.name)
shutil.copytree(ROOT/'scripts/graspit_batch',archive/'graspit_batch',dirs_exist_ok=True)
shutil.copytree(ROOT/'configs/comparison-v1',archive/'protocol',dirs_exist_ok=True)
for name in ('MULTI_METHOD_COMPARISON.txt','OFF_THE_SHELF_COMPARISONS.txt','GRASP_COMPARISON.txt','README.txt','GENDEXGRASP.txt','TODO.txt','view-grasp-comparison.sh','run-grasp-comparison.sh'):
    shutil.copy2(ROOT/name,archive/name)
revisions={}
for name in ('DexGraspNet-table','GenDexGrasp','DRO-Grasp','graspit','DexGrasp-Zero','IsaacLab'):
    repo=ROOT/'vendor'/name
    revisions[name]=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    diff=subprocess.check_output(['git','-C',str(repo),'diff'],text=True);(archive/(name+'-local.patch')).write_text(diff)
versions_code="import importlib.metadata as m,json,platform; names=['torch','numpy','scipy','mujoco','trimesh','triton','warp-lang','isaacsim']; out={'python':platform.python_version()};\nfor name in names:\n try: out[name]=m.version(name)\n except m.PackageNotFoundError: pass\nprint(json.dumps(out))"
versions={}
for name,python in [('optimization',ROOT/'.venv-dexgraspnet/bin/python'),('physics',ROOT/'vendor/IsaacLab/.venv/bin/python')]:
    versions[name]=json.loads(subprocess.check_output([str(python),'-c',versions_code],text=True))
checks={str(p.relative_to(archive)):hashlib.sha256(p.read_bytes()).hexdigest() for p in archive.rglob('*') if p.is_file() and p.name!='manifest.json'}
record=dict(state='complete',revisions=revisions,versions=versions,source_sha256=checks,
            protocol='configs/comparison-v1/protocol.json',results='artifacts/comparison-v1/RESULTS.txt',
            direction_audit='artifacts/ability-pad-direction-audit.json',graspit_fk='artifacts/graspit/fk-check/report.json',graspit_seeds='artifacts/graspit/seed-check.json',
            fused_loss_checks='artifacts/gendexgrasp/fused-pair-check.json',dataset='artifacts/dro-grasp/training-v1/dataset.json',
            arm_control_check='artifacts/dexgrasp-zero/commanded-ik-check/arm-control-check.json')
(archive/'manifest.json').write_text(json.dumps(record,indent=2)+'\n');print('Archived comparison sources:',len(checks),'files')
