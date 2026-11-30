"""Archive this follow-up separately, preserving the original comparison archive."""
import hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/robustness-v1'
r=json.loads((OUT/'comparison.json').read_text());assert r['state']=='complete'
archive=OUT/'source-archive';archive.mkdir(exist_ok=True)
names=['grasp_robustness_protocol.py','evaluate_grasp_robustness.py','run_grasp_robustness.py',
       'summarize_grasp_robustness.py','view_grasp_robustness.py','plot_grasp_robustness.py',
       'archive_grasp_robustness.py','check_grasp_robustness.py','grasp_benchmark_shared.py','native_grasp_task.py',
       'secure_grasp_metrics.py','pose_reaching_math.py','robot_interface.py','ur5_kinematics.py']
for n in names:shutil.copy2(ROOT/'scripts'/n,archive/n)
for n in ['ROBUSTNESS.txt','run-grasp-robustness.sh','view-grasp-robustness.sh']:shutil.copy2(ROOT/n,archive/n)
shutil.copy2(ROOT/'artifacts/tabletop-grasp/ur5e_ability.xml',archive/'ur5e_ability.xml')
shutil.copy2(OUT/'protocol.json',archive/'protocol.json')
prior=json.loads((ROOT/'artifacts/comparison-v1/source-archive/manifest.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source_sha={str(p.relative_to(archive)):sha(p) for p in archive.rglob('*') if p.is_file() and p.name!='manifest.json'}
results_sha={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.json','.npz','.csv','.txt') and 'source-archive' not in p.parts and p.name!='status.json'}
record=dict(state='complete',source_sha256=source_sha,results_sha256=results_sha,
    inherited_revisions=prior['revisions'],inherited_runtime_versions=prior['versions'],
    original_comparison='artifacts/comparison-v1',new_protocol='artifacts/robustness-v1/protocol.json')
(archive/'manifest.json').write_text(json.dumps(record,indent=2)+'\n');print('Archived robustness source/provenance',len(source_sha),'files')
