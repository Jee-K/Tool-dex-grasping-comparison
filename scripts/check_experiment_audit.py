"""Independent artifact, immutable-baseline, and applied-load audit."""
import json,hashlib,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1'
original={}
for p in (O/'original-result-hashes.json',R/'artifacts/comparison-v1/preserved-baselines-sha256.json',R/'artifacts/robustness-v1/preserved-baselines-sha256.json'):
 original.update(json.loads(p.read_text()))
for name,digest in original.items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest,name
static_cases=0;load_cases=0;load_trials=0
for p in sorted(O.glob('**/evaluation.json')):
 if 'closure-ablation' in str(p):continue
 d=json.loads(p.read_text())
 if 'records' not in d:continue
 rec=p.parent/'evaluation-replay.npz'
 if 'wrench_calibration' in d:
  assert d['wrench_calibration']['passed'],str(p)
  source=Path(d['baseline_report']);base=json.loads(source.read_text());assert hashlib.sha256(source.read_bytes()).hexdigest()==d['baseline_report_sha256']
  assert len(d['records'])==d['tested_grasps']*d['conditions'];load_cases+=1;load_trials+=len(d['records'])
  with np.load(rec,allow_pickle=False) as saved:
   for key in ('body_poses','object_poses','joint_positions','external_force','external_torque','relative_slip_m','rotation_slip_degrees'):assert np.isfinite(saved[key]).all(),(str(p),key)
   t=np.arange(len(saved['body_poses']))/10
   assert saved['body_poses'].shape[1]==len(d['records'])
   for i,row in enumerate(d['records']):
    parent=base['records'][row['source_trial']];assert parent['success'] and parent['grasp_index']==row['grasp_index']
    assert str(saved['conditions'][i])==row['condition']
    if row['success']:
     assert np.allclose(saved['external_force'][t>=3,i],row['peak_force_n'],atol=1e-5)
     assert np.allclose(saved['external_torque'][t>=3,i],row['peak_torque_nm'],atol=1e-6)
     assert (saved['relative_slip_m'][t>=2,i]<=.010001).all()
     assert (saved['rotation_slip_degrees'][t>=2,i]<=15.0001).all()
    if row['first_failure_seconds']>=0:
     after=t>row['first_failure_seconds']+.1
     assert np.allclose(saved['external_force'][after,i],0)
     assert np.allclose(saved['external_torque'][after,i],0)
 elif 'selected_grasps' in d:
  static_cases+=1;assert len(d['records'])==d['selected_grasps']
  assert sum(row['success'] for row in d['records'])==d['successes']
  assert all(not row['success'] or row['planned'] for row in d['records'])
  with np.load(rec,allow_pickle=False) as saved:
   for key in ('body_poses','object_poses','joint_positions'):assert np.isfinite(saved[key]).all(),(str(p),key)
generated=0;external_failures=0
for folder in ('graspit-auto32-mu08-60cpu','graspit-auto-fullrange32-mu08-60cpu','direct-general8'):
 for p in (O/folder).glob('*/generation.json'):
  metadata=json.loads(p.read_text());raw=json.loads((p.parent/'raw-results.json').read_text());g=np.load(p.parent/'grasps.npz')
  expected_count=8 if folder=='direct-general8' else 32
  assert metadata['cpu_budget_seconds_per_start']==60 and metadata['candidates']==expected_count
  assert len(raw)==expected_count
  for key in ('translation','rotation','motors','energy','epsilon','maximum_penetration','table_clearance'):assert np.isfinite(g[key]).all(),(str(p),key)
  assert np.allclose(np.linalg.det(g['rotation']),1.,atol=1e-5)
  if metadata['require_positive_epsilon']:assert np.all(~g['synthesis_valid']|(g['epsilon']>1e-6))
  for row in raw:
   if row.get('planner_exit_code',0) or row.get('quality_exit_code',0):external_failures+=1;continue
   assert 0<row['steps']<=6000 and row['cpu_budget_seconds']==60
   assert row['steps']==6000 or row['search_cpu_seconds']>=60
  generated+=1
native=json.loads((O/'graspit-native-mug-auto-60cpu/report.json').read_text());assert native['passed']
result=dict(native_reference_positive_control_passed=True,passed=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),preserved_original_files=len(original),bounded_direct_generation_cases=generated,direct_external_process_failures=external_failures,physical_cases=static_cases,load_cases=load_cases,loaded_trials=load_trials,successful_load_peaks_verified=True,parent_eligibility_verified=True,finite_replays=True)
(O/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
