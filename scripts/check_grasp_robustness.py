"""Audit retained-parent eligibility, real peak loads, records and immutability."""
import hashlib,json
from pathlib import Path
import numpy as np
from grasp_robustness_protocol import METHODS
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/robustness-v1'
report=json.loads((OUT/'comparison.json').read_text());assert report['state']=='complete'
cases=0;trials=0;candidates=0;calibrations=0
for row in report['rows']:
    family,run=METHODS[row['method']];folder=OUT/family/row['object']
    r=json.loads((folder/'evaluation.json').read_text());cases+=1;candidates+=r['tested_grasps'];trials+=len(r['records'])
    baseline=ROOT/'artifacts'/family/run/row['object']/'static'
    source=json.loads((baseline/'evaluation.json').read_text())
    assert r['baseline_retained']==source['successes']
    if not r['tested_grasps']:continue
    calibrations+=1;assert r['wrench_calibration']['passed']
    assert hashlib.sha256((folder/'ur5e_ability.xml').read_bytes()).digest()==hashlib.sha256((baseline/'ur5e_ability.xml').read_bytes()).digest()
    with np.load(folder/'evaluation-replay.npz',allow_pickle=False) as d:
        assert d['body_poses'].shape[:2]==(130,len(r['records']))
        for key in ('body_poses','object_poses','joint_positions','external_force','external_torque','relative_slip_m','rotation_slip_degrees'):assert np.isfinite(d[key]).all(),(str(folder),key)
        times=np.arange(130)/10
        for i,x in enumerate(r['records']):
            parent=source['records'][x['source_trial']];assert parent['success'] and parent['grasp_index']==x['grasp_index']
            assert str(d['conditions'][i])==x['condition'] and int(d['source_trials'][i])==x['source_trial']
            if x['success']:
                assert np.allclose(d['external_force'][times>=3,i],x['peak_force_n'],atol=1e-5)
                assert np.allclose(d['external_torque'][times>=3,i],x['peak_torque_nm'],atol=1e-6)
                assert (d['relative_slip_m'][times>=2,i]<=.010001).all()
                assert (d['rotation_slip_degrees'][times>=2,i]<=15.0001).all()
            if x['first_failure_seconds']>=0:
                after=times>x['first_failure_seconds']+.1
                assert np.allclose(d['external_force'][after,i],0) and np.allclose(d['external_torque'][after,i],0)
assert cases==20 and candidates==72 and trials==1296 and calibrations==13
snapshot=json.loads((OUT/'preserved-baselines-sha256.json').read_text())
for name,digest in snapshot.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
record=dict(passed=True,method_tool_cases=cases,retained_grasps=candidates,loaded_trials=trials,free_body_calibrations=calibrations,
    finite_replays=True,successful_peak_loads_verified=True,load_removal_after_failure_verified=True,
    parent_success_eligibility_verified=True,preserved_baseline_files=len(snapshot))
(OUT/'final-verification.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
