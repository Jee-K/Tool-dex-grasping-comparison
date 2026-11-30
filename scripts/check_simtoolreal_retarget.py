"""Validate retargeting geometry before running policy-controlled physics."""
import json
from pathlib import Path
import time

import numpy as np

from simtoolreal_hand_retarget import HandRetargeter, UrdfFK, ROOT, ARM

retarget = HandRetargeter()
out = ROOT / 'artifacts/simtoolreal-psyonic'
asset = retarget.build_robot(out / 'kuka_psyonic_right_large.urdf')
for geometry in (retarget.source, retarget.target):
    q = .75*geometry.reference + .25*(geometry.lower+geometry.upper)/2
    features,jac = geometry.features(q)
    numerical=np.empty_like(jac)
    for i in range(len(q)):
        shift=np.zeros_like(q);shift[i]=1e-6
        numerical[:,i]=(geometry.features(q+shift)[0]-features)/1e-6
    assert np.max(np.abs(jac-numerical))<2e-5, (geometry.kind,np.max(np.abs(jac-numerical)))

combined=UrdfFK(asset)
rng=np.random.default_rng(7)
for _ in range(5):
    arm=rng.uniform(-1.,1.,7)
    source_q=np.zeros(len(retarget.source.fk.names))
    target_q=np.zeros(len(combined.names))
    for name,value in zip(ARM,arm):
        source_q[retarget.source.fk.indices[name]]=value
        target_q[combined.indices[name]]=value
    a=retarget.source.fk.forward(source_q);b=combined.forward(target_q)
    for link in [f'iiwa14_link_{i}' for i in range(8)]:
        assert np.allclose(a[link],b[link],atol=1e-10),link
    source_palm=a['iiwa14_link_7'][:3,:3] @ np.array([0.,-.02,.16])+a['iiwa14_link_7'][:3,3]
    actual_palm=b['ability_base'][:3,:3] @ np.array([0.,0.,.065])+b['ability_base'][:3,3]
    assert np.linalg.norm(source_palm-actual_palm)<1e-10

recording=ROOT/'artifacts/evaluations/claw-hammer-swing-down/replay.npz'
rollout=np.load(recording)['joint_positions']
samples=rollout[np.linspace(0,len(rollout)-1,24,dtype=int)]
records=[];start=time.monotonic()
for source_q in samples:
    motor,error=retarget.to_ability(source_q[7:])
    proxy,inverse_error=retarget.to_virtual_sharpa(motor)
    assert np.isfinite(motor).all() and np.isfinite(proxy).all()
    assert ((motor>=retarget.target.lower)&(motor<=retarget.target.upper)).all()
    records.append({'target_motor_rad':motor.tolist(),'forward_tip_rms_m':error,'inverse_tip_rms_m':inverse_error})
report={'passed':True,'training_run':False,'arm_kinematics_unchanged':True,'palm_centers_aligned':True,
        'analytic_jacobians_verified':True,'target_motor_count':len(retarget.target.names),
        'reflection':retarget.reflection,'mean_forward_tip_rms_m':float(np.mean([x['forward_tip_rms_m'] for x in records])),
        'max_forward_tip_rms_m':float(max(x['forward_tip_rms_m'] for x in records)),
        'mean_roundtrip_time_ms':1000*(time.monotonic()-start)/len(samples),'records':records,
        'note':'Geometry/interface check only; fingertip error is in target-hand metric scale; no grasp success claim.'}
(out/'geometry-validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))
