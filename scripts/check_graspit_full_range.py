"""Independently check GraspIt DH links against the validated coupled MJCF FK."""
import json,os,subprocess
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from dexgraspnet_psyonic import PsyonicHand,ROOT
out=ROOT/'artifacts/experiment-audit-v1/graspit-full-fk-check';out.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(71);n=32;motors=rng.uniform([.05]*5+[-2.09],[1.74]*4+[1.91,0],(n,6));R=Rotation.random(n,random_state=rng).as_matrix();p=rng.uniform(-.1,.1,(n,3))
starts=[dict(pose=np.r_[p[i]*1000,Rotation.from_matrix(R[i]).as_quat()[[3,0,1,2]]].tolist(),motors=motors[i].tolist()) for i in range(n)]
(out/'starts.json').write_text(json.dumps(starts));environment=os.environ.copy();environment.update(GRASPIT=str(ROOT/'vendor/graspit'),QT_QPA_PLATFORM='offscreen')
with (out/'graspit.log').open('w') as log:
    subprocess.run([ROOT/'artifacts/experiment-audit-v1/graspit-batch-build/ability_graspit_batch',ROOT/'artifacts/experiment-audit-v1/graspit-model-full/Ability.xml','fk',out/'starts.json',out/'fk.json'],env=environment,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=45)
got=json.loads((out/'fk.json').read_text());meta=json.loads((ROOT/'artifacts/experiment-audit-v1/graspit-model-full/model.json').read_text())
hand=PsyonicHand('cpu',71);q=np.c_[p,R[:,:,0],R[:,:,1],motors];hand.set_parameters(torch.tensor(q,dtype=torch.float32))
maximum_position=0.;maximum_angle=0.
for i,row in enumerate(got):
    k=0
    for chain in meta['chains']:
        for body,G in zip(chain['bodies'],chain['body_to_graspit_frame']):
            pose=np.array(row['links'][k]);k+=1;F=np.eye(4);F[:3,3]=pose[:3]/1000;F[:3,:3]=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix();body_pose=F@np.asarray(G)
            local=hand.current_status[body].get_matrix()[i].detach().numpy();expected=np.eye(4);expected[:3,:3]=R[i]@local[:3,:3];expected[:3,3]=p[i]+R[i]@local[:3,3]
            maximum_position=max(maximum_position,float(np.linalg.norm(body_pose[:3,3]-expected[:3,3])))
            maximum_angle=max(maximum_angle,float(Rotation.from_matrix(body_pose[:3,:3]@expected[:3,:3].T).magnitude()))
report=dict(cases=n,max_position_error_m=maximum_position,max_orientation_error_rad=maximum_angle,passed=maximum_position<1e-5 and maximum_angle<1e-4)
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(report);assert report['passed'],report
