"""Generic tactile-pad/cavity starts for non-tool label generation, no learned teacher."""
import json
from pathlib import Path
import numpy as np,torch,trimesh
from scipy.spatial.transform import Rotation
from dexgraspnet_psyonic import PsyonicHand,ROOT
OUT=ROOT/'artifacts/dro-grasp/structured-seeds';OUT.mkdir(parents=True,exist_ok=True)
hand=PsyonicHand('cpu',91);m=hand.model;pool={};offset=0
for body,points in hand.candidates.items():
    sites=m.site_pos[m.site_bodyid==body]
    if len(sites):pool[hand.names[body]]=offset+np.linalg.norm(points.numpy()[:,None]-sites[None],axis=-1).argmin(0)
    offset+=len(points)
assert all(k in pool for k in ['thumb_mcp','index_int_dist','middle_int_dist','ring_int_dist','pinky_int_dist'])
assets=json.loads((ROOT/'artifacts/dro-grasp/general-assets/manifest.json').read_text());rng=np.random.default_rng(193)
for asset in assets:
    n=64;rotations=[]
    axis=int(np.argmax(asset['extents_m']));z=np.eye(3)[:,axis];x=np.eye(3)[:,(axis+1)%3];y=np.cross(z,x);basis=np.stack([x,y,z],1)
    for i in range(n):
        if i%4==0:R=Rotation.random(random_state=rng).as_matrix()
        else:R=basis@Rotation.from_euler('z',rng.uniform(-np.pi,np.pi)).as_matrix()@Rotation.from_euler('xy',rng.uniform(-.3,.3,2)).as_matrix()
        rotations.append(R)
    rotations=np.asarray(rotations);motors=rng.uniform([.35]*5+[-1.7],[1.15]*5+[-.4],(n,6))
    centers=np.array([[-.025,.045,.105],[0,.045,.10],[.015,.045,.10]])[np.arange(n)%3]+rng.normal(0,[.008,.012,.015],(n,3))
    translation=-np.einsum('nij,nj->ni',rotations,centers)
    contacts=[]
    for i in range(n):
        fingers=rng.choice(['index_int_dist','middle_int_dist','ring_int_dist','pinky_int_dist'],3,replace=False)
        contacts.append([rng.choice(pool['thumb_mcp']),*[rng.choice(pool[f]) for f in fingers]])
    out=OUT/asset['name'];out.mkdir(exist_ok=True);np.savez_compressed(out/'grasps.npz',translation=translation,rotation=rotations,motors=motors,contact_indices=np.asarray(contacts))
(OUT/'provenance.json').write_text(json.dumps(dict(learned_teacher=False,tools_used=False,seed=193,description='Actual tactile-site contact candidates, generic positive-Y cavity starts, SO3/long-axis orientations; no functional tool annotations'),indent=2)+'\n')
print('Created non-tool structured starts')
