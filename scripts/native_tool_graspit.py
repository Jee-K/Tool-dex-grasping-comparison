"""Native GraspIt Barrett, seeded simulated annealing with guided autograsp quality."""
import concurrent.futures
import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/native-tool-baselines-v1/graspit-preshapes'
REPO=ROOT/'vendor/graspit'
BINARY=ROOT/'artifacts/native-tool-baselines-v1/graspit-build/ability_graspit_batch'
HAND=REPO/'models/robots/Barrett/Barrett.xml'

def run_job(job):
    folder,start,seed=job
    folder.mkdir(exist_ok=True)
    final=folder/'planner.json'
    if final.exists():return
    path=folder/'start.json'
    path.write_text(json.dumps([start]))
    raw=folder/'raw.json'
    cmd=[BINARY,HAND,folder.parent/'object.xml',path,raw,'1000',str(seed),'GUIDED_AUTO_GRASP_QUALITY_ENERGY']
    env=dict(os.environ,GRASPIT=str(REPO),QT_QPA_PLATFORM='offscreen',GRASPIT_CONTACT_FRICTION='.8')
    with (folder/'planner.log').open('w') as f:
        try:code=subprocess.run(list(map(str,cmd)),env=env,cwd=folder,stdout=f,stderr=subprocess.STDOUT,timeout=240).returncode
        except subprocess.TimeoutExpired:code=124
    candidate=Path(str(raw)+'.candidate')
    if raw.exists():row=json.loads(raw.read_text())[0]
    elif candidate.exists():row=json.loads(candidate.read_text())[0]
    else:row={'synthesis_valid':False}
    row.update(exit_code=code,seed=seed)
    final.with_suffix('.tmp').write_text(json.dumps(row,indent=2))
    final.with_suffix('.tmp').replace(final)

def main():
    jobs=[]
    for i,a in enumerate(json.loads((ROOT/'artifacts/tool-assets-v3/manifest.json').read_text())):
        dest=OUT/a['name'];dest.mkdir(parents=True,exist_ok=True)
        mesh=trimesh.load(a['collision'],force='mesh')
        coords=',\n'.join(' '.join(map(str,v)) for v in mesh.vertices*1000)
        faces=',\n'.join(', '.join(map(str,[*f,-1])) for f in mesh.faces)
        (dest/'object.iv').write_text('#Inventor V2.1 ascii\nSeparator { Coordinate3 { point [\n'+coords+'\n] } IndexedFaceSet { coordIndex [\n'+faces+'\n] } }\n')
        inertial=ET.parse(a['urdf']).find('.//inertial')
        inertia=inertial.find('inertia').attrib
        order=('ixx','ixy','ixz','ixy','iyy','iyz','ixz','iyz','izz')
        moments=' '.join(str(float(inertia[k])*1e6/a['mass_kg']) for k in order)
        assert inertial.find('origin') is None
        (dest/'object.xml').write_text(f'<root><material>rubber</material><mass>{1000*a["mass_kg"]}</mass><cog>0 0 0</cog><inertia_matrix>{moments}</inertia_matrix><geometryFile>object.iv</geometryFile></root>')
        rng=np.random.default_rng(81+i*1000)
        points,idx=trimesh.sample.sample_surface(mesh,32,seed=rng)
        for j,(point,face) in enumerate(zip(points,idx)):
            toward=-mesh.face_normals[face]
            x=np.cross(toward,[1,0,0] if abs(toward[0])<.9 else [0,1,0]);x/=np.linalg.norm(x)
            r=Rotation.from_matrix(np.stack([x,np.cross(toward,x),toward],axis=1))*Rotation.from_euler('z',rng.uniform(-np.pi,np.pi))
            p=np.r_[1000*point-105*toward,r.as_quat()[[3,0,1,2]]]
            jobs.append((dest/f'{j:03d}',{'pose':p.tolist(),'motors':[0,0,0,0]},81+i*1000+j))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_job,jobs))
    print('GraspIt restarts complete',len(jobs))
if __name__=='__main__':main()
