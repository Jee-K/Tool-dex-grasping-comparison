"""Official Barrett/glass example: independent native planner positive control."""
import argparse,json,os,re,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT/'vendor/graspit'
p=argparse.ArgumentParser();p.add_argument('--world',default='barrettGlassDyn.xml');p.add_argument('--steps',type=int,default=1000)
p.add_argument('--binary',type=Path,default=ROOT/'artifacts/experiment-audit-v1/graspit-batch-build/ability_graspit_batch')
p.add_argument('--energy-type',default='GUIDED_AUTO_GRASP_QUALITY_ENERGY',choices=['GUIDED_AUTO_GRASP_QUALITY_ENERGY','AUTO_GRASP_QUALITY_ENERGY'])
p.add_argument('--output',type=Path,default=ROOT/'artifacts/experiment-audit-v1/graspit-reference');a=p.parse_args();OUT=a.output;OUT.mkdir(exist_ok=True)
world=ET.parse(REPO/'worlds'/a.world).getroot()
def pose(node):
    values=np.array([float(x) for x in re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?',node.find('transform/fullTransform').text)])
    R=Rotation.from_quat(values[[1,2,3,0]]).as_matrix();T=np.eye(4);T[:3,:3]=R;T[:3,3]=values[4:];return T
obj=world.find('graspableBody');robot=next(x for x in world.findall('robot') if 'Barrett' in x.findtext('filename'))
T=np.linalg.inv(pose(obj))@pose(robot);rng=np.random.default_rng(71);results=[]
env=os.environ.copy();env.update(GRASPIT=str(REPO),QT_QPA_PLATFORM='offscreen')
for i in range(4):
    directory=OUT/f'restart-{i}';directory.mkdir(exist_ok=True);initial=T.copy()
    if i:initial[:3,3]+=rng.uniform(-3,3,3)
    q=Rotation.from_matrix(initial[:3,:3]).as_quat()[[3,0,1,2]]
    start=[dict(pose=np.r_[initial[:3,3],q].tolist(),motors=[0.,0.,0.,0.] if a.world=='plannerMug.xml' else [0.,.9,.9,.9])]
    (directory/'start.json').write_text(json.dumps(start))
    cmd=[a.binary,REPO/robot.findtext('filename'),REPO/obj.findtext('filename'),
         directory/'start.json',directory/'result.json',str(a.steps),str(71+i),a.energy_type]
    with (directory/'planner.log').open('w') as log:
        try:code=subprocess.run(list(map(str,cmd)),env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240).returncode
        except subprocess.TimeoutExpired:code=124
    p=directory/'result.json';candidate=Path(str(p)+'.candidate')
    if not p.exists() and candidate.exists():p=candidate
    row=json.loads(p.read_text())[0] if p.exists() else dict(synthesis_valid=False,epsilon=-1)
    row['exit_code']=code;results.append(row);print('REFERENCE',i,row.get('epsilon'),code,flush=True)
report=dict(source='Official worlds/'+a.world+', Barrett hand/object relative pose',
    energy='Released '+a.energy_type,native_simulator='GraspIt',starts=4,steps=a.steps,results=results,
    passed=any(x.get('epsilon',-1)>1e-6 for x in results))
(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
