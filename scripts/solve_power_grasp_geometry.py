"""Search an airborne whole-hand wrap, requiring thumb, palm and all four fingers.

MuJoCo performs geometry queries only; candidates must subsequently pass PhysX
pickup and retention tests. This is not policy training or a success claim.
"""
import argparse,copy,json,time,xml.etree.ElementTree as ET
from pathlib import Path
import mujoco,numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=1);p.add_argument('--iterations',type=int,default=180);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
source=ROOT/'vendor/ability-hand-api/python/ah_simulators/mujoco_xml/universal_robots_ur5e/ur5e.xml'
tree=ET.parse(source);root=tree.getroot();root.find('compiler').set('meshdir',str(source.parent/'assets'))
world=root.find('worldbody');hand=copy.deepcopy(next(b for b in root.iter('body') if b.get('name')=='ability_hand'))
for body in list(world):world.remove(body)
for key in list(root.findall('keyframe')):root.remove(key)
for actuators in list(root.findall('actuator')):root.remove(actuators)
hand.set('pos','0 0 0');hand.attrib.pop('euler',None);hand.set('quat','1 0 0 0');ET.SubElement(hand,'freejoint',name='hand_base');world.append(hand)
ET.SubElement(world,'geom',name='table',type='box',pos='.55 -.03 .38',size='.35 .425 .02')
tool=ET.SubElement(world,'body',name='hammer',pos='.56 -.055 .60',quat='.70710678 0 0 .70710678')
# Match the small resting tilt measured from the actual PhysX scene.
sample=json.loads((ROOT/'artifacts/tabletop-grasp/validation/table-scene-validation.json').read_text())['sample_tool_poses_xyzw'][0]
Rt=Rotation.from_quat(sample[3:]).as_matrix();yaw=np.arctan2(Rt[1,0],Rt[0,0]);Rt=Rotation.from_euler('z',np.pi/2-yaw).as_matrix()@Rt
q=Rotation.from_matrix(Rt).as_quat();tool.set('quat',' '.join(map(str,q[[3,0,1,2]])))
for i in range(5):
 mesh=ROOT/f'vendor/simtoolreal/assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer_collision/decomp_{i}.obj'
 ET.SubElement(root.find('asset'),'mesh',name=f'tool_{i}',file=str(mesh))
 ET.SubElement(tool,'geom',name=f'tool_{i}',type='mesh',mesh=f'tool_{i}')
m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));d=mujoco.MjData(m)
qids={mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,i):m.jnt_qposadr[i] for i in range(m.njnt)}
table=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'table');tool_ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,f'tool_{i}') for i in range(5)]
hand_ids=[g for g in range(m.ngeom) if m.geom_contype[g] and g not in [table,*tool_ids]]
thumb=[g for g in hand_ids if mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g]))=='thumb_mcp'][0]
tips=[g for g in hand_ids if mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])).endswith('_int_dist')]
H=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])

segment=np.zeros(6);calls=0;best=np.inf;started=time.monotonic()
palm=[g for g in hand_ids if mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g]))=='ability_hand']
fingers={f:[g for g in hand_ids if mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) in (f+'_prox',f+'_int_dist')] for f in ('index','middle','ring','pinky')}
def distance(g,h):
 z=mujoco.mj_geomDistance(m,d,int(g),int(h),.5,segment)
 return z
def gap(gs):
 return min((distance(g,h) for g in gs for h in tool_ids),key=abs)
def objective(x,details=False):
 global calls,best
 R=H@Rotation.from_euler('xyz',x[3:6]).as_matrix();pos=np.array([.56,-.055,.60])-R@x[:3];q=Rotation.from_matrix(R).as_quat()
 d.qpos[:3]=pos;d.qpos[3:7]=q[[3,0,1,2]]
 for i,f in enumerate(('index','middle','ring','pinky')):
  d.qpos[qids[f+'_mcp']]=x[6+i];d.qpos[qids[f+'_pip']]=max(.767,.72349796+1.05851325*x[6+i])
 d.qpos[qids['thumb_mcp']]=x[10];d.qpos[qids['thumb_cmc']]=x[11];mujoco.mj_forward(m,d)
 gaps=[gap([thumb]),*(gap(gs) for gs in fingers.values()),gap(palm)]
 pen=0.;table_pen=0.
 for c in d.contact[:d.ncon]:
  g,h=int(c.geom1),int(c.geom2)
  if g in hand_ids and h in hand_ids:
   b1,b2=m.geom_bodyid[[g,h]]
   if m.body_parentid[b1]!=b2 and m.body_parentid[b2]!=b1:pen+=max(0.,-c.dist-.0005)
  elif (g in hand_ids and h in tool_ids) or (h in hand_ids and g in tool_ids):pen+=max(0.,-c.dist-.0007)
  elif (g in hand_ids and h==table) or (h in hand_ids and g==table):table_pen+=max(0.,-c.dist)
 score=sum(abs(v) for v in gaps)+2*max(abs(v) for v in gaps)+30*pen+30*table_pen
 calls+=1
 if score<best:
  best=score
  if calls%200<10:print('best',score,'gaps',gaps,flush=True)
 if details:return dict(score=score,gaps_m=dict(zip(('thumb','index','middle','ring','pinky','palm'),gaps)),penetration_sum_m=pen,tool_in_hand_m=x[:3].tolist(),euler_xyz=x[3:6].tolist(),hand_targets_rad=x[6:].tolist(),parameters=x.tolist(),wrist_position_m=pos.tolist(),wrist_rotation=R.tolist(),geometry_only=True)
 return score
bounds=[(-.055,.035),(-.005,.065),(.065,.135),(-1.5,1.5),(-.8,.8),(-1.2,1.2)]+[(.25,1.4)]*4+[(.05,1.4),(-2.05,-.1)]
r=differential_evolution(objective,bounds,seed=a.seed,maxiter=a.iterations,popsize=12,tol=.0003,polish=True,workers=1)
result=objective(r.x,True);result.update(calls=calls,seconds=time.monotonic()-started,tool_quaternion_xyzw=Rotation.from_matrix(Rt).as_quat().tolist())
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
