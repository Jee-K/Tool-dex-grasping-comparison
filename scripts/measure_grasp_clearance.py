"""Geometry-only check of per-digit gaps in measured physics replays."""
import argparse,json,xml.etree.ElementTree as ET
from pathlib import Path
import mujoco,numpy as np

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--recording',type=Path,required=True);p.add_argument('--environment',type=int,required=True)
p.add_argument('--frame',type=int,default=-1);p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
root=ET.parse(ROOT/'artifacts/tabletop-grasp/ur5e_ability.xml').getroot()
world=root.find('worldbody');base=next(b for b in world.findall('body') if b.get('name')=='base');base.set('pos','0 0 .12')
tool=ET.SubElement(world,'body',name='measured_hammer');ET.SubElement(tool,'freejoint',name='measured_tool_pose')
for i in range(5):
    path=ROOT/f'vendor/simtoolreal/assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer_collision/decomp_{i}.obj'
    ET.SubElement(root.find('asset'),'mesh',name=f'tool_{i}',file=str(path))
    ET.SubElement(tool,'geom',name=f'tool_{i}',type='mesh',mesh=f'tool_{i}',contype='1',conaffinity='1')
m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));d=mujoco.MjData(m)
r=np.load(a.recording,allow_pickle=False)
names=r['joint_names'];q=r['joint_positions'][a.frame,a.environment];po=r['object_poses'][a.frame,a.environment]
for name,value in zip(names,q):d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,str(name))]]=value
addr=m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,'measured_tool_pose')]
d.qpos[addr:addr+7]=np.r_[po[:3],po[[6,3,4,5]]];mujoco.mj_forward(m,d)
tool_ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,f'tool_{i}') for i in range(5)]
digits={'thumb':('thumb_mcp',),'palm':('ability_hand',)}
digits.update({f:(f+'_prox',f+'_int_dist') for f in ('index','middle','ring','pinky')})
gaps={}
for name,bodies in digits.items():
    gs=[g for g in range(m.ngeom) if m.geom_contype[g] and mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) in bodies]
    gaps[name]=min(float(mujoco.mj_geomDistance(m,d,int(g),int(h),.5,None)) for g in gs for h in tool_ids)
report=dict(geometry_only=True,recording=str(a.recording),environment=a.environment,frame=a.frame,signed_gap_m=gaps,
            within_3mm_fingers=[f for f in ('index','middle','ring','pinky') if -.003<gaps[f]<.003])
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
