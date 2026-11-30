"""UR5e feasibility and collision-checked approach planning; no dynamics in MuJoCo."""
import xml.etree.ElementTree as ET
import os,itertools
from pathlib import Path
import mujoco,numpy as np
from scipy.spatial.transform import Rotation
from ur5_kinematics import UR5Kinematics
from robot_interface import ARM_JOINTS,HAND_MOTORS,COUPLINGS
ROOT=Path(__file__).resolve().parents[1]

class SceneCollision:
    def __init__(self,asset):
        source=ROOT/'artifacts/tabletop-grasp/ur5e_ability.xml';root=ET.parse(source).getroot()
        root.find('worldbody/body[@name="base"]').set('pos','0 0 .12')
        for node in list(root.findall('keyframe')):root.remove(node)
        world=root.find('worldbody');ET.SubElement(world,'geom',name='floor',type='plane',size='2 2 .1')
        ET.SubElement(world,'geom',name='table',type='box',pos='.55 -.03 .38',size='.35 .425 .02')
        tool=ET.SubElement(world,'body',name='dgn_tool',mocap='true',pos='.55 0 .5')
        for i,file in enumerate(asset['collision_parts']):
            name=f'dgn_mesh_{i}';ET.SubElement(root.find('asset'),'mesh',name=name,file=file)
            ET.SubElement(tool,'geom',type='mesh',mesh=name)
        # Native simulation uses manufacturer collision geometry. Visual meshes
        # are not substituted here, so filters match its physical collision model.
        self.model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));self.data=mujoco.MjData(self.model)
        m=self.model;self.jids={mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,i):m.jnt_qposadr[i] for i in range(m.njnt)}
        self.hand_root=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'ability_hand')
        self.hand_body_names=set()
        for body in range(m.nbody):
            ancestor=body
            while ancestor>self.hand_root:ancestor=int(m.body_parentid[ancestor])
            if ancestor==self.hand_root:self.hand_body_names.add(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,body))
        self.tool=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'dgn_tool');self.calls=0;self.last_collision=None

    def set_tool(self,pose):
        self.data.mocap_pos[0]=pose[:3];self.data.mocap_quat[0]=np.asarray(pose)[[6,3,4,5]]

    def full(self,arm,hand):
        q={**dict(zip(ARM_JOINTS,arm)),**dict(zip(HAND_MOTORS,hand))}
        for pip,mcp in COUPLINGS.items():q[pip]=np.clip(.72349796+1.05851325*q[mcp],.767,2.609)
        return q

    def check(self,arm,hand,allow_hand_object=False):
        self.last_collision=None
        for name,value in self.full(arm,hand).items():self.data.qpos[self.jids[name]]=value
        mujoco.mj_forward(self.model,self.data);self.calls+=1
        for contact in self.data.contact[:self.data.ncon]:
            if contact.dist>=-.0005:continue
            b1,b2=[int(self.model.geom_bodyid[int(g)]) for g in (contact.geom1,contact.geom2)]
            if b1==self.tool or b2==self.tool:
                other=b2 if b1==self.tool else b1
                if other==0:continue  # the object rests on the table/floor
                ancestor=other
                while ancestor>self.hand_root:ancestor=int(self.model.body_parentid[ancestor])
                if allow_hand_object and ancestor==self.hand_root and contact.dist>=-.002:continue
                self.last_collision=dict(bodies=[mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,b) for b in (b1,b2)],penetration_m=float(-contact.dist));return True
            if b1==b2:continue
            if b1 and b2 and (self.model.body_parentid[b1]==b2 or self.model.body_parentid[b2]==b1):continue
            self.last_collision=dict(bodies=[mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,b) for b in (b1,b2)],penetration_m=float(-contact.dist));return True
        return False

    def edge(self,start,end,hand,allow_hand_object=False):
        count=max(2,int(np.ceil(np.abs(end-start).max()/.08)))
        return all(not self.check((1-u)*start+u*end,hand,allow_hand_object) for u in np.linspace(0,1,count+1))

    def rrt(self,start,goal,hand,rng,iterations=350):
        if self.check(start,hand) or self.check(goal,hand):return None
        if self.edge(start,goal,hand):return [start,goal]
        trees=[[(start,-1)],[(goal,-1)]]
        def extend(tree,target):
            distances=np.array([np.linalg.norm(q-target) for q,parent in tree]);i=int(distances.argmin());q=tree[i][0]
            delta=target-q;proposal=q+delta*min(1.,.3/max(np.linalg.norm(delta),1e-9))
            if not self.edge(q,proposal,hand):return None
            tree.append((proposal,i));return len(tree)-1
        def path(tree,i):
            result=[]
            while i>=0:result.append(tree[i][0]);i=tree[i][1]
            return result[::-1]
        lower=np.maximum(start-np.pi,-2*np.pi);upper=np.minimum(start+np.pi,2*np.pi);lower[2]=max(lower[2],-3.1415);upper[2]=min(upper[2],3.1415)
        for step in range(iterations):
            which=step%2;A=trees[which];B=trees[1-which]
            target=B[0][0] if rng.random()<.15 else rng.uniform(lower,upper)
            i=extend(A,target)
            if i is None:continue
            target=A[i][0]
            for _ in range(50):
                j=extend(B,target)
                if j is None:break
                if np.linalg.norm(B[j][0]-target)<1e-5:
                    a=path(A,i);b=path(B,j)
                    result=a+b[::-1][1:]
                    return result if which==0 else result[::-1]
        return None

def plan_grasp(checker,grasp,tool_pose,home,protocol,seed):
    kin=UR5Kinematics();rng=np.random.default_rng(seed)
    def solve(position,rotation,reference):
        raw=kin.inverse(position,rotation,reference)
        near=reference+(raw-reference+np.pi)%(2*np.pi)-np.pi
        limits=np.full(6,2*np.pi);limits[2]=3.1415
        return np.where(abs(near)<=limits,near,raw)
    object_R=Rotation.from_quat(tool_pose[3:]).as_matrix()
    position=tool_pose[:3]+object_R@grasp['translation'];R=object_R@grasp['rotation'];closed=grasp['motors'].copy()
    seeds=[home,np.array([0.,-1.2,-1.6,-1.8,1.57,0.]),np.array([0.,-1.2,1.6,-1.8,-1.57,0.])]
    if protocol=='static':position=position+np.array([0.,0.,.15])
    # Preserve the first three legacy attempts; only search other elbow/wrist
    # branches after these fail. A failed local solve is not proof of geometric
    # unreachability. Fixed seeds are independent of grasp physics outcomes.
    extra=int(os.environ.get('GRASP_IK_EXTRA_SEEDS','12'))
    alternatives=[np.array([shoulder,-1.2,elbow,-1.8,wrist,0.])
                  for shoulder,elbow,wrist in itertools.product((-2.,0.,2.),(-1.6,1.6),(-1.57,1.57))]
    seeds+=alternatives[:extra]
    errors=[]
    for seed_arm in seeds:
        try:
            final=solve(position,R,seed_arm)
            if checker.check(final,closed,allow_hand_object=True):
                errors.append('final_collision');collision=checker.last_collision or {};bodies=collision.get('bodies',[])
                # Hand self-collision is invariant to the arm branch. Very deep
                # hand/table or hand/object collisions also cannot be repaired
                # by another IK solution within the solver's2mm pose tolerance.
                # The1cm cutoff is deliberately conservative; shallow contacts
                # and all arm collisions continue through every fixed seed.
                fixed_self=len(bodies)==2 and all(b in checker.hand_body_names for b in bodies)
                fixed_deep=any(b in checker.hand_body_names for b in bodies) and any(b in ('world','dgn_tool') for b in bodies) and collision.get('penetration_m',0)>.01
                if os.environ.get('GRASP_FAST_REJECT','1')!='0' and (fixed_self or fixed_deep):
                    return dict(valid=False,reason='final_collision',attempts=errors,last_collision=collision,invariant_hand_collision=True)
                continue
            if protocol=='static':return dict(valid=True,final_arm=final,closed=closed,path=[final],close_arm=final,lift_arm=final)
            pre_position=position+np.array([0,0,.10]);pre=solve(pre_position,R,final)
            opened=closed.copy();opened[:5]=np.maximum(.02,opened[:5]-.5)
            if checker.check(pre,opened):errors.append('pregrasp_collision');continue
            # Approach with an open/preshaped hand, progressively closing over
            # the last half. Every waypoint is checked against tool/table/self.
            approach=[];previous=pre;bad=False
            for u in np.linspace(0,1,16)[1:]:
                arm=solve((1-u)*pre_position+u*position,R,previous)
                grip=opened+np.clip((u-.5)*2,0,1)*(closed-opened)
                if checker.check(arm,grip,allow_hand_object=u>.8):bad=True;break
                approach.append((arm,grip));previous=arm
            if bad:errors.append('approach_collision');continue
            lift_path=[];previous=final;bad=False
            for u in np.linspace(0,1,10)[1:]:
                arm=solve(position+np.array([0.,0.,.12*u]),R,previous)
                predicted_tool=tool_pose.copy();predicted_tool[2]+=.12*u;checker.set_tool(predicted_tool)
                if checker.check(arm,closed,allow_hand_object=True):bad=True;break
                lift_path.append(arm);previous=arm
            checker.set_tool(tool_pose)
            if bad:errors.append('lift_collision');continue
            lifted=lift_path[-1]
            path=checker.rrt(home,pre,opened,rng)
            if path is None:errors.append('transit_path');continue
            return dict(valid=True,final_arm=final,closed=closed,opened=opened,path=path,approach=approach,close_arm=final,lift_arm=lifted,lift_path=lift_path)
        except RuntimeError:errors.append('ik_unreachable')
    return dict(valid=False,reason=errors[-1] if errors else 'no_solution',attempts=errors,last_collision=checker.last_collision)
