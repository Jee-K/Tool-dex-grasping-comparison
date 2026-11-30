"""Frozen DexGrasp-Zero actor with explicit UR5e/coupling transfer adapters."""
import hashlib,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,torch,trimesh
from scipy.spatial.transform import Rotation
from dexgrasp_model import load_actor,SOURCE,WEIGHTS
from dexgrasp_bridge import RAW_JOINTS,NODE_BODIES,CONTACT_BODIES,DexGraspBridge
from ur5_kinematics import UR5Kinematics
from dexgraspnet_planning import SceneCollision

def install_native_sensor(e,sim):
    """Add the native actor's extra thumb channel after scene initialization."""
    from pxr import Usd,UsdPhysics
    from isaaclab.sensors import ContactSensor,ContactSensorCfg
    for prim in Usd.PrimRange(sim.stage.GetPrimAtPath('/World/envs/env_0/Robot')):
        if prim.GetName()=='thumb_metacarp' and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            e.contact_sensors['thumb_metacarp']=ContactSensor(ContactSensorCfg(prim_path=str(prim.GetPath()).replace('/env_0/','/env_.*/'),filter_prim_paths_expr=[e.hammer_contact.cfg.prim_path],update_period=0.))
            e.contact_sensors['thumb_metacarp']._initialize_callback(None)
    assert 'thumb_metacarp' in e.contact_sensors

class ArmKinematics:
    def __init__(self,device):
        self.chain=[]
        for pose,axis in UR5Kinematics().chain:
            self.chain.append((torch.tensor(pose,dtype=torch.float32,device=device),None if axis is None else torch.tensor(axis,dtype=torch.float32,device=device)))
    def __call__(self,q):
        n=len(q);T=torch.eye(4,device=q.device).expand(n,-1,-1).clone();T[:,2,3]=.12;origins=[];axes=[];index=0
        for pose,axis in self.chain:
            T=T@pose
            if axis is None:continue
            origins.append(T[:,:3,3].clone());axes.append((T[:,:3,:3]@axis[:,None]).squeeze(-1))
            x,y,z=axis;K=torch.stack((x*0,-z,y,z,x*0,-x,-y,x,x*0)).reshape(3,3)
            angle=q[:,index];M=torch.eye(4,device=q.device).expand(n,-1,-1).clone()
            M[:,:3,:3]=torch.eye(3,device=q.device)+angle.sin()[:,None,None]*K+(1-angle.cos())[:,None,None]*(K@K)
            T=T@M;index+=1
        p=T[:,:3,3];J=torch.stack([torch.cat((torch.cross(axis,p-origin,dim=-1),axis),-1) for axis,origin in zip(axes,origins)],-1)
        return T,J

class NativeDexZero:
    def __init__(self,e,asset,valid,lift_after=12.,lift_height=.12):
        self.e=e;self.asset=asset;self.valid=np.asarray(valid,dtype=bool);self.actor,self.hand_type=load_actor(e.device)
        self.actor.requires_grad_(False);self.kin=ArmKinematics(e.device);self.checker=SceneCollision(asset)
        self.checker.set_tool(np.array([5.,5.,5.,0,0,0,1]))  # physics handles tool contacts; guard robot/table only
        self.qids=[e.names.index(n) for n in RAW_JOINTS];self.bodyids=[e.robot.body_names.index(n) for n in NODE_BODIES]
        self.offsets=np.zeros((16,3));self.offsets[3]=[.065,.016,0];self.offsets[[6,9,12,15]]=[.035,-.018,0]
        mesh=trimesh.load(asset['visual'],force='mesh');self.cloud=trimesh.sample.sample_surface(mesh,200,seed=81)[0];self.center=np.asarray(mesh.centroid)
        self.initial_wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id].cpu().numpy().copy();self.initial_R=Rotation.from_quat(self.initial_wrist[:,3:]).as_matrix()
        self.initial_object_R=Rotation.from_quat(e.hammer.data.root_link_pose_w.torch[:,3:].cpu().numpy()).as_matrix()
        points=self.keypoints();self.hand_center=np.einsum('ni,nij->nj',(points[:,[5,8,11,14]].mean(1)+points[:,3])/2-points[:,0],self.initial_R)
        q=e.robot.data.joint_pos.torch[:,self.qids].cpu().numpy();self.last_target=np.c_[np.zeros((e.num_envs,6)),q]
        self.lift_after=lift_after;self.lift_height=lift_height;self.lift_target=None;self.blocked=np.zeros(e.num_envs,dtype=int)
        self.report=dict(checkpoint=str(WEIGHTS),checkpoint_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),strict_weights_loaded=True,
                         retraining=False,observation_dim=184,action_dim=16,training_hand='Ability (seen hand)',backend='PhysX transfer from RaiSim',
                         mapping='Free wrist residual through verified analytic UR5e Jacobian; ten finger targets projected to six coupled motors',
                         camera_input=False,affordance='Whole object; ground-truth mesh/pose',control_hz=60,source_control_hz=100,
                         lift_guidance='Disabled during grasp-proposal generation' if lift_after>=1e8 else f'After {lift_after}s, latch wrist translation +{lift_height}m; actor remains active',
                         lift_after_seconds=lift_after,lift_height_m=lift_height,
                         arm_control='Resolved-rate IK integrated in commanded joint coordinates; preserves PD gravity offset',
                         collision_guard='Robot/table only; tool contacts handled by common PhysX collision solver')
        # Reuse the existing independently checked policy-URDF keypoint audit.
        class Check:pass
        check=Check();check.joints=ET.parse(SOURCE/'rsc/ability_hand/ability_hand_right_envusing.urdf').getroot().findall('joint')
        check.keypoints=lambda:self.keypoints()[0];check.initial_wrist=self.initial_wrist[0];check.initial_rotation=self.initial_R[0];check.report=self.report
        DexGraspBridge.verify_fk(check,q[0])
        T,J=self.kin(e.robot.data.joint_pos.torch[:,e.arm_ids]);actual=e.robot.data.body_link_pose_w.torch[:,e.wrist_id,:3]-e.scene.env_origins
        error=(T[:,:3,3]-actual).norm(dim=-1).max().item();self.report['analytic_fk_max_position_error_m']=error
        numerical=UR5Kinematics().jacobian(e.robot.data.joint_pos.torch[0,e.arm_ids].cpu().numpy())
        jac_error=float(np.abs(J[0].cpu().numpy()-numerical).max());self.report['analytic_jacobian_max_error']=jac_error
        if error>.002 or jac_error>1e-4:raise RuntimeError('UR5e analytic FK/Jacobian check failed')
    def keypoints(self):
        poses=self.e.robot.data.body_link_pose_w.torch[:,self.bodyids].cpu().numpy();R=Rotation.from_quat(poses[:,:,3:].reshape(-1,4)).as_matrix().reshape(-1,16,3,3)
        return poses[:,:,:3]+np.einsum('nkij,kj->nki',R,self.offsets)
    def act(self,elapsed):
        e=self.e;n=e.num_envs;q=e.robot.data.joint_pos.torch[:,self.qids].cpu().numpy()
        wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id].cpu().numpy();Rw=Rotation.from_quat(wrist[:,3:]).as_matrix()
        obj=e.hammer.data.root_link_pose_w.torch.cpu().numpy();Ro=Rotation.from_quat(obj[:,3:]).as_matrix()
        wvel=e.robot.data.body_link_vel_w.torch[:,e.wrist_id].cpu().numpy();ovel=e.hammer.data.root_link_vel_w.torch.cpu().numpy()
        goal_R=Ro@self.initial_object_R.transpose(0,2,1)@self.initial_R
        relative_euler=Rotation.from_matrix(self.initial_R.transpose(0,2,1)@Rw).as_euler('XYZ');goal_euler=Rotation.from_matrix(self.initial_R.transpose(0,2,1)@goal_R).as_euler('XYZ')
        root_local=np.einsum('ni,nij->nj',wrist[:,:3]-self.initial_wrist[:,:3],self.initial_R);raw=np.c_[root_local,relative_euler,q]
        target_center=np.einsum('nij,j->ni',Ro,self.center)+obj[:,:3]
        center_error=np.einsum('ni,nij->nj',target_center-wrist[:,:3],Rw)-self.hand_center
        forces=[]
        for name in CONTACT_BODIES:
            v=e.contact_sensors[name].data.force_matrix_w.torch.reshape(n,-1,3).sum(1);forces.append(v.norm(dim=-1).cpu().numpy())
        forces=np.stack(forces,1);nodes=self.keypoints();cloud=np.einsum('pj,nij->npi',self.cloud,Ro)+obj[:,None,:3]
        distance=np.linalg.norm(nodes[:,:,None,:]-cloud[:,None,:,:],axis=-1);nearest=cloud[np.arange(n)[:,None],distance.argmin(-1)]
        displacement=np.einsum('nki,nij->nkj',nearest-nodes,Rw)
        local=lambda v:np.einsum('ni,nij->nj',v,Rw)
        obs=np.concatenate((center_error,relative_euler-goal_euler,q,self.last_target-raw,local(wvel[:,:3]),local(wvel[:,3:]),
                            (forces>1e-4).astype(float),forces/240,local(ovel[:,:3]-wvel[:,:3]),local(ovel[:,3:]-wvel[:,3:]),
                            np.zeros((n,22)),displacement.reshape(n,48),np.zeros((n,48))),1).astype(np.float32)
        if obs.shape!=(n,184) or not np.isfinite(obs).all():raise RuntimeError('Invalid native policy observation')
        with torch.inference_mode():action=self.actor(torch.tensor(obs,device=e.device),self.hand_type).cpu().numpy()
        if not np.isfinite(action).all():raise RuntimeError('Nonfinite actor action')
        desired_p=target_center-np.einsum('nij,nj->ni',Rw,self.hand_center)+np.einsum('nij,nj->ni',self.initial_R,.005*action[:,:3])
        if elapsed>=self.lift_after:
            if self.lift_target is None:self.lift_target=wrist[:,:3].copy()+[0,0,self.lift_height]
            desired_p=self.lift_target+np.einsum('nij,nj->ni',self.initial_R,.005*action[:,:3])
        desired_R=goal_R@Rotation.from_euler('XYZ',.005*action[:,3:6]).as_matrix()
        # Integrate resolved-rate corrections into the commanded arm pose.
        # Replacing that target with measured_q + a tiny step every frame loses
        # the actuator's gravity-compensating position offset and cannot lift.
        commanded_T,J=self.kin(e.target[:,e.arm_ids])
        commanded_p=commanded_T[:,:3,3].cpu().numpy()+e.scene.env_origins.cpu().numpy()
        commanded_R=commanded_T[:,:3,:3].cpu().numpy()
        error=np.c_[desired_p-commanded_p,Rotation.from_matrix(desired_R@commanded_R.transpose(0,2,1)).as_rotvec()]
        err=torch.tensor(error,device=e.device,dtype=torch.float32)
        delta=(J.transpose(1,2)@torch.linalg.solve(J@J.transpose(1,2)+.05**2*torch.eye(6,device=e.device),err[:,:,None])).squeeze(-1)
        delta*=torch.minimum(torch.ones(n,device=e.device),.0035/delta.abs().max(-1).values.clamp_min(1e-8))[:,None]
        desired=e.target.clone();desired[:,e.arm_ids]=e.target[:,e.arm_ids]+delta
        finger=q+.015*action[:,6:];motor=np.zeros((n,6));motor[:,4]=finger[:,1];motor[:,5]=finger[:,0]
        for i in range(4):motor[:,i]=(finger[:,2+i*2]+1.05851325*(finger[:,3+i*2]-.72349796))/(1+1.05851325**2)
        cols=[e.names.index(x) for x in ('index_mcp','middle_mcp','ring_mcp','pinky_mcp','thumb_mcp','thumb_cmc')]
        desired[:,cols]=torch.tensor(motor,device=e.device,dtype=torch.float32);desired.clamp_(e.lower+.001,e.upper-.001)
        # Rate limits precede collision checks; check exactly the command applied.
        proposed=e.target+(desired-e.target).clamp(-.8*e.dt,.8*e.dt);proposed[:,cols]=e.target[:,cols]+(desired[:,cols]-e.target[:,cols]).clamp(-1.5*e.dt,1.5*e.dt)
        cpu=proposed.cpu().numpy();old=e.target.cpu().numpy()
        for i in range(n):
            if not self.valid[i]:cpu[i]=old[i];continue
            arm=cpu[i,e.arm_ids].copy();grip=cpu[i,cols].copy()
            if self.checker.check(arm,grip):
                self.blocked[i]+=1
                if self.checker.check(arm,old[i,cols]):cpu[i,e.arm_ids]=old[i,e.arm_ids]
                for j in range(6):
                    candidate=old[i,cols].copy();candidate[j]=grip[j]
                    if not self.checker.check(cpu[i,e.arm_ids],candidate):old[i,cols[j]]=grip[j]
                cpu[i,cols]=old[i,cols]
                if self.checker.check(cpu[i,e.arm_ids],cpu[i,cols]):cpu[i]=e.target[i].cpu().numpy()
        e.target[:]=torch.tensor(cpu,device=e.device);e.coupling()
        target_T,_=self.kin(e.target[:,e.arm_ids]);target_R=target_T[:,:3,:3].cpu().numpy()
        target_p=target_T[:,:3,3].cpu().numpy()+e.scene.env_origins.cpu().numpy()
        self.last_target=np.c_[np.einsum('ni,nij->nj',target_p-self.initial_wrist[:,:3],self.initial_R),
                               Rotation.from_matrix(self.initial_R.transpose(0,2,1)@target_R).as_euler('XYZ'),e.target[:,self.qids].cpu().numpy()]
        return obs,action
