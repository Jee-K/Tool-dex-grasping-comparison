"""Object-frame learned wrist poses + six hand motors, with feedback IK only.

Expert motion phases live in a separate data-collection script. Policy playback
uses only neural actions and this generic rate-limited Cartesian servo.
"""
import torch
from tensordict import TensorDict
from native_grasp_task import NativeGraspEnv,TABLE_TOP

def qmul(a,b):
    av,aw=a[...,:3],a[...,3:];bv,bw=b[...,:3],b[...,3:]
    return torch.cat((aw*bv+bw*av+torch.linalg.cross(av,bv),aw*bw-(av*bv).sum(-1,keepdim=True)),-1)
def qconj(q):return torch.cat((-q[...,:3],q[...,3:]),-1)
def qrot(q,v):
    t=2*torch.linalg.cross(q[...,:3],v);return v+q[...,3:]*t+torch.linalg.cross(q[...,:3],t)
def qeuler(e):
    s=torch.sin(e/2);c=torch.cos(e/2);sx,sy,sz=s.unbind(-1);cx,cy,cz=c.unbind(-1)
    return torch.stack((sx*cy*cz-cx*sy*sz,cx*sy*cz+sx*cy*sz,cx*cy*sz-sx*sy*cz,cx*cy*cz+sx*sy*sz),-1)
def eulerq(q):
    x,y,z,w=q.unbind(-1)
    return torch.stack((torch.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),torch.asin((2*(w*y-z*x)).clamp(-1,1)),torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))),-1)
def rot6(q):
    x=torch.zeros((*q.shape[:-1],3),device=q.device);x[...,0]=1
    y=torch.zeros_like(x);y[...,1]=1
    return torch.cat((qrot(q,x),qrot(q,y)),-1)
def reference_observation(obs):
    """Reset/goal/clock context for the learned reference-motion prior."""
    out=torch.zeros_like(obs);out[:,6:15]=obs[:,6:15]
    out[:,42:45]=obs[:,42:45]+obs[:,57:60];out[:,-1]=obs[:,-1]
    return out

class CartesianTabletopEnv(NativeGraspEnv):
    def __init__(self,*args,**kwargs):
        self.reference_policy=kwargs.pop('reference_policy',False)
        kwargs.update(scene='tabletop',improved=True,arm_control='increment')
        super().__init__(*args,**kwargs)
        self.arm_velocity_limit=.8
        self.arm_control='cartesian'
        self.frame_origin=torch.zeros((self.num_envs,3),device=self.device)
        self.frame_q=torch.zeros((self.num_envs,4),device=self.device)
        self.cart_last=torch.zeros((self.num_envs,12),device=self.device)
        self.Hq=torch.tensor([-.7071067812,-.7071067812,0.,0.],device=self.device).expand(self.num_envs,-1)
        self.angle_scale=torch.tensor([torch.pi,torch.pi/2,torch.pi],device=self.device)
        self.pos_scale=torch.tensor([.22,.22,.16],device=self.device)
        self.pos_center=torch.tensor([0.,0.,.22],device=self.device)
        self.home_pose_context=torch.zeros((self.num_envs,9),device=self.device)
        self.grasp_offset=torch.tensor([-.03630997099,.05286903322,.11180284172],device=self.device)
        self._set_frames(torch.arange(self.num_envs,device=self.device))
        self.cfg.update(task='UR5eAbilityTabletopCartesian-v4',arm_control='cartesian',actions='6 object-frame wrist pose commands + 6 independent hand targets',
            cartesian_feedback_ik=True,arm_target_speed_rad_s=.8,observation_dim=76,episode_length_s=15.)
        self.cfg['reference_policy']=self.reference_policy

    def _set_frames(self,ids):
        p=self.hammer.data.root_link_pose_w.torch[ids]
        self.frame_origin[ids]=p[:,:3];self.frame_origin[ids,2]=self.scene.env_origins[ids,2]+TABLE_TOP
        x,y,z,w=p[:,3:].unbind(-1);yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))-torch.pi/2
        self.frame_q[ids]=0;self.frame_q[ids,2]=torch.sin(yaw/2);self.frame_q[ids,3]=torch.cos(yaw/2)
        hp=torch.tensor(self.spec['wrist_start_m'],device=self.device)+self.scene.env_origins[ids]
        hq=qmul(qconj(self.Hq[ids]),qmul(qconj(self.frame_q[ids]),self.Hq[ids]))
        self.home_pose_context[ids]=torch.cat((qrot(qconj(self.frame_q[ids]),hp-self.frame_origin[ids]),rot6(hq)),-1)

    @torch.inference_mode()
    def reset(self,ids,randomize=True):
        super().reset(ids,randomize)
        if hasattr(self,'frame_origin'):
            self._set_frames(ids);self.cart_last[ids]=0

    def to_frame(self,positions):return qrot(qconj(self.frame_q),positions-self.frame_origin)
    def wrist_local(self):
        w=self.robot.data.body_link_pose_w.torch[:,self.wrist_id]
        return self.to_frame(w[:,:3]),qmul(qconj(self.Hq),qmul(qconj(self.frame_q),w[:,3:]))

    def encode_pose(self,pos,quaternion,hand):
        return torch.cat(((pos-self.pos_center)/self.pos_scale,eulerq(quaternion)/self.angle_scale,hand),-1).clamp(-1,1)

    def step(self,actions):
        actions=actions.clamp(-1,1)
        if not torch.isfinite(actions).all():raise RuntimeError('Non-finite Cartesian policy action')
        self.cart_last[:]=actions
        desired_local=self.pos_center+actions[:,:3]*self.pos_scale
        desired_pos=self.frame_origin+qrot(self.frame_q,desired_local)
        desired_q=qmul(qmul(self.frame_q,self.Hq),qeuler(actions[:,3:6]*self.angle_scale))
        wrist=self.robot.data.body_link_pose_w.torch[:,self.wrist_id]
        error_q=qmul(desired_q,qconj(wrist[:,3:]));error_q=torch.where(error_q[:,3:]<0,-error_q,error_q)
        length=error_q[:,:3].norm(dim=-1,keepdim=True)
        angular_error=error_q[:,:3]*(2*torch.atan2(length,error_q[:,3:].clamp_min(1e-8))/length.clamp_min(1e-8))
        linear=(4*(desired_pos-wrist[:,:3])).clamp(-.16,.16)
        angular=(3*angular_error).clamp(-1.2,1.2)
        base_dofs=self.robot.num_base_dofs;row=self.wrist_id-(0 if base_dofs else 1)
        J=self.robot.data.body_link_jacobian_w.torch[:,row,:,:][:,:,[base_dofs+i for i in self.arm_ids]]
        eye=torch.eye(6,device=self.device).expand(self.num_envs,-1,-1)
        twist=torch.cat((linear,angular),-1)
        dq=(J.transpose(1,2)@torch.linalg.solve(J@J.transpose(1,2)+.0004*eye,twist[:,:,None])).squeeze(-1)
        native=torch.cat(((dq/self.arm_velocity_limit).clamp(-1,1),actions[:,6:]),-1)
        return super().step(native)

    def get_observations(self):
        wpos,wq=self.wrist_local();p=self.hammer.data.root_link_pose_w.torch
        hand_ids=self.motor_ids[6:];q=self.robot.data.joint_pos.torch[:,hand_ids];qd=self.robot.data.joint_vel.torch[:,hand_ids]
        tv=self.contact_sensors['thumb_mcp'].data.force_matrix_w.torch.reshape(self.num_envs,-1,3).sum(1)
        fv=sum(self.contact_sensors[f+'_int_dist'].data.force_matrix_w.torch.reshape(self.num_envs,-1,3).sum(1) for f in ('index','middle','ring','pinky'))
        opposition=-(tv*fv).sum(-1)/(tv.norm(dim=-1)*fv.norm(dim=-1)+1e-6)
        velocity=self.hammer.data.root_vel_w.torch
        history=self.cart_last.clone();history[:,:6]=0
        obs=torch.cat((self.robot.data.joint_pos.torch[:,self.arm_ids]-self.home[:,self.arm_ids],self.home_pose_context,
            wpos,rot6(wq),q,qd*.1,self.target[:,hand_ids]-q,self.to_frame(p[:,:3]),
            qrot(qconj(self.frame_q),velocity[:,:3])*.1,qrot(qconj(self.frame_q),velocity[:,3:])*.1,
            rot6(qmul(qconj(self.frame_q),p[:,3:])),qrot(qconj(self.frame_q),self.goal-p[:,:3]),
            tv.norm(dim=-1,keepdim=True).clamp(0,100)*.1,fv.norm(dim=-1,keepdim=True).clamp(0,100)*.1,
            opposition[:,None],history,self.episode_length_buf[:,None]/self.max_episode_length),-1)
        if not torch.isfinite(obs).all():raise RuntimeError('Non-finite Cartesian observation')
        if self.reference_policy:obs=reference_observation(obs)
        return TensorDict({'policy':obs.clamp(-10,10)},batch_size=[self.num_envs])
