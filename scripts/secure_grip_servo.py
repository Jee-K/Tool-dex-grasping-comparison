"""Explicit contact reflex around neural regrasp commands; not a learned policy.

Freeze a newly acquired wrap, keep its pose, and gently close unloaded fingers.
Release the latch when support is lost. Object state is never overwritten.
"""
import torch
from cartesian_tabletop_task import qmul,qconj,qrot
from secure_grasp_metrics import grasp_quality

class SecureGripServo:
    def __init__(self,e):
        self.env=e
        self.latched=torch.zeros(e.num_envs,device=e.device,dtype=torch.bool)
        self.lost=torch.zeros(e.num_envs,device=e.device,dtype=torch.long)
        self.hand=e.target[:,e.motor_ids[6:]].clone()
        self.orientation=e.robot.data.body_link_pose_w.torch[:,e.wrist_id,3:].clone()

    def reset(self,ids):
        self.latched[ids]=False;self.lost[ids]=0

    def __call__(self,command):
        e=self.env;q=grasp_quality(e)
        acquire=q['wrap']&q['lifted']&~self.latched
        wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id]
        self.hand[acquire]=e.target[acquire][:,e.motor_ids[6:]]
        self.orientation[acquire]=wrist[acquire,3:]
        self.latched|=acquire
        supported=q['lifted']&(q['forces'][:,0]>.15)&(q['finger_count']>=2)
        self.lost=torch.where(supported,0,self.lost+1)
        self.latched&=self.lost<6
        missing=q['forces'][:,1:5]<.5
        self.hand[:,:4]+=.0007*missing.float()*self.latched[:,None]
        ids=e.motor_ids[6:]
        self.hand.clamp_(min=e.lower[ids],max=e.upper[ids])
        correction=(e.goal-e.hammer.data.root_link_pose_w.torch[:,:3]).clamp(-.02,.02)
        desired=e.to_frame(wrist[:,:3]+correction)
        quat=qmul(qconj(e.Hq),qmul(qconj(e.frame_q),self.orientation))
        hand=2*(self.hand-e.lower[ids])/(e.upper[ids]-e.lower[ids])-1
        held=e.encode_pose(desired,quat,hand)
        return torch.where(self.latched[:,None],held,command)
