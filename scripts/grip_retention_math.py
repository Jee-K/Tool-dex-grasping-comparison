"""Small upright rotations about the measured grasp, without a position jump."""
import torch
from pose_reaching_math import qmul,qrot,rotvec_quaternion

def upright_rotation_vector(tool_quaternion):
    x=torch.zeros((len(tool_quaternion),3),device=tool_quaternion.device,dtype=tool_quaternion.dtype);x[:,0]=1
    y=torch.zeros_like(x);y[:,1]=1
    head=qrot(tool_quaternion,x);up=torch.zeros_like(head);up[:,2]=1
    cross=torch.linalg.cross(head,up);length=cross.norm(dim=-1,keepdim=True)
    axis=torch.where(length>1e-6,cross/length.clamp_min(1e-8),qrot(tool_quaternion,y))
    angle=torch.atan2(length,(head*up).sum(-1,keepdim=True))
    return axis*angle

def rotation_goal(wrist_position,tool_in_wrist,tool_to_wrist,initial_tool_quaternion,rotvec):
    tool_q=qmul(rotvec_quaternion(rotvec),initial_tool_quaternion)
    wrist_q=qmul(tool_q,tool_to_wrist)
    return wrist_position+qrot(wrist_q,tool_in_wrist),tool_q
