"""Tool-pose goals, shortest-path orientation errors and grasp-aware IK targets."""
import torch

def qmul(a,b):
    av,aw=a[...,:3],a[...,3:];bv,bw=b[...,:3],b[...,3:]
    return torch.cat((aw*bv+bw*av+torch.linalg.cross(av,bv),aw*bw-(av*bv).sum(-1,keepdim=True)),-1)

def qconj(q):return torch.cat((-q[...,:3],q[...,3:]),-1)

def qrot(q,v):
    t=2*torch.linalg.cross(q[...,:3],v);return v+q[...,3:]*t+torch.linalg.cross(q[...,:3],t)

def qeuler(e):
    s=torch.sin(e/2);c=torch.cos(e/2);sx,sy,sz=s.unbind(-1);cx,cy,cz=c.unbind(-1)
    return torch.stack((sx*cy*cz-cx*sy*sz,cx*sy*cz+sx*cy*sz,cx*cy*sz-sx*sy*cz,cx*cy*cz+sx*sy*sz),-1)

def rotation_error(current,target):
    q=qmul(target,qconj(current));q=torch.where(q[...,3:]<0,-q,q)
    length=q[...,:3].norm(dim=-1,keepdim=True)
    return q[...,:3]*(2*torch.atan2(length,q[...,3:].clamp_min(1e-8))/length.clamp_min(1e-8))

def rotvec_quaternion(v):
    angle=v.norm(dim=-1,keepdim=True)
    return torch.cat((v*(torch.sin(angle/2)/angle.clamp_min(1e-8)),torch.cos(angle/2)),-1)

def swing_pose(center,upright,angle):
    """Air swing about a virtual grip point 4cm below the tool origin.

    Local +X points toward the hammer head; local Z is the swing rotation axis.
    The handle pivot remains fixed while head and striking face describe an arc.
    """
    v=torch.zeros_like(center);v[:,2]=angle
    quat=qmul(upright,qeuler(v))
    offset=torch.zeros_like(center);offset[:,0]=-.04
    pivot=center+qrot(upright,offset)
    return pivot-qrot(quat,offset),quat

def feedback_wrist_pose(wrist,tool,goal_pos,goal_quat,actions):
    """A generic 6D object-pose servo; applies commands only to robot joints."""
    error=rotation_error(tool[:,3:],goal_quat)
    length=error.norm(dim=-1,keepdim=True)
    error=error*(.14/length.clamp_min(.14))
    delta=rotvec_quaternion(error)
    desired_q=qmul(delta,wrist[:,3:])
    object_in_hand=qrot(qconj(wrist[:,3:]),tool[:,:3]-wrist[:,:3])
    target_tool=tool[:,:3]+(goal_pos-tool[:,:3]).clamp(-.035,.035)
    desired_pos=target_tool-qrot(desired_q,object_in_hand)
    desired_pos+=qrot(wrist[:,3:],actions[:,:3]*.02)
    desired_q=qmul(desired_q,qeuler(actions[:,3:6]*.12))
    return desired_pos,desired_q

def relative_grasp_velocity(wrist,wrist_velocity,tool,tool_velocity):
    """Rigidly co-moving hand/tool must report zero slip, including rotation."""
    offset=tool[:,:3]-wrist[:,:3]
    linear=tool_velocity[:,:3]-wrist_velocity[:,:3]-torch.linalg.cross(wrist_velocity[:,3:],offset)
    angular=tool_velocity[:,3:]-wrist_velocity[:,3:]
    return qrot(qconj(wrist[:,3:]),linear),qrot(qconj(wrist[:,3:]),angular)
