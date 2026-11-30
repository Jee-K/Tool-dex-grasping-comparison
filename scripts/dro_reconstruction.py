"""Coupled Ability reconstruction with independently testable oracle inputs."""
import numpy as np,torch
from scipy.spatial.transform import Rotation

def to_pose(parameters):
    device=parameters.device;v=parameters[:,3:6];angle=v.norm(dim=-1,keepdim=True);axis=v/angle.clamp_min(1e-8)
    x,y,z=axis.unbind(-1);zero=torch.zeros_like(x)
    K=torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),-1).reshape(-1,3,3)
    R=torch.eye(3,device=device)+torch.sin(angle)[:,:,None]*K+(1-torch.cos(angle))[:,:,None]*(K@K)
    return torch.cat((parameters[:,:3],R[:,:,0],R[:,:,1],parameters[:,6:]),-1)

@torch.no_grad()
def reconstruct(hand,initial,rigid,root_transform=None,iterations=64):
    device=initial.device;n=len(initial);parameters=torch.zeros((n,12),device=device)
    if root_transform is None:
        hand.cloud(initial);rotation=hand.global_rotation
    else:
        rotation=root_transform[:,:3,:3];parameters[:,:3]=root_transform[:,:3,3]
    parameters[:,3:6]=torch.tensor(Rotation.from_matrix(rotation.cpu().numpy()).as_rotvec(),device=device,dtype=torch.float32)
    parameters[:,6:]=initial[:,9:];best=parameters.clone();best_energy=torch.full((n,),torch.inf,device=device);trace=[]
    for iteration in range(iterations):
        pred=hand.cloud(to_pose(parameters));residual=(pred-rigid).reshape(n,-1);energy=residual.square().mean(-1)
        improved=energy<best_energy;best_energy[improved]=energy[improved];best[improved]=parameters[improved]
        columns=[]
        for j in range(12):
            shifted=parameters.clone();epsilon=torch.full((n,),1e-4 if j>=3 else 1e-5,device=device)
            if j>=6:epsilon=torch.where(parameters[:,j]+epsilon>hand.joints_upper[j-6],-epsilon,epsilon)
            shifted[:,j]+=epsilon
            columns.append(((hand.cloud(to_pose(shifted))-pred)/epsilon[:,None,None]).reshape(n,-1))
        J=torch.stack(columns,-1);JT=J.transpose(1,2)
        delta=torch.linalg.solve(JT@J+torch.eye(12,device=device)[None]*1e-4,-JT@residual[:,:,None]).squeeze(-1)
        bounds=torch.tensor([.02]*3+[.15]*3+[.1]*6,device=device)
        parameters+=delta.clamp(-bounds,bounds);parameters[:,6:].clamp_(hand.joints_lower,hand.joints_upper)
        if iteration%16==0:trace.append(dict(iteration=iteration+1,median_rmse=float(energy.sqrt().median())))
    final=(hand.cloud(to_pose(parameters))-rigid).square().mean((1,2));improved=final<best_energy
    best[improved]=parameters[improved];best_energy[improved]=final[improved]
    return to_pose(best),best_energy,trace
