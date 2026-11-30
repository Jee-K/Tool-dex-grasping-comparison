"""Control-step relative-pose speeds, avoiding end-substep contact velocity spikes."""
from collections import deque
import torch
from pose_reaching_math import rotation_error
class RelativePoseSpeed:
    def __init__(self,dt,window_seconds=.1):
        self.steps=max(1,round(window_seconds/dt));self.duration=self.steps*dt
        self.history=deque(maxlen=self.steps+1)
    def update(self,position,quaternion):
        self.history.append((position.detach().clone(),quaternion.detach().clone()))
        if len(self.history)<=self.steps:
            empty=torch.full(position.shape[:-1],torch.inf,device=position.device,dtype=position.dtype)
            return empty,empty.clone()
        p,q=self.history[0]
        return (position-p).norm(dim=-1)/self.duration,rotation_error(q,quaternion).norm(dim=-1)/self.duration
STABILITY_ESTIMATOR='100ms finite difference of wrist-relative tool pose; raw end-substep velocities are diagnostic only'
CRITERION_VERSION='contact90-pose-window100ms-v3'
