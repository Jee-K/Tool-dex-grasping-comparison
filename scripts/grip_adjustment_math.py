"""Continuous, ramped test loads. Forces never support the tool against gravity."""
import math
import torch

def test_load_wrench(elapsed,force_n,torque_nm,ramp_seconds=2.):
    ramp=(elapsed/ramp_seconds).clamp(0,1)
    ramp=ramp*ramp*(3-2*ramp)
    phase=elapsed*(2*math.pi/4.)
    force=torch.stack((torch.cos(phase),torch.sin(phase),torch.full_like(phase,-.5)),-1)
    torque=torch.stack((torch.sin(phase),torch.cos(phase),torch.sin(.5*phase)),-1)
    return force*(force_n*ramp[:,None]),torque*(torque_nm*ramp[:,None])
