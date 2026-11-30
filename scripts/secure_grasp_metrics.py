"""Measured hand/tool contacts and stability, independent of policy rewards."""
import torch

FINGERS=('index','middle','ring','pinky')
CONTACT_NAMES=('thumb','index','middle','ring','pinky','palm')

def contact_forces(env):
    """Per-digit and palm resultant norms, filtered to the hammer only, in N."""
    def force(name):
        v=env.contact_sensors[name].data.force_matrix_w.torch
        return v.reshape(env.num_envs,-1,3).norm(dim=-1).sum(-1)
    fingers=[force(f+'_prox')+force(f+'_int_dist') for f in FINGERS]
    return torch.stack((force('thumb_mcp'),*fingers,force('ability_hand')),-1)

def grasp_quality(env):
    forces=contact_forces(env)
    pose,wrist,thumb,fingers,height,stable=env.measurements()
    digits=forces[:,1:5]>.15
    # Palm plus thumb and >=3 fingers is the minimum wrap criterion. All four
    # fingers is reported separately; a pinch cannot pass either definition.
    wrap=(forces[:,0]>.15)&(digits.sum(-1)>=3)&(forces[:,5]>.10)
    four=wrap&digits.all(-1)
    return dict(forces=forces,finger_count=digits.sum(-1),wrap=wrap,
                all_four_fingers=four,secure=wrap&stable,all_four_secure=four&stable,
                lifted=height>=.08,goal_error=(pose[:,:3]-env.goal).norm(dim=-1))
