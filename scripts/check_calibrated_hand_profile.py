"""Readback check: GRASP_CONTROL_PROFILE=calibrated reaches PhysX with the calibrated per-joint caps.

Expected (artifacts/hand-strength-calibration-v1): fingers .75 Nm, thumb_mcp/thumb_cmc .70 Nm,
Kp 20, Kd .2, velocity 6.545 rad/s (flexion) and 9.599 rad/s (thumb rotator).
"""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser(); p.add_argument('--profile', default='calibrated'); p.add_argument('--output', type=Path, required=True)
add_launcher_args(p); a = p.parse_args(); os.environ['GRASP_CONTROL_PROFILE'] = a.profile


def run(sim):
    import numpy as np
    import native_grasp_task as ng
    e = ng.NativeGraspEnv(sim, 2, 0, scene='tabletop', full_hand_contacts=True)
    names = e.names
    hand = [n for n in names if n.endswith(('_mcp', '_pip')) or n == 'thumb_cmc']
    ids = [names.index(n) for n in hand]
    d = e.robot.data
    out = {}
    for attr in ('joint_stiffness', 'joint_damping', 'joint_effort_limits', 'joint_vel_limits'):
        v = getattr(d, attr); v = v.torch if hasattr(v, 'torch') else v
        out[attr] = dict(zip(hand, np.asarray(v[0, ids].cpu()).round(5).tolist()))
    try:
        view = e.robot.root_physx_view
        out['physx_max_forces'] = dict(zip(hand, np.asarray(view.get_dof_max_forces()[0, ids]).round(5).tolist()))
        out['physx_max_velocities'] = dict(zip(hand, np.asarray(view.get_dof_max_velocities()[0, ids]).round(5).tolist()))
    except Exception as ex:
        out['physx_readback_error'] = repr(ex)
    exp_e = {n: (.70 if n.startswith('thumb') else .75) for n in hand}
    exp_v = {n: (9.599310885968812 if n == 'thumb_cmc' else 6.544984694978735) for n in hand}
    src = out.get('physx_max_forces', out['joint_effort_limits'])
    srcv = out.get('physx_max_velocities', out['joint_vel_limits'])
    ok = all(abs(src[n] - exp_e[n]) < 1e-4 for n in hand) and all(abs(srcv[n] - exp_v[n]) < 1e-3 for n in hand) \
        and all(abs(out['joint_stiffness'][n] - 20) < 1e-4 and abs(out['joint_damping'][n] - .2) < 1e-4 for n in hand)
    out.update(profile=a.profile, spec={k: v for k, v in e.spec.items() if 'hand' in k or 'profile' in k or 'calibration' in k}, passed=bool(ok))
    a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1)); print('PASSED' if ok else 'FAILED')


import isaaclab.sim as su
cfg = su.SimulationCfg(device=a.device, dt=1 / 240, render_interval=4)
with launch_simulation(cfg, a):
    run(su.SimulationContext(cfg)); sys.stdout.flush(); os._exit(0)
