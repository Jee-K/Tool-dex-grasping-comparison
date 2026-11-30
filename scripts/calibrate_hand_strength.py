"""Calibrate simulated PSYONIC Ability hand grip strength against manufacturer specs.

Manufacturer (PSYONIC Ability Hand User Manual v2.1, 2022, p.4): max grip force
power 66 N, pinch 9.3 N, key 14 N; finger/thumb flexion 375 deg/s, rotator 550 deg/s.

The robot, actuators, PIP coupling, contact material (friction .8), fixed-base fix,
substepping and contact sensors are the evaluation code path itself:
native_grasp_task.NativeGraspEnv(scene='tabletop', full_hand_contacts=True) under
GRASP_CONTROL_PROFILE (default firm), exactly as evaluate_dexgraspnet_isaac.py and
evaluate_grasp_control_ablation.py build it. Only the "hammer" object is replaced by
a KINEMATIC (immovable) force-sensing shape. Per-env hand gains/limits are written
at runtime (write_joint_*_to_sim_index), so each env is one parameter condition.

Object placement is solved offline with MuJoCo on the same MJCF (collision hulls,
mj_geomDistance) in the ability_hand frame and mapped with the Isaac hand pose
(imported FK is checked against MuJoCo, <5 mm).

Modes (one Isaac process each):
  pinch  thumb tip vs index tip on a 10 mm block
  key    thumb pad pressing a 4 mm plate against the radial side of the curled index
  power  fingers + thumb around a fixed 38 mm cylinder against the palm
  speed  free closing speed (no object contact)
  summarize  (no Isaac) combine run JSONs, plot, recommend
Nothing here changes existing scripts' behaviour.
"""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--mode', choices=['pinch', 'key', 'power', 'speed', 'summarize', 'geometry'], required=True)
p.add_argument('--output', type=Path, default=ROOT / 'artifacts/hand-strength-calibration-v1')
p.add_argument('--run', default='run1', help='run label (subfolder)')
p.add_argument('--profile', choices=['legacy', 'firm', 'firm-full'], default='firm')
p.add_argument('--limits', default='0.25,0.5,0.6,0.7,0.75,0.8,1.0,1.5,2.0,3.0')
p.add_argument('--stiffnesses', default='20,100')
p.add_argument('--preload', type=float, default=.12)
p.add_argument('--duration', type=float, default=3.0)
p.add_argument('--window', type=float, default=0.5)
p.add_argument('--extra-configs', type=Path, help='JSON list of extra force conditions (per-group limits)')
p.add_argument('--runs', default='run1,run2', help='summarize: runs to combine')
if __name__ == '__main__' and '--mode' in sys.argv and sys.argv[sys.argv.index('--mode') + 1] in ('summarize', 'geometry'):
    a = p.parse_args()
else:
    from isaaclab.app import add_launcher_args, launch_simulation
    add_launcher_args(p); a = p.parse_args()
    os.environ['GRASP_CONTROL_PROFILE'] = a.profile
    os.environ['GRASP_LEGACY_MATERIAL_BINDING'] = '0'

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

SPEC = dict(power_n=66.0, pinch_n=9.3, key_n=14.0, finger_speed_deg_s=375.0, rotator_speed_deg_s=550.0,
            source='PSYONIC Ability Hand User Manual v2.1 (2022), p.4')
FINGERS = ('index', 'middle', 'ring', 'pinky')
HAND_JOINTS = tuple(f + s for f in FINGERS for s in ('_mcp', '_pip')) + ('thumb_mcp', 'thumb_cmc')
GROUP_OF = {j: ('fingers' if j.split('_')[0] in FINGERS else j) for j in HAND_JOINTS}
LINKS = ('thumb_mcp', 'thumb_metacarp') + tuple(f + s for f in FINGERS for s in ('_prox', '_int_dist')) + ('ability_hand',)
FULL = 1.399  # firm profile caps finger/thumb flexion targets at 1.40 - .001 (native_grasp_task)
CMC_LOWER = -2.089


def pip_of(mcp):
    return float(np.clip(.72349796 + 1.05851325 * mcp, .767, 2.609))


# --------------------------------------------------------------------------- MuJoCo geometry
class HandGeometry:
    """Collision-hull geometry of the same MJCF; all coordinates in the ability_hand frame."""

    def __init__(self):
        spec = mujoco.MjSpec.from_file(str(ROOT / 'artifacts/tabletop-grasp/ur5e_ability.xml'))
        hb = spec.body('ability_hand')
        hb.add_geom(name='calib_box', type=mujoco.mjtGeom.mjGEOM_BOX, size=[.005, .008, .008], contype=0, conaffinity=0, group=4)
        hb.add_geom(name='calib_cyl', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[.019, .045], contype=0, conaffinity=0, group=4)
        self.m = m = spec.compile(); self.d = mujoco.MjData(m)
        self.box = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'calib_box')
        self.cyl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'calib_cyl')
        for g in (self.box, self.cyl): m.geom_sameframe[g] = 0  # pose is edited at runtime
        self.H = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'ability_hand')
        self.geom = {}
        for g in range(m.ngeom):
            if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_bodyid[g] >= self.H:
                name = m.body(m.geom_bodyid[g]).name
                if name == 'ability_hand' and m.geom(g).name != 'palm_coll': continue
                self.geom[name] = g
        assert set(self.geom) == set(LINKS), self.geom

    def jadr(self, n):
        return self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]

    def set(self, q):
        """q: dict of motor values (index_mcp..., thumb_mcp, thumb_cmc); PIP from coupling."""
        self.d.qpos[:] = 0
        for f in FINGERS:
            v = q.get(f + '_mcp', 0.); self.d.qpos[self.jadr(f + '_mcp')] = v
            self.d.qpos[self.jadr(f + '_pip')] = q.get(f + '_pip', pip_of(v))
        self.d.qpos[self.jadr('thumb_mcp')] = q.get('thumb_mcp', 0.)
        self.d.qpos[self.jadr('thumb_cmc')] = q.get('thumb_cmc', -1.5)
        mujoco.mj_forward(self.m, self.d)

    def R(self): return self.d.xmat[self.H].reshape(3, 3)
    def loc(self, pw): return self.R().T @ (pw - self.d.xpos[self.H])

    def place(self, g, pos, R_local):
        q = Rotation.from_matrix(R_local).as_quat()
        self.m.geom_pos[g] = pos; self.m.geom_quat[g] = [q[3], q[0], q[1], q[2]]
        mujoco.mj_forward(self.m, self.d)

    def dist(self, g1, g2):
        ft = np.zeros(6); r = mujoco.mj_geomDistance(self.m, self.d, g1, g2, .1, ft)
        return r, self.loc(ft[:3]), self.loc(ft[3:])

    def body_point_motion(self, body, pt, q, joints, eps=1e-3):
        """Hand-frame velocity of the material point pt of body for unit-rate motion of joints."""
        bi = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, body)
        self.set(q)
        Rb = self.R().T @ self.d.xmat[bi].reshape(3, 3); pb = self.loc(self.d.xpos[bi]); mat = Rb.T @ (pt - pb)
        q2 = dict(q)
        for j in joints:
            dflt = pip_of(q.get(j.replace('_pip', '_mcp'), 0.)) if j.endswith('_pip') else 0.
            q2[j] = q2.get(j, dflt) + eps
        self.set(q2)
        Rb2 = self.R().T @ self.d.xmat[bi].reshape(3, 3); pb2 = self.loc(self.d.xpos[bi])
        self.set(q)
        return (pb2 + Rb2 @ mat - pt) / eps

    def clearances(self, g):
        return {name: float(self.dist(g, gg)[0]) for name, gg in self.geom.items()}


def frame_from_normal(n, hint=np.array([0., 0., 1.])):
    x = n / np.linalg.norm(n); y = hint - x * (hint @ x)
    if np.linalg.norm(y) < 1e-6: y = np.cross(x, [1., 0., 0.])
    y /= np.linalg.norm(y); return np.stack([x, y, np.cross(x, y)], 1)


def solve_pinch(G, thickness=.010, half=.008):
    """Thumb tip vs index tip, 10 mm block between pads, normal along their line."""
    G.m.geom_size[G.box] = [thickness / 2, half, half]
    best = None
    for cmc in np.linspace(-2.0, -0.8, 13):
        for im in np.linspace(.4, 1.2, 33):
            for tm in np.linspace(.2, 1.2, 41):
                q = dict(index_mcp=im, middle_mcp=.04, ring_mcp=.04, pinky_mcp=.04, thumb_mcp=tm, thumb_cmc=cmc)
                G.set(q)
                r, pi, pt = G.dist(G.geom['index_int_dist'], G.geom['thumb_mcp'])
                if abs(r - thickness) > .0008: continue
                n = (pt - pi) / np.linalg.norm(pt - pi)  # index -> thumb
                di = np.linalg.norm(pi - G.loc(G.d.xpos[mujoco.mj_name2id(G.m, mujoco.mjtObj.mjOBJ_BODY, 'index_int_dist')]))
                dt = np.linalg.norm(pt - G.loc(G.d.xpos[mujoco.mj_name2id(G.m, mujoco.mjtObj.mjOBJ_BODY, 'thumb_mcp')]))
                if di < .035 or dt < .05: continue
                vi = G.body_point_motion('index_int_dist', pi, q, ['index_mcp']); vi_pip = G.body_point_motion('index_int_dist', pi, q, ['index_pip'])
                vt = G.body_point_motion('thumb_mcp', pt, q, ['thumb_mcp'])
                ai = (vi @ n) / np.linalg.norm(vi); at = -(vt @ n) / np.linalg.norm(vt)
                score = min(ai, at)
                if best is not None and score <= best['score']: continue
                G.place(G.box, (pi + pt) / 2, frame_from_normal(n))
                cl = G.clearances(G.box)
                if not (-.0004 <= cl['index_int_dist'] <= .0006 and -.0004 <= cl['thumb_mcp'] <= .0006): continue
                if min(v for k, v in cl.items() if k not in ('index_int_dist', 'thumb_mcp')) < .001: continue
                best = dict(score=float(score), q_contact=q, center=((pi + pt) / 2).tolist(), normal=n.tolist(),
                            R=frame_from_normal(n).tolist(), clearances=cl, index_distal_m=float(di), thumb_distal_m=float(dt),
                            alignment_index=float(ai), alignment_thumb=float(at),
                            moment_arm_thumb_mcp_m=float(-(vt @ n)), moment_arm_index_mcp_m=float(vi @ n), moment_arm_index_pip_m=float(vi_pip @ n))
    assert best, 'no pinch geometry'
    return dict(grasp='pinch', shape='box', size=[thickness, 2 * half, 2 * half], center=best['center'], R=best['R'],
                normal_toward_thumb=best['normal'], q_contact=best['q_contact'], closing=['index_mcp', 'thumb_mcp'],
                intended=['thumb_mcp', 'index_int_dist'], diagnostics={k: v for k, v in best.items() if k not in ('q_contact', 'center', 'R', 'normal')})


def solve_key(G, thickness=.004, half=.007):
    """Fingers fully curled (anvil); thumb pad presses a 4 mm plate onto the radial side of the index."""
    G.m.geom_size[G.box] = [thickness / 2, half, half]
    best = None
    fq = {f + '_mcp': FULL for f in FINGERS}
    for cmc in np.linspace(-1.0, -0.1, 19):
        for tm in np.linspace(.6, 1.35, 76):
            q = dict(fq, thumb_mcp=tm, thumb_cmc=cmc); G.set(q)
            r, pt, pi = G.dist(G.geom['thumb_mcp'], G.geom['index_int_dist'])
            if abs(r - thickness) > .0005: continue
            n = (pi - pt) / np.linalg.norm(pi - pt)  # thumb -> index
            if n[0] < .9: continue  # radial (-x) side of index faces the thumb along +x
            vt = G.body_point_motion('thumb_mcp', pt, q, ['thumb_mcp']); at = (vt @ n) / np.linalg.norm(vt)
            if best is not None and at <= best['score']: continue
            G.place(G.box, (pi + pt) / 2, frame_from_normal(n))
            cl = G.clearances(G.box)
            if not (-.0004 <= cl['index_int_dist'] <= .0006 and -.0004 <= cl['thumb_mcp'] <= .0006): continue
            if min(v for k, v in cl.items() if k not in ('index_int_dist', 'thumb_mcp', 'index_prox')) < .001: continue
            best = dict(score=float(at), q_contact=q, center=((pi + pt) / 2).tolist(), normal=n.tolist(), R=frame_from_normal(n).tolist(),
                        clearances=cl, moment_arm_thumb_mcp_m=float(vt @ n), alignment_thumb=float(at),
                        thumb_vs_other_links={k: float(G.dist(G.geom['thumb_mcp'], g)[0]) for k, g in G.geom.items() if k not in ('thumb_mcp', 'thumb_metacarp')})
    assert best, 'no key geometry'
    G.set(best['q_contact'])
    best['index_vs_palm_m'] = float(G.dist(G.geom['index_int_dist'], G.geom['ability_hand'])[0])
    return dict(grasp='key', shape='box', size=[thickness, 2 * half, 2 * half], center=best['center'], R=best['R'],
                normal_toward_index=best['normal'], q_contact=best['q_contact'], closing=['thumb_mcp'],
                intended=['thumb_mcp', 'index_int_dist'], diagnostics={k: v for k, v in best.items() if k not in ('q_contact', 'center', 'R', 'normal')})


def solve_power(G, radius=.019, half_len=.045, z=.08, gap=.0005, cmc=-1.69):
    """38 mm cylinder across the palm (axis = hand x), 0.5 mm off the palm; fingers wrap from +y, thumb opposes."""
    G.m.geom_size[G.cyl] = [radius, half_len, 0]
    Rc = Rotation.from_euler('y', 90, degrees=True).as_matrix()  # cylinder axis -> hand x
    G.set(dict(thumb_cmc=cmc))
    ys = np.linspace(0., .06, 1201); y = None
    for yy in ys:
        G.place(G.cyl, [0., yy, z], Rc)
        if G.dist(G.cyl, G.geom['ability_hand'])[0] >= gap: y = float(yy); break
    G.place(G.cyl, [0., y, z], Rc)
    q = dict(thumb_cmc=cmc); contact = {}
    for f in FINGERS:
        for v in np.linspace(0, 1.4, 701):
            G.set({f + '_mcp': v, 'thumb_cmc': cmc})
            if min(G.dist(G.cyl, G.geom[f + '_prox'])[0], G.dist(G.cyl, G.geom[f + '_int_dist'])[0]) <= 0: contact[f + '_mcp'] = float(v); break
    for v in np.linspace(0, 1.4, 701):
        G.set(dict(thumb_mcp=v, thumb_cmc=cmc))
        if G.dist(G.cyl, G.geom['thumb_mcp'])[0] <= 0: contact['thumb_mcp'] = float(v); break
    assert len(contact) == 5, contact
    q.update(contact); G.set(q)
    cl = G.clearances(G.cyl)
    inter = {f'thumb_vs_{f}_int_dist': float(G.dist(G.geom['thumb_mcp'], G.geom[f + '_int_dist'])[0]) for f in FINGERS}
    return dict(grasp='power', shape='cylinder', size=[radius, 2 * half_len], center=[0., y, z], R=Rc.tolist(), axis='hand x',
                palm_normal_hand=[0., 1., 0.], q_contact=q, closing=['index_mcp', 'middle_mcp', 'ring_mcp', 'pinky_mcp', 'thumb_mcp'],
                intended=['thumb_mcp'] + [f + s for f in FINGERS for s in ('_prox', '_int_dist')] + ['ability_hand'],
                diagnostics=dict(clearances_at_contact=cl, thumb_finger_clearance_at_contact=inter, palm_gap_m=gap, diameter_m=2 * radius))


def solve(mode):
    G = HandGeometry()
    return dict(pinch=solve_pinch, key=solve_key, power=solve_power)[mode](G)


def penetration_check(mode, geo, q_joint, obj_pos_hand, obj_R_hand):
    """Signed distances (m) of each hand link hull to the object at a final simulated state."""
    G = HandGeometry(); g = G.box if geo['shape'] == 'box' else G.cyl
    if geo['shape'] == 'box': G.m.geom_size[g] = [geo['size'][0] / 2, geo['size'][1] / 2, geo['size'][2] / 2]
    else: G.m.geom_size[g] = [geo['size'][0], geo['size'][1] / 2, 0]
    G.set(q_joint); G.place(g, obj_pos_hand, obj_R_hand)
    return G.clearances(g)


# --------------------------------------------------------------------------- conditions
def force_conditions(mode):
    limits = [float(x) for x in a.limits.split(',')]; ks = [float(x) for x in a.stiffnesses.split(',')]
    out = []
    for cmd in ('preload', 'full'):
        for k in ks:
            for lim in limits:
                out.append(dict(name=f'{cmd}_kp{k:g}_lim{lim:g}', command=cmd, stiffness=k, damping=.2,
                                limits=dict(fingers=lim, thumb_mcp=lim, thumb_cmc=lim), velocity_limit=dict(fingers=3., thumb_mcp=3., thumb_cmc=3.)))
    if a.extra_configs:
        for c in json.loads(a.extra_configs.read_text()):
            c = dict(c, extra=True); c.setdefault('damping', .2); c.setdefault('stiffness', 20.); c.setdefault('command', 'preload'); c.setdefault('velocity_limit', dict(fingers=3., thumb_mcp=3., thumb_cmc=3.)); out.append(c)
    return out


def speed_conditions():
    out = []
    rec = json.loads(a.extra_configs.read_text()) if a.extra_configs else []
    lim_sets = [('lim1', dict(fingers=1., thumb_mcp=1., thumb_cmc=1.))] + [(c['name'], c['limits']) for c in rec]
    vel_sets = [('v3', dict(fingers=3., thumb_mcp=3., thumb_cmc=3.)),
                ('vspec', dict(fingers=np.deg2rad(375), thumb_mcp=np.deg2rad(375), thumb_cmc=np.deg2rad(550)))]
    for test in ('fingers', 'thumb_flex', 'thumb_rot'):
        for ln, lim in lim_sets:
            for vn, vel in vel_sets:
                for k in (20., 100.):
                    for ramp in (None, 1.5):
                        out.append(dict(name=f'{test}_{ln}_{vn}_kp{k:g}_' + ('step' if ramp is None else 'ramp1.5'), test=test,
                                        stiffness=k, damping=.2, limits=lim, velocity_limit=vel, target_ramp_rad_s=ramp))
    return out


# --------------------------------------------------------------------------- Isaac execution
def run_isaac(sim):
    import torch
    import isaaclab.sim as su
    import native_grasp_task as ng
    from grasp_benchmark_shared import check_imported_fk
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)
    out = a.output / a.run; out.mkdir(parents=True, exist_ok=True)
    mode = a.mode
    geo = solve(mode) if mode != 'speed' else None
    conds = force_conditions(mode) if mode != 'speed' else speed_conditions()
    n = len(conds)
    print('CALIBRATION', mode, a.run, 'conditions', n, flush=True)
    original = ng.scene_config
    far = (0.0, .9, 1.6)

    def factory(num, variant):
        cfg, spec = original(num, 'tabletop'); spec = spec.copy()
        common = dict(rigid_props=su.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                      collision_props=su.CollisionPropertiesCfg(), mass_props=su.MassCfg(mass=1.0), activate_contact_sensors=True,
                      visual_material=su.PreviewSurfaceCfg(diffuse_color=(.7, .2, .2)))
        if mode == 'power': shape = su.CylinderCfg(radius=geo['size'][0], height=geo['size'][1], axis='Z', **common)
        elif mode in ('pinch', 'key'): shape = su.CuboidCfg(size=tuple(geo['size']), **common)
        else: shape = su.CuboidCfg(size=(.01, .01, .01), **common)
        cfg.hammer.spawn = shape; cfg.hammer.init_state.pos = far; cfg.hammer.init_state.rot = (0., 0., 0., 1.)
        spec.update(tool_position_m=list(far), object_name=f'calibration-{mode}', controller='hand strength calibration (kinematic sensor object)')
        return cfg, spec

    ng.scene_config = factory
    try: e = ng.NativeGraspEnv(sim, n, 0, scene='tabletop', full_hand_contacts=True)
    finally: ng.scene_config = original
    fk = check_imported_fk(e)
    # thumb_metacarp sensor (same pattern as dexzero_native_controller.install_native_sensor)
    from pxr import Usd, UsdPhysics
    for prim in Usd.PrimRange(sim.stage.GetPrimAtPath('/World/envs/env_0/Robot')):
        if prim.GetName() == 'thumb_metacarp' and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            s = ContactSensor(ContactSensorCfg(prim_path=str(prim.GetPath()).replace('/env_0/', '/env_.*/'),
                                               filter_prim_paths_expr=[e.hammer_contact.cfg.prim_path], update_period=0.))
            s._initialize_callback(None); e.contact_sensors['thumb_metacarp'] = s
    assert set(e.contact_sensors) == set(LINKS), e.contact_sensors.keys()
    # Diagnostic-only sensors: contact points + unfiltered net force (self-collision detection) for torque balance.
    cp = {}
    for prim in Usd.PrimRange(sim.stage.GetPrimAtPath('/World/envs/env_0/Robot')):
        if prim.GetName() in LINKS and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            s = ContactSensor(ContactSensorCfg(prim_path=str(prim.GetPath()).replace('/env_0/', '/env_.*/'),
                                               filter_prim_paths_expr=[e.hammer_contact.cfg.prim_path], update_period=0.,
                                               track_contact_points=True, max_contact_data_count_per_prim=64))
            s._initialize_callback(None); cp[prim.GetName()] = s
    assert set(cp) == set(LINKS), cp.keys()
    dev = e.device; ids = torch.arange(n, device=dev)
    hj = [e.names.index(j) for j in HAND_JOINTS]

    def per_joint(key):
        return torch.tensor([[float(c[key][GROUP_OF[j]]) for j in HAND_JOINTS] for c in conds], device=dev, dtype=torch.float32)
    K = torch.tensor([[c['stiffness']] * len(hj) for c in conds], device=dev); D = torch.tensor([[c['damping']] * len(hj) for c in conds], device=dev)
    L = per_joint('limits'); V = per_joint('velocity_limit')
    e.robot.write_joint_stiffness_to_sim_index(stiffness=K, joint_ids=hj, env_ids=ids)
    e.robot.write_joint_damping_to_sim_index(damping=D, joint_ids=hj, env_ids=ids)
    e.robot.write_joint_effort_limit_to_sim_index(limits=L, joint_ids=hj, env_ids=ids)
    e.robot.write_joint_velocity_limit_to_sim_index(limits=V, joint_ids=hj, env_ids=ids)
    readback = {}
    for attr in ('joint_stiffness', 'joint_damping', 'joint_effort_limits', 'joint_vel_limits', 'joint_friction_coeff', 'joint_armature'):
        try: readback[attr] = getattr(e.robot.data, attr).torch[:, hj].cpu().numpy().round(5).tolist()
        except Exception as ex: readback[attr] = f'unavailable: {ex}'
    try:  # physics-level readback from the PhysX view (CPU model properties)
        view = e.robot.root_view
        readback['physx_max_forces_hand'] = np.asarray(view.get_dof_max_forces().numpy() if hasattr(view.get_dof_max_forces(), 'numpy') else view.get_dof_max_forces())[:, hj].round(5).tolist()
        readback['physx_stiffness_hand'] = np.asarray(view.get_dof_stiffnesses().numpy() if hasattr(view.get_dof_stiffnesses(), 'numpy') else view.get_dof_stiffnesses())[:, hj].round(5).tolist()
        readback['physx_max_velocity_hand'] = np.asarray(view.get_dof_max_velocities().numpy() if hasattr(view.get_dof_max_velocities(), 'numpy') else view.get_dof_max_velocities())[:, hj].round(5).tolist()
    except Exception as ex: readback['physx_view'] = f'unavailable: {ex}'
    # joint order inside the PhysX view may differ from Isaac Lab order; keep readback diagnostic only.

    lower = e.lower[hj].cpu().numpy(); upper = e.upper[hj].cpu().numpy()
    motors = ['index_mcp', 'middle_mcp', 'ring_mcp', 'pinky_mcp', 'thumb_mcp', 'thumb_cmc']
    start = np.zeros((n, len(motors))); cmd = np.zeros((n, len(motors)))
    if mode == 'speed':
        for i, c in enumerate(conds):
            if c['test'] == 'fingers': s0 = [0, 0, 0, 0, 0, 0.]; c1 = [FULL] * 4 + [0, 0.]
            elif c['test'] == 'thumb_flex': s0 = [0, 0, 0, 0, 0, -1.0]; c1 = [0] * 4 + [FULL, -1.0]
            else: s0 = [0, 0, 0, 0, 0, -.001]; c1 = [0] * 4 + [0, CMC_LOWER]
            start[i] = s0; cmd[i] = c1
    else:
        qc = geo['q_contact']
        base = np.array([qc.get(m_, .04 if m_ != 'thumb_cmc' else -1.5) for m_ in motors])
        for i, c in enumerate(conds):
            s0 = base.copy()
            for j in geo['closing']: s0[motors.index(j)] = max(0., base[motors.index(j)] - .06)
            c1 = base.copy(); c1[:5] += a.preload  # evaluators: motors[:5] += preload (not the rotator)
            if c['command'] == 'full':
                for j in geo['closing']: c1[motors.index(j)] = FULL
            start[i] = s0; cmd[i] = c1
    mi = [e.names.index(m_) for m_ in motors]
    lo = e.lower[mi].cpu().numpy() + .001; hi = e.upper[mi].cpu().numpy() - .001
    cmd = np.clip(cmd, lo, hi); start = np.clip(start, e.lower[mi].cpu().numpy(), e.upper[mi].cpu().numpy())
    q = e.home.clone(); q[:, mi] = torch.tensor(start, device=dev, dtype=torch.float32)
    q[:, e.pip_ids] = (.72349796 + 1.05851325 * q[:, e.mcp_ids]).clamp(.767, 2.609)
    final_cmd = torch.tensor(cmd, device=dev, dtype=torch.float32)
    e.target[:] = q.clone()
    if mode != 'speed' or True:
        ramp = torch.tensor([float('inf') if (mode != 'speed' or c.get('target_ramp_rad_s') is None) else c['target_ramp_rad_s'] for c in conds], device=dev)
    e.robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q), env_ids=ids)
    e.robot.set_joint_position_target_index(target=e.target)
    e.scene.reset(ids); sim.forward(); e.scene.update(0.)
    hand0 = e.robot.data.body_link_pose_w.torch[:, e.wrist_id].clone()
    obj = e.hammer.data.root_link_pose_w.torch.clone()
    if mode != 'speed':
        Rh = Rotation.from_quat(hand0[:, 3:].cpu().numpy())
        center = np.array(geo['center']); Rl = np.array(geo['R'])
        if geo['shape'] == 'cylinder': Rl_obj = Rl  # Isaac cylinder axis Z == MuJoCo cylinder axis z
        else: Rl_obj = Rl  # Isaac cuboid size (x,y,z) == MuJoCo box half-sizes order
        pos = hand0[:, :3].cpu().numpy() + Rh.apply(center)
        quat = (Rh * Rotation.from_matrix(Rl_obj)).as_quat()
        obj[:, :3] = torch.tensor(pos, device=dev, dtype=torch.float32); obj[:, 3:] = torch.tensor(quat, device=dev, dtype=torch.float32)
    e.hammer.write_root_pose_to_sim_index(root_pose=obj, env_ids=ids)
    e.scene.reset(ids); sim.forward(); e.scene.update(0.)
    obj0 = e.hammer.data.root_link_pose_w.torch.clone()

    body_ids = [e.robot.body_names.index(k) for k in LINKS]
    steps = int(round(a.duration / e.dt)); win = int(round(a.window / e.dt))
    rec = {k: [] for k in ('normal', 'total', 'q', 'qd', 'hand', 'obj', 'target')}
    names = list(LINKS)
    started = time.monotonic()
    sub = []  # 240 Hz samples for speed
    with torch.inference_mode():
        for step in range(steps):
            # rate-limited (or step) hand targets, as evaluate_dexgraspnet_isaac (1.5 rad/s) or ablation (step)
            cur = e.target[:, mi]; dlt = final_cmd - cur
            lim = (ramp * e.dt)[:, None]
            e.target[:, mi] = cur + torch.maximum(torch.minimum(dlt, lim), -lim)
            if mode == 'speed':
                e.coupling()
                for substep in range(4):
                    e.robot.set_joint_position_target_index(target=e.target)
                    e.scene.write_data_to_sim(); sim.step(render=False); e.scene.update(1 / 240)
                    sub.append((e.robot.data.joint_pos.torch[:, mi].cpu().numpy().copy(), e.robot.data.joint_vel.torch[:, mi].cpu().numpy().copy()))
                for s in e.contact_sensors.values(): s.update(1 / 240)
                if not torch.isfinite(e.robot.data.joint_pos.torch).all(): raise RuntimeError('nonfinite')
            else:
                e.advance()
            rec['normal'].append(torch.stack([e.contact_sensors[k].data.normal_force_matrix_w.torch.reshape(n, -1, 3).sum(1) for k in names], 1).cpu().numpy())
            rec['total'].append(torch.stack([e.contact_sensors[k].data.force_matrix_w.torch.reshape(n, -1, 3).sum(1) for k in names], 1).cpu().numpy())
            for s_ in cp.values(): s_.update(e.dt)
            rec.setdefault('cpos', []).append(torch.stack([cp[k].data.contact_pos_w.torch.reshape(n, -1, 3)[:, 0] for k in names], 1).cpu().numpy())
            rec.setdefault('net_all', []).append(torch.stack([cp[k].data.net_forces_w.torch.reshape(n, -1, 3).sum(1) for k in names], 1).cpu().numpy())
            rec.setdefault('bodies', []).append(e.robot.data.body_link_pose_w.torch[:, body_ids].cpu().numpy())
            rec['q'].append(e.robot.data.joint_pos.torch[:, hj].cpu().numpy()); rec['qd'].append(e.robot.data.joint_vel.torch[:, hj].cpu().numpy())
            rec['target'].append(e.target[:, hj].cpu().numpy())
            rec['hand'].append(e.robot.data.body_link_pose_w.torch[:, e.wrist_id].cpu().numpy()); rec['obj'].append(e.hammer.data.root_link_pose_w.torch.cpu().numpy())
            if step % 60 == 0: print('STEP', mode, a.run, step, flush=True)
    R_ = {k: np.asarray(v) for k, v in rec.items()}
    np.savez_compressed(out / f'{mode}-timeseries.npz', **R_, links=np.array(names), joints=np.array(HAND_JOINTS),
                        conditions=np.array([c['name'] for c in conds]), dt=e.dt)
    Kn = K.cpu().numpy(); Ln = L.cpu().numpy(); Dn = D.cpu().numpy()
    results = []
    for i, c in enumerate(conds):
        row = dict(condition=c)
        if mode == 'speed':
            qs = np.array([s[0][i] for s in sub]); vs = np.array([s[1][i] for s in sub]); dt = 1 / 240
            js = {'fingers': ['index_mcp', 'middle_mcp', 'ring_mcp', 'pinky_mcp'], 'thumb_flex': ['thumb_mcp'], 'thumb_rot': ['thumb_cmc']}[c['test']]
            per = {}
            for j in js:
                k = motors.index(j); x = qs[:, k]; x0 = start[i, k]; x1 = cmd[i, k]; span = x1 - x0
                frac = (x - x0) / span
                t10 = np.argmax(frac >= .1) * dt if (frac >= .1).any() else None
                t90 = np.argmax(frac >= .9) * dt if (frac >= .9).any() else None
                avg = (abs(.8 * span) / (t90 - t10)) if (t10 is not None and t90 is not None and t90 > t10) else None
                per[j] = dict(start=float(x0), command=float(x1), final=float(x[-1]), reached_fraction=float(frac[-1]),
                              peak_speed_rad_s=float(np.abs(vs[:, k]).max()), peak_speed_deg_s=float(np.rad2deg(np.abs(vs[:, k]).max())),
                              t10_s=t10, t90_s=t90, mean_speed_10_90_rad_s=avg, mean_speed_10_90_deg_s=(None if avg is None else float(np.rad2deg(avg))),
                              full_travel_time_s=(None if t90 is None else float(t90 / .9)))
            row['joints'] = per
            nm = R_['normal'][:, i]; row['max_contact_force_any_link_n'] = float(np.linalg.norm(nm, axis=-1).max())
            results.append(row); continue
        W = slice(steps - win, steps)
        nrm = R_['normal'][W, i]; tot = R_['total'][W, i]
        mag = np.linalg.norm(nrm, axis=-1)  # (win, links)
        mean_vec = nrm.mean(0); mean_mag = mag.mean(0)
        hand = R_['hand'][W, i]; Rw = Rotation.from_quat(hand[-1, 3:])
        def proj(axis_hand, link_names, vecs=nrm):
            ax = Rw.apply(axis_hand); idx = [names.index(l) for l in link_names]
            s = (vecs[:, idx] @ ax).sum(-1); return float(s.mean()), float(s.std())
        touched = {l: float(mean_mag[k]) for k, l in enumerate(names) if mean_mag[k] > .1}
        row.update(link_normal_force_mean_n={l: float(mean_mag[k]) for k, l in enumerate(names)},
                   link_total_force_mean_n={l: float(np.linalg.norm(tot[:, k], axis=-1).mean()) for k, l in enumerate(names)},
                   touched_links=touched, unintended_contacts={l: v for l, v in touched.items() if l not in geo['intended']},
                   intended_links=geo['intended'])
        fingers_links = [f + s for f in FINGERS for s in ('_prox', '_int_dist')]
        if mode == 'pinch':
            nh = np.array(geo['normal_toward_thumb'])
            th = proj(nh, ['thumb_mcp', 'thumb_metacarp']); ix = proj(-nh, ['index_prox', 'index_int_dist'])
            row['metrics'] = dict(thumb_side_normal_n=th[0], thumb_side_std_n=th[1], index_side_normal_n=ix[0], index_side_std_n=ix[1],
                                  thumb_side_magnitude_n=float(np.linalg.norm(nrm[:, [names.index('thumb_mcp'), names.index('thumb_metacarp')]].sum(1), axis=-1).mean()),
                                  free_gauge_estimate_n=min(th[0], ix[0]))
            row['primary_force_n'] = th[0]; row['primary_std_n'] = th[1]
        elif mode == 'key':
            nh = np.array(geo['normal_toward_index'])  # thumb -> index; reaction on the thumb points along -nh
            th = proj(-nh, ['thumb_mcp', 'thumb_metacarp']); ix = proj(nh, ['index_prox', 'index_int_dist'])
            row['metrics'] = dict(thumb_side_normal_n=th[0], thumb_side_std_n=th[1], index_side_normal_n=ix[0], index_side_std_n=ix[1],
                                  thumb_side_magnitude_n=float(np.linalg.norm(nrm[:, [names.index('thumb_mcp'), names.index('thumb_metacarp')]].sum(1), axis=-1).mean()))
            row['primary_force_n'] = th[0]; row['primary_std_n'] = th[1]
        else:
            # force ON the hand link; fingers pull the handle toward the palm => reaction on fingers points away from palm (+y_hand)
            ny = np.array(geo['palm_normal_hand'])
            fsq = proj(ny, fingers_links); thy = proj(ny, ['thumb_mcp', 'thumb_metacarp']); palm = proj(ny, ['ability_hand'])
            sum_f = mag[:, [names.index(l) for l in fingers_links]].sum(-1)
            sum_ft = mag[:, [names.index(l) for l in fingers_links + ['thumb_mcp', 'thumb_metacarp']]].sum(-1)
            row['metrics'] = dict(finger_squeeze_along_palm_normal_n=fsq[0], finger_squeeze_std_n=fsq[1],
                                  thumb_along_palm_normal_n=thy[0], palm_along_palm_normal_n=palm[0],
                                  sum_finger_normal_magnitudes_n=float(sum_f.mean()), sum_finger_thumb_normal_magnitudes_n=float(sum_ft.mean()),
                                  sum_all_link_normal_magnitudes_n=float(mag.sum(-1).mean()), sum_std_n=float(sum_ft.std()))
            row['primary_force_n'] = fsq[0]; row['primary_std_n'] = fsq[1]
        # steadiness and sanity
        prim_series = None
        half = win // 2
        allmag = mag.sum(-1)
        row['steady'] = dict(total_normal_first_half_n=float(allmag[:half].mean()), total_normal_second_half_n=float(allmag[half:].mean()),
                             relative_drift=float(abs(allmag[half:].mean() - allmag[:half].mean()) / max(allmag.mean(), 1e-6)),
                             relative_std=float(allmag.std() / max(allmag.mean(), 1e-6)), finite=bool(np.isfinite(R_['normal'][:, i]).all() and np.isfinite(R_['q'][:, i]).all()),
                             max_link_force_entire_run_n=float(np.linalg.norm(R_['normal'][:, i], axis=-1).max()),
                             max_joint_speed_last_window_rad_s=float(np.abs(R_['qd'][W, i]).max()))
        qf = R_['q'][-1, i]; tg = R_['target'][-1, i]; qdf = R_['qd'][-1, i]
        pd = np.clip(Kn[i] * (tg - qf) - Dn[i] * qdf, -Ln[i], Ln[i]); unclipped = Kn[i] * (tg - qf)
        row['joints_final'] = {j: dict(q=float(qf[k]), target=float(tg[k]), pd_torque_est_nm=float(pd[k]), unclipped_pd_nm=float(unclipped[k]),
                                       saturated=bool(abs(unclipped[k]) >= Ln[i][k])) for k, j in enumerate(HAND_JOINTS)}
        # torque balance: contact torque about each joint axis (child-body z, origin = child body) vs PD torque
        tb = {}
        bod = R_['bodies'][W, i]; cpos = R_['cpos'][W, i]; ftot = R_['total'][W, i]
        chains = {'index_mcp': ('index_prox', ['index_prox', 'index_int_dist']), 'index_pip': ('index_int_dist', ['index_int_dist']),
                  'thumb_mcp': ('thumb_mcp', ['thumb_mcp']), 'thumb_cmc': ('thumb_metacarp', ['thumb_metacarp', 'thumb_mcp'])}
        for f in FINGERS[1:]:
            chains[f + '_mcp'] = (f + '_prox', [f + '_prox', f + '_int_dist']); chains[f + '_pip'] = (f + '_int_dist', [f + '_int_dist'])
        for j, (child, links_) in chains.items():
            ci = names.index(child); org = bod[:, ci, :3]; ax = Rotation.from_quat(bod[:, ci, 3:]).apply([0., 0., 1.])
            tau = np.zeros(len(org))
            for l in links_:
                li = names.index(l); pts = cpos[:, li]; ok = np.isfinite(pts).all(-1)
                t = np.einsum('ij,ij->i', np.cross(np.where(ok[:, None], pts - org, 0.), ftot[:, li]), ax); tau += np.where(ok, t, 0.)
            k = HAND_JOINTS.index(j)
            tb[j] = dict(contact_torque_nm=float(tau.mean()), pd_torque_est_nm=float(pd[k]), sum_nm=float(tau.mean() + pd[k]))
        row['torque_balance'] = tb
        na = R_['net_all'][W, i]
        row['unfiltered_minus_object_force_n'] = {l: float(np.linalg.norm(na[:, k] - ftot[:, k], axis=-1).mean()) for k, l in enumerate(names)}
        hand_disp = np.linalg.norm(R_['hand'][-1, i, :3] - hand0[i, :3].cpu().numpy()); obj_disp = np.linalg.norm(R_['obj'][-1, i, :3] - obj0[i, :3].cpu().numpy())
        Rh_f = Rotation.from_quat(R_['hand'][-1, i, 3:]); Ro_f = Rotation.from_quat(R_['obj'][-1, i, 3:])
        rel_pos = Rh_f.inv().apply(R_['obj'][-1, i, :3] - R_['hand'][-1, i, :3]); rel_R = (Rh_f.inv() * Ro_f).as_matrix()
        qd = {f + '_mcp': float(qf[HAND_JOINTS.index(f + '_mcp')]) for f in FINGERS}
        qd.update({f + '_pip': float(qf[HAND_JOINTS.index(f + '_pip')]) for f in FINGERS}); qd['thumb_mcp'] = float(qf[8]); qd['thumb_cmc'] = float(qf[9])
        pen = penetration_check(mode, geo, qd, rel_pos, rel_R)
        row['sanity'] = dict(hand_displacement_m=float(hand_disp), object_displacement_m=float(obj_disp),
                             min_signed_distance_m=float(min(pen.values())), signed_distance_by_link_m=pen)
        results.append(row)
    report = dict(mode=mode, run=a.run, spec=SPEC, profile=a.profile, preload_rad=a.preload, duration_s=a.duration, window_s=a.window,
                  physics_dt=1 / 240, control_dt=e.dt, geometry=geo, imported_fk_validation=fk, parameter_readback=readback,
                  execution_parameters={k: v for k, v in e.spec.items() if k not in ('object_asset',)},
                  gravity='on (hand pointing down, arm held by stiff PD at home pose)', object='kinematic (immovable) rigid shape, friction .8 via the evaluation material binding',
                  force_sensor_field='normal_force_matrix_w (normal only; force_matrix_w total incl. friction also logged)',
                  results=results, wall_seconds=time.monotonic() - started)
    (out / f'{mode}.json').write_text(json.dumps(report, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n')
    print('CALIBRATION COMPLETE', mode, a.run, flush=True)
    for r in results:
        if mode == 'speed': print('SPEED', r['condition']['name'], {j: round(v['peak_speed_deg_s'], 1) for j, v in r['joints'].items()}, flush=True)
        else: print('FORCE', r['condition']['name'], round(r['primary_force_n'], 3), {k: round(v, 2) for k, v in r['metrics'].items()}, 'touched', list(r['touched_links']), 'minsd', round(r['sanity']['min_signed_distance_m'], 4), flush=True)


# --------------------------------------------------------------------------- summary
def summarize():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    runs = a.runs.split(','); data = {}
    for r in runs:
        for m_ in ('pinch', 'key', 'power', 'speed'):
            f = a.output / r / f'{m_}.json'
            if f.exists(): data[(r, m_)] = json.loads(f.read_text())
    def rows(r, m_, cmd='preload', k=20.):
        d = data.get((r, m_));
        if not d: return []
        return [x for x in d['results'] if x['condition'].get('command') == cmd and x['condition']['stiffness'] == k and not x['condition'].get('extra')
                and len(set(x['condition']['limits'].values())) == 1]
    lim_of = lambda x: x['condition']['limits']['fingers']
    metric_defs = [('pinch', 'thumb_side_normal_n', SPEC['pinch_n']), ('pinch', 'index_side_normal_n', SPEC['pinch_n']),
                   ('key', 'thumb_side_normal_n', SPEC['key_n']), ('power', 'finger_squeeze_along_palm_normal_n', SPEC['power_n']),
                   ('power', 'sum_finger_thumb_normal_magnitudes_n', SPEC['power_n'])]
    table = {}
    for m_, met, sp in metric_defs:
        for cmd in ('preload', 'full'):
            for k in (20., 100.):
                for r in runs:
                    rr = rows(r, m_, cmd, k)
                    table.setdefault(f'{m_}:{met}:{cmd}:kp{k:g}', {})[r] = {f'{lim_of(x):g}': x['metrics'][met] for x in rr}
    # repeatability
    rep = {}
    for key, per in table.items():
        if len(per) >= 2:
            a0, a1 = list(per.values())[:2]
            diffs = [abs(a0[l] - a1[l]) / max(abs(a0[l]), 1e-6) for l in a0 if l in a1]
            rep[key] = max(diffs) if diffs else None
    # interpolate limit that meets spec (Kp20 preload, run1)
    def lim_for(m_, met, sp, k=20., cmd='preload'):
        per = table.get(f'{m_}:{met}:{cmd}:kp{k:g}', {}).get(runs[0], {})
        if not per: return None
        ls = sorted(per, key=float); x = np.array([float(l) for l in ls]); y = np.array([per[l] for l in ls])
        if y.max() < sp: return dict(limit=None, note=f'spec {sp} N not reached (max {y.max():.2f} N at {x[y.argmax()]:g} N·m)')
        if y.min() > sp: return dict(limit=float(sp / y[0] * x[0]), note='extrapolated below sweep, linear through origin')
        return dict(limit=float(np.interp(sp, y, x)), note='linear interpolation in sweep')
    needed = {f'{m_}:{met}': lim_for(m_, met, sp) for m_, met, sp in metric_defs}
    # plot
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    colors = {'thumb_side_normal_n': '#2a6fdb', 'index_side_normal_n': '#d9822b', 'finger_squeeze_along_palm_normal_n': '#2a6fdb',
              'sum_finger_thumb_normal_magnitudes_n': '#d9822b'}
    labels = {'thumb_side_normal_n': 'thumb side', 'index_side_normal_n': 'index side', 'finger_squeeze_along_palm_normal_n': 'finger squeeze along palm normal',
              'sum_finger_thumb_normal_magnitudes_n': 'sum |F| fingers+thumb'}
    for ax, (m_, sp, title) in zip(axs, [('pinch', SPEC['pinch_n'], 'Pinch (10 mm block)'), ('key', SPEC['key_n'], 'Key / lateral (4 mm plate)'), ('power', SPEC['power_n'], 'Power (38 mm cylinder)')]):
        for m2, met, _ in metric_defs:
            if m2 != m_: continue
            for k, ls in ((20., '-'), (100., ':')):
                for r, mk in zip(runs[:2], ('o', 'x')):
                    per = table.get(f'{m_}:{met}:preload:kp{k:g}', {}).get(r, {})
                    if not per: continue
                    xs = sorted(per, key=float)
                    ax.plot([float(l) for l in xs], [per[l] for l in xs], ls, marker=mk, color=colors[met], alpha=.9 if k == 20 else .5,
                            label=f'{labels[met]}, Kp{k:g}' + (f' ({r})' if r != runs[0] else ''))
        ax.axhline(sp, color='k', lw=1.2, ls='--'); ax.text(.02, sp, f' spec {sp:g} N', va='bottom', transform=ax.get_yaxis_transform())
        ax.axvline(1.0, color='grey', lw=.8, ls='-.'); ax.set_title(title); ax.set_xlabel('per-joint effort limit [N·m]'); ax.set_ylabel('steady normal force [N]')
        ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.suptitle('Simulated Ability hand grip force vs per-joint effort limit (0.12 rad preload; dashed = manufacturer spec; dash-dot = current 1.0 N·m)')
    fig.savefig(a.output / 'force_vs_effort_limit.png', dpi=150)
    summary = dict(spec=SPEC, runs=runs, force_table=table, repeatability_max_relative_difference=rep, limit_needed_for_spec_kp20_preload=needed)
    # extra (recommended) configs
    extras = {}
    for (r, m_), d in data.items():
        for x in d['results']:
            if x['condition'].get('extra'): extras.setdefault(x['condition']['name'], {}).setdefault(r, {})[m_] = x.get('metrics', x.get('joints'))
    summary['extra_conditions'] = extras
    resid = {}
    for name, per in extras.items():
        for r, ms in per.items():
            g = {}
            if 'pinch' in ms:
                g['pinch_thumb_side_n'] = ms['pinch']['thumb_side_normal_n']; g['pinch_index_side_n'] = ms['pinch']['index_side_normal_n']
            if 'key' in ms: g['key_thumb_side_n'] = ms['key']['thumb_side_normal_n']
            if 'power' in ms:
                g['power_finger_squeeze_n'] = ms['power']['finger_squeeze_along_palm_normal_n']; g['power_sum_finger_thumb_n'] = ms['power']['sum_finger_thumb_normal_magnitudes_n']
            specs = dict(pinch_thumb_side_n=SPEC['pinch_n'], pinch_index_side_n=SPEC['pinch_n'], key_thumb_side_n=SPEC['key_n'],
                         power_finger_squeeze_n=SPEC['power_n'], power_sum_finger_thumb_n=SPEC['power_n'])
            resid.setdefault(name, {})[r] = {k: dict(force_n=v, spec_n=specs[k], relative_error=(v - specs[k]) / specs[k]) for k, v in g.items()}
    summary['extra_condition_residuals_vs_spec'] = resid
    sp = {}
    for (r, m_), d in data.items():
        if m_ == 'speed': sp[r] = {x['condition']['name']: {j: dict(peak_deg_s=v['peak_speed_deg_s'], mean_10_90_deg_s=v['mean_speed_10_90_deg_s'], reached=v['reached_fraction']) for j, v in x['joints'].items()} for x in d['results']}
    summary['speed'] = sp
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    combined = dict(summary=summary, raw={f'{r}/{m_}': d for (r, m_), d in data.items()})
    (a.output / 'results.json').write_text(json.dumps(combined, indent=1) + '\n')
    print(json.dumps(dict(needed=needed, repeatability=rep), indent=1))


def main():
    if a.mode == 'summarize': summarize(); return
    if a.mode == 'geometry':
        out = a.output; out.mkdir(parents=True, exist_ok=True)
        g = {m_: solve(m_) for m_ in ('pinch', 'key', 'power')}
        (out / 'geometry.json').write_text(json.dumps(g, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o)) + '\n')
        print(json.dumps(g, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))); return
    import isaaclab.sim as su
    cfg = su.SimulationCfg(device=a.device, dt=1 / 240, render_interval=4)
    with launch_simulation(cfg, a):
        run_isaac(su.SimulationContext(cfg)); sys.stdout.flush(); os._exit(0)


if __name__ == '__main__':
    main()
