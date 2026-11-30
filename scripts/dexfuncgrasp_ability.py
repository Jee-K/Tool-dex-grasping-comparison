"""Fit released Shadow fingertip predictions to the six coupled Ability motor coordinates."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from dexgraspnet_psyonic import MOTORS, PsyonicHand, ToolObject, rotation6d

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/grasp-comparison-v3/generation/dexfuncgrasp'
DIGITS = ('index', 'middle', 'ring', 'pinky', 'thumb')


class Landmarks:
    def __init__(self, hand):
        names = {name: i for i, name in hand.names.items()}
        self.distal = [names[f + '_int_dist'] for f in DIGITS[:4]] + [names['thumb_mcp']]
        self.knuckles = [names[f + '_prox'] for f in DIGITS[:4]] + [names['thumb_metacarp']]
        # In PsyonicHand the last six candidates on each distal body are its FSR centers
        # projected onto collider skin. Indices 0,1,2,5 are the distal pad and tip.
        self.pads = [hand.candidates[i][-6:][[0, 1, 2, 5]].mean(0) for i in self.distal]
        assert all((hand.model.site_bodyid == i).sum() == 6 for i in self.distal)
        self.hand = hand

    def local(self, fk):
        points = []
        for i, p in zip(self.distal, self.pads):
            matrix = fk[self.hand.names[i]].get_matrix()
            points.append(matrix[:, :3, :3] @ p + matrix[:, :3, 3])
        points.extend(fk[self.hand.names[i]].get_matrix()[:, :3, 3] for i in self.knuckles)
        return torch.stack(points, dim=1)


def align(source, target):
    """Proper rigid fit, in the column-vector convention used by PsyonicHand."""
    x = source - source.mean(1, keepdim=True)
    y = target - target.mean(1, keepdim=True)
    u, _, vh = torch.linalg.svd(x.transpose(1, 2) @ y)
    sign = torch.ones((len(x), 3), device=x.device)
    sign[:, -1] = torch.linalg.det(vh.transpose(1, 2) @ u.transpose(1, 2)).sign()
    rot = (vh.transpose(1, 2) * sign[:, None, :]) @ u.transpose(1, 2)
    pos = target.mean(1) - (rot @ source.mean(1).unsqueeze(-1)).squeeze(-1)
    return rot, pos


def collision_depth(hand, fk, sample, rot, pos):
    """Signed depth of object surface samples inside any convex hand collider."""
    local = (sample - pos[:, None]) @ rot
    depths = []
    for body, parts in hand.geometry.items():
        transform = fk[hand.names[body]].get_matrix()
        link = (local - transform[:, None, :3, 3]) @ transform[:, :3, :3]
        for part in parts:
            normals, offsets = part.convex_planes
            depths.append(-(link @ normals.T + offsets).amax(-1))
    return torch.stack(depths).amax(0).clamp_min(0)


def solve(hand, lm, target, sample=None):
    count = len(target)
    q = ((hand.joints_lower + hand.joints_upper) / 2).expand(count, -1).clone()
    local = lm.local(hand.fk(q))
    r0, p0 = align(local, target)
    orientation = r0[:, :, :2].transpose(1, 2).reshape(count, 6).contiguous().requires_grad_()
    offset = torch.zeros_like(p0, requires_grad=True)
    q.requires_grad_()
    optimizer = torch.optim.Adam([q, orientation, offset], lr=.026)
    for step in range(240):
        optimizer.zero_grad(set_to_none=True)
        pos = p0 + offset * .1
        rot = rotation6d(orientation)
        fk = hand.fk(q)
        landmarks = lm.local(fk) @ rot.transpose(1, 2) + pos[:, None]
        squared_mm = ((landmarks - target) * 1000).square().sum(-1)
        loss = squared_mm[:, :5].mean(1) + .22 * squared_mm[:, 5:].mean(1)
        if sample is not None:
            # Interleave four deterministic blocks. The final evaluation uses all 2000 samples.
            block = sample[:, step % 4::4]
            depth = collision_depth(hand, fk, block, rot, pos) * 1000
            loss = loss + 40 * depth.amax(1).square() + 10 * depth.square().mean(1)
        loss.sum().backward()
        if step == 160:
            optimizer.param_groups[0]['lr'] *= .3
        optimizer.step()
        with torch.no_grad():
            q.clamp_(hand.joints_lower, hand.joints_upper)
    with torch.no_grad():
        rot, pos = rotation6d(orientation), p0 + offset * .1
        obtained = lm.local(hand.fk(q)) @ rot.transpose(1, 2) + pos[:, None]
        return pos, rot, q.detach(), (obtained - target).norm(dim=-1)


def self_collision(hand, motors):
    model = hand.model
    data = mujoco.MjData(model)
    bodies = set(hand.bodies)
    result = []
    for row in motors:
        joints = dict(zip(MOTORS, row))
        for f in DIGITS[:4]:
            joints[f + '_pip'] = np.clip(.72349796 + 1.05851325 * joints[f + '_mcp'], .767, 2.609)
        for name, angle in joints.items():
            data.qpos[model.joint(name).qposadr[0]] = angle
        mujoco.mj_forward(model, data)
        bad = False
        for contact in data.contact:
            i, j = model.geom_bodyid[[contact.geom1, contact.geom2]]
            if i in bodies and j in bodies and i != j and model.body_parentid[i] != j and model.body_parentid[j] != i and contact.dist < -.0005:
                bad = True
                break
        result.append(bad)
    return np.asarray(result)


def run(asset, index, hand, lm):
    out = OUT / asset['name']
    if (out / 'grasps.npz').exists():
        return
    with np.load(out / 'shadow.npz') as data:
        target = torch.tensor(np.concatenate([data['pads'], data['knuckles']], 1), dtype=torch.float32, device=hand.device)
    assert target.shape == (32, 10, 3) and target.isfinite().all()
    obj = ToolObject(asset, len(target), str(hand.device), 2000, 71 + index)
    pos, rot, q, errors = solve(hand, lm, target, obj.surface_points_tensor[:, ::2])
    with torch.no_grad():
        hand.set_parameters(torch.cat([pos, rot[:, :, :2].transpose(1, 2).reshape(len(q), 6), q], 1))
        depth = hand.cal_distance(obj.surface_points_tensor).amax(1).clamp_min(0).cpu().numpy()
        clearance = hand.cal_dis_plane(obj.plane_parameters).amin(1).cpu().numpy()
    motors = q.cpu().numpy()
    self_bad = self_collision(hand, motors)
    residual = errors.cpu().numpy()
    rms = np.sqrt((residual[:, :5] ** 2).mean(axis=1))
    matched = (rms <= .020) & (residual[:, :5].max(1) <= .035)
    valid = ~self_bad
    strict = valid & (depth <= .002)
    arrays = dict(translation=pos.cpu().numpy(), rotation=rot.cpu().numpy(), motors=motors,
                  energy=rms, motor_names=np.array(MOTORS), synthesis_valid=valid,
                  strict_geometric_valid=strict, maximum_penetration=depth, table_clearance=clearance,
                  retarget_pad_distances_m=residual[:, :5], retarget_knuckle_distances_m=residual[:, 5:],
                  retarget_match=matched, hand_self_collision=self_bad, source_draw=np.arange(len(q)))
    assert all(np.isfinite(v).all() for v in arrays.values() if v.dtype.kind == 'f')
    assert np.allclose(np.linalg.det(arrays['rotation']), 1, atol=2e-5)
    report = dict(method='DexFuncGrasp', asset=asset['name'], synthesis=json.loads((out / 'shadow.json').read_text()),
                  adaptation='Rigid wrist and six bounded motors; calibrated hand geometry, published Ability coupling. Fit five distal pad centroids and five knuckle origins; object penetration penalty.',
                  ranking='Increasing RMS distal-pad mismatch; all 32 prior draws enter the denominator',
                  fit_criterion='Operational adaptation screen: pad RMS <= 20 mm and worst pad <= 35 mm. No hand self-collision deeper than 0.5 mm. Common evaluator separately rejects >2 mm sampled object penetration.',
                  strict_geometry='Self-collision and sampled penetration screen. Fit failures remain in physical diagnostic and fail the method-qualified count.',
                  proposed=len(q), matched=int(matched.sum()), geometrically_admissible=int(strict.sum()),
                  pad_rms_mm=(1000*rms).tolist(), hand_self_collisions=int(self_bad.sum()), neural_training=False)
    (out / 'generation.json').write_text(json.dumps(report, indent=2))
    with (out / 'grasps.pending.npz').open('wb') as file:
        np.savez_compressed(file, **arrays)
    (out / 'grasps.pending.npz').replace(out / 'grasps.npz')
    print(asset['name'], 'matched', matched.sum(), 'admissible', strict.sum(), 'median pad RMS (mm)', np.median(rms) * 1000, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--object')
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    hand = PsyonicHand('cuda:0', seed=81)
    lm = Landmarks(hand)
    if args.self_check:
        torch.manual_seed(81)
        q = hand.joints_lower + (.15 + .7 * torch.rand(8, 6, device=hand.device)) * (hand.joints_upper - hand.joints_lower)
        rot = rotation6d(torch.randn(8, 6, device=hand.device))
        target = lm.local(hand.fk(q)) @ rot.transpose(1, 2) + .04
        *_, residual = solve(hand, lm, target)
        print('Attainable landmark check max error (mm)', residual.max().item() * 1000, flush=True)
        if residual.max().item() > .002:
            raise RuntimeError('Ability landmark round trip exceeded 2 mm')
        return
    assets = json.loads((ROOT / 'artifacts/tool-assets-v3/manifest.json').read_text())
    for index, asset in enumerate(assets):
        if args.object is None or args.object == asset['name']:
            run(asset, index, hand, lm)


if __name__ == '__main__':
    main()
