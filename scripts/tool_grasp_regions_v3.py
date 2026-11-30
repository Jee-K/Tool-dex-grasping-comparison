"""Estimate contacted tool regions from measured forces and retained replay geometry.

Force recordings identify a digit or palm but omit contact coordinates. Localize these
contacts using sampled collider surfaces. Ambiguous/unlocalized patches stay visible.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from dexgraspnet_psyonic import PsyonicHand

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [['thumb_mcp']] + [[d + '_prox', d + '_int_dist'] for d in ('index', 'middle', 'ring', 'pinky')] + [['ability_hand']]
RULES = {
    'hammer': 'handle x <= 50 mm; head x >= 70 mm; neck is transition',
    'screwdriver': 'handle x <= 8 mm; shaft x >= 25 mm; transition band between',
    'drill': 'grip 0 <= y <= 50 mm; motor housing y <= -27 mm; battery y >= 62 mm; transitions elsewhere',
    'clamp': 'handles x >= 18 mm; jaws x <= -18 mm; pivot is transition',
    'tape_measure': 'case housing is preferred; contact near blade exit/hook, lock or belt clip is reported separately using the named collision parts',
}


def sample_object(asset):
    if asset['name'] == 'tape_measure':
        names, points = [], []
        for i, (part, src) in enumerate(zip(asset['collision_part_names'], asset['collision_parts'])):
            mesh = trimesh.load(src, force='mesh')
            p = trimesh.sample.sample_surface(mesh, max(500, round(400000 * mesh.area)), seed=81+i)[0]
            points.append(p)
            names.extend([part] * len(p))
        points = np.concatenate(points)
        names = np.asarray(names)
        labels = np.where(np.isin(names, ['body', 'case', 'housing']), 'preferred', names)
        return cKDTree(points), labels
    mesh = trimesh.load(asset['collision'], force='mesh')
    points = trimesh.sample.sample_surface(mesh, 30000, seed=81)[0]
    x, y = points[:, 0] * 1000, points[:, 1] * 1000
    if asset['name'] == 'hammer':
        labels = np.select([x <= 50, x >= 70], ['preferred', 'head'], 'transition')
    elif asset['name'] == 'screwdriver':
        labels = np.select([x <= 8, x >= 25], ['preferred', 'shaft'], 'transition')
    elif asset['name'] == 'drill':
        labels = np.select([(y >= 0) & (y <= 50), y <= -27, y >= 62], ['preferred', 'motor_housing', 'battery'], 'transition')
    else:
        labels = np.select([x >= 18, x <= -18], ['preferred', 'jaws'], 'transition')
    return cKDTree(points), labels


def label_case(base, hand_points, tool, spec):
    d = json.loads((base / 'evaluation.json').read_text())
    tree, regions = tool
    rows = []
    succeeds = [r for r in d['records'] if r['success']]
    if not succeeds:
        return rows
    with np.load(base / 'evaluation-replay.npz') as z:
        body_ids = {str(v): i for i, v in enumerate(z['body_names'])}
        # Both replay formats are 10 Hz. Select final 10 snapshots of scored retention.
        end = np.arange(-10, 0)
        objects, hands, forces = [z[k][end] for k in ('object_poses', 'body_poses', 'forces')]
    for record in succeeds:
        trial = record['trial']
        frames = []
        patches = {}
        for t in range(10):
            obj = objects[t, trial]
            obj_rotation = Rotation.from_quat(obj[3:])
            active = []
            for g, links in enumerate(GROUPS):
                if forces[t, trial, g] <= .1:
                    continue
                pieces = []
                for link in links:
                    pose = hands[t, trial, body_ids[link]]
                    world = Rotation.from_quat(pose[3:]).apply(hand_points[link]) + pose[:3]
                    pieces.append(obj_rotation.apply(world - obj[:3], inverse=True))
                distances, ids = tree.query(np.concatenate(pieces))
                closest = distances.min()
                labels = sorted(set(regions[ids[distances <= min(.006, closest + .002)]].tolist()))
                patch = labels[0] if len(labels) == 1 else 'ambiguous' if labels else 'unlocalized'
                active.append(patch)
                patches[patch] = patches.get(patch, 0) + 1
            if active and all(label == 'preferred' for label in active):
                frames.append('preferred_only')
            elif any(label not in ('preferred','transition','ambiguous','unlocalized') for label in active):
                frames.append('other_region_contact')
            else:
                frames.append('uncertain')
        label = next((k for k in ('preferred_only','other_region_contact') if frames.count(k) >= 9), 'uncertain')
        rows.append(dict(trial=trial, candidate=record['grasp_index'], label=label, frame_labels=frames,
                         digit_frame_region_counts=patches))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=ROOT/'artifacts/grasp-comparison-v3')
    args = p.parse_args()
    hand = PsyonicHand('cpu', seed=81)
    skin = {}
    for links in GROUPS:
        for name in links:
            mesh = trimesh.util.concatenate(hand.mesh[name])
            skin[name] = trimesh.sample.sample_surface(mesh, 500, seed=81)[0]
    assets = json.loads((ROOT/'artifacts/tool-assets-v3/manifest.json').read_text())
    tool_geometry = {a['name']: sample_object(a) for a in assets}
    assert all('preferred' in labels for _, labels in tool_geometry.values())
    cases = []
    for path in sorted((args.output / 'physics').glob('*/*/*/static/evaluation.json')):
        variant, seed, name = path.relative_to(args.output / 'physics').parts[:3]
        rows = label_case(path.parent, skin, tool_geometry[name], name)
        cases.append(dict(variant=variant, seed=int(seed), tool=name, retained=len(rows), trials=rows))
    result = dict(rules=RULES, definition='Conservative geometric estimate over last 1 s. Measured digit/palm force >0.1 N. Candidate surface patches within 2 mm of nearest pair and <=6 mm apart. Region label requires agreement in >=9/10 snapshots. Rigid tool; task execution, trigger reach and actual contact coordinates are unmeasured.',
                  cases=cases)
    dest = args.output / 'functional-regions.json'
    tmp = dest.with_suffix('.pending.json')
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(dest)
    print('Labeled', len(cases), 'cases and', sum(c['retained'] for c in cases), 'retained grasps')


if __name__ == '__main__':
    main()
