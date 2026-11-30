"""Sample released DexFuncGrasp weights and refine Shadow grasps on full tool meshes.

Run with .venv-dexfuncgrasp. All landmarks saved in the physical object frame in metres.
"""
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / 'artifacts/dexfuncgrasp/native-v1/stageB'
NET = STAGE / 'repo/DexFuncGraspNet'
OUT = ROOT / 'artifacts/grasp-comparison-v3/generation/dexfuncgrasp'
TEMPLATES = STAGE / 'repo/Annotation/IsaacGym/assets/urdf/off/Obj_Data'
SEED = 81
COUNT = 32


def canonical_frame(name, points):
    """Rigid registration to category mesh coordinates; no grasp data or tool scaling."""
    if name not in ('screwdriver', 'drill'):
        return np.eye(3), np.zeros(3), {'rule': 'released comparison asset frame, unseen category'}
    if name == 'drill':
        meshes = [TEMPLATES / 'drill_hairdryer/unit_035_power_drill.obj']
        angles = [-90, -90, 0]
    else:
        meshes = sorted((TEMPLATES / 'screwdriver').glob('*.obj'))
        angles = [-90, 0, -90]
    canonical = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
    best = None
    sample = points[::2]
    center = (points.max(0) + points.min(0)) / 2
    for path in meshes:
        mesh = trimesh.load(path, force='mesh', process=False)
        reference = trimesh.sample.sample_surface(mesh, 2500, seed=SEED)[0] @ canonical
        tree = cKDTree(reference)
        ref_center = (reference.max(0) + reference.min(0)) / 2
        for permutation in itertools.permutations(range(3)):
            for signs in itertools.product((-1, 1), repeat=3):
                matrix = np.eye(3)[:, permutation] * signs
                if np.linalg.det(matrix) < 0:
                    continue
                offset = ref_center - center @ matrix
                mapped = sample @ matrix + offset
                error = (tree.query(mapped)[0].mean() + cKDTree(mapped).query(reference[::2])[0].mean()) / 2
                if best is None or error < best[0]:
                    best = (error, matrix, offset, path)
    error, matrix, offset, path = best
    return matrix, offset, dict(rule='minimum symmetric surface distance over proper signed axis permutations; bounding-box centers aligned', template=str(path.relative_to(ROOT)), registration_mean_distance_m=error)


def main():
    os.chdir(NET)
    sys.path[:0] = [str(NET), str(STAGE / 'tools')]
    from options.test_options import TestOptions
    from models import create_model
    from refine_after_completion import Modelopt
    from dataset_refine import Refinedataset
    from datasets.utils import trans_xml_pkl_batch

    sys.argv = [sys.argv[0], '--seed', str(SEED)]
    opt = TestOptions().parse()
    opt.name = ''
    model = create_model(opt)
    net = model.net.module if hasattr(model.net, 'module') else model.net
    net.eval()
    pad_ids = torch.load('hand_point_idx.pth')
    finger_order = ['firfinger', 'midfinger', 'ringfinger', 'litfinger', 'thumb']
    reader = Refinedataset.__new__(Refinedataset)
    weight = NET / 'checkpoints' / (opt.which_epoch + '_net.pth')
    assets = json.loads((ROOT / 'artifacts/tool-assets-v3/manifest.json').read_text())
    for index, asset in enumerate(assets):
        out = OUT / asset['name']
        out.mkdir(parents=True, exist_ok=True)
        if (out / 'shadow.npz').exists():
            continue
        seed = SEED + index
        torch.manual_seed(seed)
        np.random.seed(seed)
        mesh = trimesh.load(asset['visual'], force='mesh', process=False)
        points = trimesh.sample.sample_surface(mesh, 2500, seed=seed)[0]
        matrix, offset, frame = canonical_frame(asset['name'], points)
        pcs = torch.as_tensor(points @ matrix + offset, device='cuda', dtype=torch.float32).expand(COUNT, -1, -1).contiguous()
        with torch.no_grad():
            latent = torch.randn(COUNT, opt.latent_size, device='cuda')
            pose, confidence, _ = net.generate_grasps(pcs, latent.clone())
        xml_dir = out / 'shadow-refined'
        xml_dir.mkdir(exist_ok=True)
        files = [str(xml_dir / ('%03d.pkl' % i)) for i in range(COUNT)]
        identity_xyzw = torch.tensor([[0., 0., 0., 1.]]).expand(COUNT, -1)
        # The released refiner operates on 18 coupled Shadow coordinates; writes refined XML.
        Modelopt().grasping_opt(pose.detach(), pcs, files, identity_xyzw)
        angles = []
        for file in files:
            joints, _, _, _, _ = reader.reading_xml(str(Path(file).with_suffix('.xml')))
            for j in (3, 7, 11, 15):
                joints[:, j] += joints[:, j + 1]
            angles.append(joints[:, [0,1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,20,21]])
        with torch.no_grad():
            refined = torch.cat(angles).cuda()
            kp, skin = trans_xml_pkl_batch(refined / 1.5708, pose[:, 4:7] * 1000, pose[:, :4], device='cuda')
            pads = torch.stack([skin[:, pad_ids[k]].mean(1) for k in finger_order], dim=1)
            # In the author's separate joint-landmark array the little finger comes first.
            bases = kp[:, [17, 12, 7, 2, 22]]
            tips = (pads.cpu().numpy() * .001 - offset) @ matrix.T
            knuckles = (bases.cpu().numpy() * .001 - offset) @ matrix.T
        frame.update(seed=seed, ranks='32 prior draws; no ground-truth grasp, outcome selection or scale adjustment',
                     checkpoint_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(), input_cloud='2500 mesh surface points in metres',
                     refinement='released Modelopt.grasping_opt, up to 200 iterations, weights frozen',
                     mesh_to_canonical_row_rotation=matrix.tolist(), mesh_to_canonical_translation_m=offset.tolist(),
                     tool=asset['name'], count=COUNT, finger_order=['index','middle','ring','pinky','thumb'])
        (out / 'shadow.json').write_text(json.dumps(frame, indent=2))
        with (out / 'shadow.pending.npz').open('wb') as f:
            np.savez_compressed(f, pads=tips, knuckles=knuckles, points=points, raw_pose=pose.cpu().numpy(),
                                latent=latent.cpu().numpy(), refined_angles=refined.cpu().numpy(), confidence=confidence.cpu().numpy())
        (out / 'shadow.pending.npz').replace(out / 'shadow.npz')
        print('EXPORTED SHADOW', asset['name'], flush=True)


if __name__ == '__main__':
    main()
