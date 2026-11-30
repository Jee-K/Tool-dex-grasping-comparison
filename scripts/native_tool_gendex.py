"""Fit the released Shadow model to the same frozen v3 contact maps."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from isaacgym import gymapi  # required before torch in Preview 4
import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT/'artifacts/validity-v3/gendexgrasp-native/repo'
os.chdir(REPO)
sys.path.insert(0, str(REPO))
from utils_model.CMapAdam import CMapAdam
from utils.set_seed import set_global_seed
from envs.tasks.grasp_test_force_shadowhand import IsaacGraspTestForce_shadowhand as NativeHand

def main():
    inputs = ROOT/'artifacts/grasp-comparison-v3/generation/gendex-maps'
    dest = ROOT/'artifacts/native-tool-baselines-v1/gendexgrasp'
    for oi,asset in enumerate(json.loads((ROOT/'artifacts/tool-assets-v3/manifest.json').read_text())):
        out = dest/asset['name']
        out.mkdir(parents=True, exist_ok=True)
        maps = np.load(inputs/asset['name']/'contact_maps.npz')
        pc = torch.tensor(np.column_stack((maps['points'], maps['normals'])),device='cuda',dtype=torch.float32)
        mesh = trimesh.load(asset['visual'],force='mesh')
        for j,values in enumerate(maps['values']):
            target = out/('%03d.npz'%j)
            if target.exists():
                continue
            set_global_seed(81+1000*oi+j)
            opt=CMapAdam('shadowhand', num_particles=32, init_rand_scale=.5, learning_rate=.005, energy_func_name='align_dist',device='cuda')
            goal=torch.cat((pc,torch.tensor(values,device='cuda').reshape(-1,1)),dim=1)
            opt.reset(goal,asset['name'],'align_dist')
            for _ in range(100):
                opt.step()
            k=int(opt.energy.argmin())
            q=opt.get_opt_q().detach()[k:k+1]
            # Use the release's FK/normal-based closure and joint order conversion.
            trial=SimpleNamespace(init_opt_q=q,object_mesh=mesh,env_num=1,device='cuda',cfg={'eval_policy':{'init':{'steps':0}}})
            trial.q_transfer_o2s=lambda poses:NativeHand.q_transfer_o2s(trial,poses)
            start=trial.q_transfer_o2s(q)
            NativeHand._set_normal_force_pose(trial)
            with target.with_suffix('.tmp').open('wb') as f:
                np.savez(f,q=q.cpu().numpy()[0],start=start.cpu().numpy()[0],target=trial.closure_q.cpu().numpy()[0],energy=opt.energy[k].item(),map_index=j,particle=k)
            target.with_suffix('.tmp').replace(target)
        print('Generated',asset['name'],flush=True)

if __name__=='__main__':
    main()
