"""Run released D(R,O) three-hand weights and validation IK on the left Allegro."""
import json
import os
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import trimesh

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/native-tool-baselines-v1'
repo=OUT/'dro-release'
# The release locates its data and model directories relative to __file__.
for name in ('utils','model','data_utils'):
    shutil.copytree(ROOT/'vendor/DRO-Grasp'/name,repo/name,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__'))
sys.path.insert(0,str(repo))
from model.network import Network
from utils.controller import controller
from utils.hand_model import create_hand_model
from utils.multilateration import multilateration
from utils.optimization import process_transform, create_problem, optimization
from utils.se3_transform import compute_link_pose

def main():
    cfg=SimpleNamespace(emb_dim=512,latent_dim=64,pretrain=None,center_pc=True,block_computing=True)
    net=Network(cfg,'validate').cuda().eval()
    net.load_state_dict(torch.load(repo/'ckpt/model/model_3robots.pth',map_location='cpu'))
    torch.set_num_threads(2)
    hand=create_hand_model('allegro',torch.device('cpu'))
    dest=OUT/'dro'
    dest.mkdir(exist_ok=True)
    for i,a in enumerate(json.loads((ROOT/'artifacts/tool-assets-v3/manifest.json').read_text())):
        file=dest/(a['name']+'.npz')
        if file.exists():continue
        seed=81+1000*i
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        mesh=trimesh.load_mesh(a['visual'])
        xyz=torch.tensor(mesh.sample(512),dtype=torch.float32)
        output=[]
        for _ in range(8):
            initial=torch.stack([hand.get_initial_q() for _ in range(4)])
            robot=torch.stack([hand.get_transformed_links_pc(q)[:,:3] for q in initial])
            cloud=xyz.expand(len(initial),-1,-1).cuda()
            with torch.no_grad():
                distances=net(robot.cuda(),cloud)['dro']
                predicted=multilateration(distances,cloud).cpu()
            transform,_=compute_link_pose(hand.links_pc,predicted,is_train=False)
            targets=process_transform(hand.pk_chain,transform)
            layer=create_problem(hand.pk_chain,targets.keys())
            output.append(optimization(hand.pk_chain,layer,initial,targets).detach())
        q=torch.cat(output)
        outer,inner=controller('allegro',q)
        assert torch.isfinite(q).all() and torch.isfinite(outer).all() and torch.isfinite(inner).all()
        with file.with_suffix('.tmp').open('wb') as f:
            np.savez(f,q=q.numpy(),outer=outer.numpy(),inner=inner.numpy(),cloud=xyz.numpy(),
                     names=hand.pk_chain.get_joint_parameter_names(),seed=seed)
        file.with_suffix('.tmp').replace(file)
        print('Generated',a['name'],len(q),flush=True)
if __name__=='__main__':main()
