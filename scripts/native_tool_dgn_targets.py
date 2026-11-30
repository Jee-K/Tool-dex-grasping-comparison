"""Capture the released validator's force-preloaded posture before physics execution."""
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import patch
from isaacgym import gymapi  # upstream imports Gym before torch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/native-tool-baselines-v1/dexgraspnet'
GEN=ROOT/'artifacts/validity-v3/dexgraspnet-native/repo/grasp_generation'
os.chdir(GEN);sys.path.insert(0,str(GEN))
from utils import isaac_validator

class TargetsReady(Exception):
    pass

def collect(tool):
    rows=[]
    class Capture:
        def __init__(self, **kwargs):
            pass
        def set_asset(self,*args):
            pass
        def add_env(self,quat,pos,q,scale):
            assert scale==1
            rows.append(q.detach().cpu().numpy().copy())
        def run_sim(self):
            raise TargetsReady()
    sys.argv=['validate_grasps.py','--gpu','0','--val_batch','32','--mesh_path',str(OUT/'mesh'),
              '--grasp_path',str(OUT/'raw'),'--result_path',str(OUT/'native-targets'),'--object_code',tool]
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    with patch.object(isaac_validator,'IsaacValidator',Capture):
        try:runpy.run_path(str(GEN/'scripts/validate_grasps.py'),run_name='__main__')
        except TargetsReady:pass
    assert len(rows)==32 and np.isfinite(rows).all()
    np.savez(OUT/'native-targets'/(tool+'.npz'),joints=np.stack(rows))
if __name__=='__main__':
    for tool in ['hammer','screwdriver','drill','clamp','tape_measure']:
        collect(tool)
