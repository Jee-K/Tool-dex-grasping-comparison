"""Check released model loading, optimizer execution and a full-size fitting step."""
import sys,time
from pathlib import Path
import numpy as np,torch
from gendexgrasp_psyonic import PsyonicCMapAdam,ROOT,fit_metrics
torch.set_num_threads(2);torch.manual_seed(71);np.random.seed(71)
data=np.load(ROOT/'artifacts/gendexgrasp/maps-v1/hammer/contact_maps.npz')
goal=torch.tensor(np.c_[data['points'],data['normals'],data['values'][0]],device='cuda:0',dtype=torch.float32)
model=PsyonicCMapAdam('psyonic',num_particles=32,device='cuda:0')
model.reset(goal,'probe','align_dist')
started=time.monotonic()
for step in range(5):
    model.step();torch.cuda.synchronize();print('Step',step,'seconds',time.monotonic()-started,'min energy',float(model.energy.min()),'peak GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
with torch.no_grad():
    stats=fit_metrics(model)
    print('MAE range',float(stats['mae'].min()),float(stats['mae'].max()),flush=True)
    assert torch.isfinite(model.q_current).all()
    assert (model.q_current[:,9:]>=model.q_joint_lower).all() and (model.q_current[:,9:]<=model.q_joint_upper).all()
