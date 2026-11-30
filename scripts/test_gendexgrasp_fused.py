"""Check full-size discrete pairs, objective and all pose gradients for five tools."""
import json,time
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
import gendexgrasp_psyonic as g
from gendexgrasp_fused import nearest_indices
torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(71)
hand=g.GenDexHand(32,'cuda:0');reports=[]
for index,name in enumerate(('hammer','screwdriver','drill','clamp','scissors')):
    R=torch.tensor(Rotation.random(32,random_state=71+index).as_matrix(),device='cuda:0',dtype=torch.float32)
    q=torch.cat((torch.randn(32,3,device='cuda:0')*.05,R[:,:,0],R[:,:,1],torch.rand(32,6,device='cuda:0')),1);q[:,14]*=-2
    maps=np.load(g.ROOT/'artifacts/gendexgrasp/maps-v1'/name/'contact_maps.npz')
    goal=torch.tensor(np.c_[maps['points'],maps['normals'],maps['values'][0]],device='cuda:0');p=goal[:,:3];normal=goal[:,3:6];target=goal[:,6]
    hand.update_kinematics(q);h=hand.get_surface_points()
    with torch.no_grad():
        d=torch.cdist(h,p[None].expand(32,-1,-1),compute_mode='donot_use_mm_for_euclid_dist');od=d.transpose(1,2)
        dot=(h@normal.T).transpose(1,2)-(p*normal).sum(-1)[None,:,None]
        contact=(od*torch.exp(2*(1-dot/(od+1e-5)))).argmin(-1);nearest=d.argmin(-1);c,n=nearest_indices(h,p,normal)
        differences=[int((c!=contact).sum()),int((n!=nearest).sum())];assert differences==[0,0],(name,differences)
        del d,od,dot
    results=[];seconds=[]
    for fused in (False,True):
        g.USE_FUSED_NEAREST=fused;pose=q.detach().clone().requires_grad_();hand.update_kinematics(pose)
        torch.cuda.synchronize();start=time.monotonic();value=g.aligned_energy(hand.get_surface_points(),p,normal,target)[0]
        gradient=torch.autograd.grad(value.sum(),pose)[0];torch.cuda.synchronize();seconds.append(time.monotonic()-start);results.append((value.detach(),gradient))
    torch.testing.assert_close(results[0][0],results[1][0],atol=3e-6,rtol=3e-5)
    torch.testing.assert_close(results[0][1],results[1][1],atol=3e-5,rtol=5e-4)
    row=dict(object=name,index_differences=differences,loss_max_error=float((results[0][0]-results[1][0]).abs().max()),
             gradient_max_error=float((results[0][1]-results[1][1]).abs().max()),seconds=seconds);reports.append(row);print(row,flush=True)
report=dict(passed=True,batch=32,hand_points=1408,object_points=2048,deterministic_algorithms=True,tools=reports)
(g.ROOT/'artifacts/gendexgrasp/fused-pair-check.json').write_text(json.dumps(report,indent=2)+'\n')
