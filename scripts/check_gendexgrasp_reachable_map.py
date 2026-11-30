"""Reachable-map positive control, independent of released-map tool outcomes."""
import argparse,json,time
from pathlib import Path
import numpy as np, torch
from gendexgrasp_psyonic import PsyonicCMapAdam, fit_metrics, aligned_energy, ROOT
import gendexgrasp_psyonic as adapter
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(191);np.random.seed(191)
adapter.USE_FUSED_NEAREST=True
reference=ROOT/'artifacts/experiment-audit-v1/graspit-auto32-mu08-60cpu/hammer/grasps.npz'
g=np.load(reference);idx=2;maps=np.load(ROOT/'artifacts/gendexgrasp/maps-v1/hammer/contact_maps.npz')
q=torch.tensor(np.c_[g['translation'][idx:idx+1],g['rotation'][idx:idx+1,:,0],g['rotation'][idx:idx+1,:,1],g['motors'][idx:idx+1]],device='cuda:0',dtype=torch.float32)
goal=torch.tensor(np.c_[maps['points'],maps['normals'],maps['values'][0]],device='cuda:0',dtype=torch.float32)
m=PsyonicCMapAdam('psyonic',num_particles=8,device='cuda:0');m.reset(goal,'reachable-control','align_dist')
with torch.no_grad():
 m.handmodel.update_kinematics(q)
 target=aligned_energy(m.handmodel.get_surface_points_new(),m.object_point_cloud,m.object_normal_cloud,goal[:,6])[3][0]
 m.contact_value_goal=target
 m.q_current=q.expand(8,-1).clone();m.q_current[:,:3]+=torch.randn(8,3,device='cuda:0')*.002
 m.q_current[:,9:]+=torch.randn(8,6,device='cuda:0')*.02;m.q_current[:,9:].clamp_(m.q_joint_lower,m.q_joint_upper)
 m.q_current.requires_grad_();m.optimizer=torch.optim.Adam([m.q_current],lr=.001)
 initial=fit_metrics(m);before=initial['mae'].cpu().tolist()
trace=[];started=time.monotonic();best=1.
for i in range(300):
 m.step()
 if i in (0,99,299):
  with torch.no_grad():
   stats=fit_metrics(m);trace.append(dict(iteration=i+1,mae=stats['mae'].cpu().tolist(),f1=stats['f1'].cpu().tolist(),matches=int(stats['match_passed'].sum())))
with torch.no_grad():
 # Exact attainable target must reproduce itself, irrespective of optimization convergence.
 m.q_current=q;m.handmodel.update_kinematics(q);exact=fit_metrics(m)
report=dict(passed=float(exact['mae'][0])<1e-5 and trace[-1]['matches']>0,source=str(reference),source_index=idx,diagnostic_only=True,neural_training=False,learned_maps_used_as_target=False,exact_mae=float(exact['mae'][0]),initial_mae=before,trace=trace,seconds=time.monotonic()-started,note='Same hand/FK/contact loss; reachable target synthesized from a known pose. This is not a learned-map success or native-hand reproduction.')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
