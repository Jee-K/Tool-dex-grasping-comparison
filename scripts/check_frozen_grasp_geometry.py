"""Recompute frozen-candidate hand penetration with corrected convex signs; no resynthesis."""
import json
from pathlib import Path
import numpy as np,torch
from dexgraspnet_psyonic import PsyonicHand,ToolObject
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1';torch.set_num_threads(2);h=PsyonicHand('cuda:0',71);assets=json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text());rows=[]
for method,generation in [('dexgraspnet','artifacts/dexgraspnet/generation-v2'),('gendexgrasp','artifacts/gendexgrasp/generation-v2'),('graspit','artifacts/graspit/generation-v3'),('dro-grasp','artifacts/dro-grasp/generation-v1')]:
 for ai,asset in enumerate(assets):
  name=asset['name'];g=np.load(R/generation/name/'grasps.npz');q=np.c_[g['translation'],g['rotation'][:,:,0],g['rotation'][:,:,1],g['motors']];obj=ToolObject(asset,len(q),'cuda:0',2000,71+ai)
  with torch.no_grad():h.set_parameters(torch.tensor(q,device='cuda:0',dtype=torch.float32));new=h.cal_distance(obj.surface_points_tensor).max(-1).values.clamp_min(0).cpu().numpy()
  old=g['maximum_penetration'];outside=((g['motors']<h.joints_lower.cpu().numpy()-1e-5)|(g['motors']>h.joints_upper.cpu().numpy()+1e-5)).any(-1)
  row=dict(method=method,object=name,old_reject=int((old>.002).sum()),recomputed_reject=int((new>.002).sum()),old_reject_now_clear=np.flatnonzero((old>.002)&(new<=.002)).tolist(),old_clear_now_reject=np.flatnonzero((old<=.002)&(new>.002)).tolist(),out_of_motor_limits=np.flatnonzero(outside).tolist(),maximum_penetration_change_m=float(np.abs(new-old).max()))
  rows.append(row);print(row,flush=True)
(O/'frozen-geometry-audit.json').write_text(json.dumps(dict(rows=rows,recovered_sdf_candidates=sum(len(x['old_reject_now_clear']) for x in rows),new_sdf_rejections=sum(len(x['old_clear_now_reject']) for x in rows)),indent=2))
