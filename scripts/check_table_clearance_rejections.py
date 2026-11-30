"""Compare nominal synthesis-plane rejection with actual settled object/table geometry."""
import json
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from dexgraspnet_psyonic import PsyonicHand
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1';torch.set_num_threads(2);h=PsyonicHand('cpu',71);rows=[]
for method,generation in [('dexgraspnet','artifacts/dexgraspnet/generation-v2'),('gendexgrasp','artifacts/gendexgrasp/generation-v2'),('graspit','artifacts/graspit/generation-v3'),('dro-grasp','artifacts/dro-grasp/generation-v1')]:
 for reportfile in (O/'material-corrected'/method).glob('*/pickup/evaluation.json'):
  report=json.loads(reportfile.read_text());name=report['object'];g=np.load(R/generation/name/'grasps.npz');saved=np.load(reportfile.parent/'evaluation-replay.npz');q=np.c_[g['translation'],g['rotation'][:,:,0],g['rotation'][:,:,1],g['motors']]
  with torch.no_grad():h.set_parameters(torch.tensor(q,dtype=torch.float32));points=h.get_surface_points().numpy()
  for record in report['records']:
   if record['planning_failure']!='optimized_grasp_table_penetration':continue
   i=record['trial'];j=record['grasp_index'];obj=saved['object_poses'][0,i];rr=Rotation.from_quat(obj[3:]).as_matrix();actual=float((points[j]@rr[2]+obj[2]-.4).min());nominal=float(g['table_clearance'][j])
   rows.append(dict(method=method,object=name,trial=i,grasp_index=j,nominal_clearance_m=nominal,settled_clearance_m=actual,nominal_reject_but_settled_clear=actual>=-.0005,source=str(reportfile),note='First recorded physics frame after settling, not exact pre-step state'))
result=dict(cases=len(rows),nominal_reject_but_settled_clear=sum(x['nominal_reject_but_settled_clear'] for x in rows),largest_clearance_increase_m=max((x['settled_clearance_m']-x['nominal_clearance_m'] for x in rows),default=0),records=rows)
(O/'table-clearance-proxy-audit.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='records'})
for x in rows:
 if x['nominal_reject_but_settled_clear']:print(x)
