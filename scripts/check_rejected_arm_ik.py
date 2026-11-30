"""Read-only audit: test extra IK seeds on arm-collision rejections, never hide failures."""
import json,itertools,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from dexgraspnet_planning import SceneCollision
from ur5_kinematics import UR5Kinematics
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1';assets=json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text());rows=[];kin=UR5Kinematics()
for method,gen in [('dexgraspnet','artifacts/dexgraspnet/generation-v2'),('gendexgrasp','artifacts/gendexgrasp/generation-v2'),('graspit','artifacts/graspit/generation-v3')]:
 for asset in assets:
  base=O/'material-corrected'/method/asset['name']/'static';report=json.loads((base/'evaluation.json').read_text());plans=json.loads((base/'plans.json').read_text());saved=np.load(base/'evaluation-replay.npz');g=np.load(R/gen/asset['name']/'grasps.npz');checker=SceneCollision(asset)
  selected=[]
  for row,plan in zip(report['records'],plans):
   if row['planned'] or row['planning_failure'] not in ('final_collision','ik_unreachable'):continue
   bodies=(plan.get('last_collision') or {}).get('bodies',[])
   if row['planning_failure']=='final_collision' and not any(x in bodies for x in ('upper_arm_link','forearm_link','wrist_1_link','wrist_2_link','wrist_3_link')):continue
   selected.append(row)
  for row in selected[:2]:
   trial=row['trial'];j=row['grasp_index'];tool=saved['object_poses'][0,trial].copy();tool[2]+=.15;checker.set_tool(tool);rr=Rotation.from_quat(tool[3:]).as_matrix();p=tool[:3]+rr@g['translation'][j];rotation=rr@g['rotation'][j];valid=None;attempts=0;kinvalid=0
   for shoulder,elbow,wrist in itertools.product((-2.,0.,2.),(-1.6,1.6),(-1.57,1.57)):
    attempts+=1
    try:q=kin.inverse(p,rotation,np.array([shoulder,-1.2,elbow,-1.8,wrist,0.]))
    except RuntimeError:continue
    kinvalid+=1
    if not checker.check(q,g['motors'][j],True):valid=q.tolist();break
   result=dict(method=method,object=asset['name'],trial=trial,old_reason=row['planning_failure'],extra_seeds=attempts,kinematic_solutions=kinvalid,additional_collision_free_solution=valid,pose_source='First recorded object pose of rejected trial, plus same15cm air offset; first simulation-frame drift possible')
   rows.append(result);print(result,flush=True)
(O/'extra-ik-audit.json').write_text(json.dumps(dict(cases=len(rows),additional_collision_free=sum(r['additional_collision_free_solution'] is not None for r in rows),records=rows),indent=2))
