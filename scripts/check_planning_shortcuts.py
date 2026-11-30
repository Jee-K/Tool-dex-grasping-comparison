"""Compare exact planner outcomes with/without branch-invariant collision pruning."""
import json,os,time
from pathlib import Path
import numpy as np
from dexgraspnet_planning import SceneCollision,plan_grasp
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1';assets=json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text());rows=[]
methods=[('dexgraspnet','artifacts/dexgraspnet/generation-v2'),('gendexgrasp','artifacts/gendexgrasp/generation-v2'),('graspit','artifacts/graspit/generation-v3'),('dro-grasp','artifacts/dro-grasp/generation-v1')]
for method,generation in methods:
 for asset in assets:
  base=O/'final-corrected'/method/asset['name']/'static';report=json.loads((base/'evaluation.json').read_text());spec=json.loads((base/'task-spec.json').read_text());saved=np.load(base/'evaluation-replay.npz');g=np.load(R/generation/asset['name']/'grasps.npz');checker=SceneCollision(asset);home=np.array([spec['arm_home'][n] for n in ('shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint')])
  selected=[]
  for planned in (True,False):
   candidates=[r for r in report['records'] if r['planned']==planned and r['planning_failure'] in (None,'final_collision','ik_unreachable')]
   selected+=candidates[:1]
  for r in selected:
   i=r['trial'];j=r['grasp_index'];tool=saved['object_poses'][0,i].copy()
   if r['planned']:tool[2]-=.15
   grasp={k:g[k][j] for k in ('translation','rotation','motors')};outputs=[];durations=[]
   for flag in ('0','1'):
    os.environ['GRASP_FAST_REJECT']=flag;checker.set_tool(tool+np.array([0,0,.15,0,0,0,0]));t=time.monotonic();out=plan_grasp(checker,grasp,tool,home,'static',81+i);outputs.append(out);durations.append(time.monotonic()-t)
   same=outputs[0]['valid']==outputs[1]['valid'] and (not outputs[0]['valid'] or np.allclose(outputs[0]['final_arm'],outputs[1]['final_arm']))
   row=dict(method=method,object=asset['name'],trial=i,valid_unpruned=outputs[0]['valid'],valid_pruned=outputs[1]['valid'],same=same,seconds=durations);rows.append(row);print(row,flush=True);assert same,row
# Explicitly reconsider the four false nominal-plane rejections with full pickup planning.
false_cases=[x for x in json.loads((O/'table-clearance-proxy-audit.json').read_text())['records'] if x['nominal_reject_but_settled_clear']];pickup=[]
for x in false_cases:
 asset=next(a for a in assets if a['name']==x['object']);base=Path(x['source']).parent;r=json.loads((base/'evaluation.json').read_text());spec=json.loads((base/'task-spec.json').read_text());saved=np.load(base/'evaluation-replay.npz');g=np.load(R/'artifacts/dexgraspnet/generation-v2'/x['object']/'grasps.npz');checker=SceneCollision(asset);tool=saved['object_poses'][0,x['trial']];checker.set_tool(tool);home=np.array([spec['arm_home'][n] for n in ('shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint')]);grasp={k:g[k][x['grasp_index']] for k in ('translation','rotation','motors')};out=plan_grasp(checker,grasp,tool,home,'pickup',81+x['trial']);row=dict(object=x['object'],trial=x['trial'],now_planned=out['valid'],remaining_failure=out.get('reason'));pickup.append(row);print('POSE-AWARE',row,flush=True)
(O/'planning-shortcut-verification.json').write_text(json.dumps(dict(passed=True,cases=len(rows),records=rows,false_table_rejections_reconsidered=pickup),indent=2))
