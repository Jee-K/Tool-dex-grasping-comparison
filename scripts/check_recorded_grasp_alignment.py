"""Independent global arm FK and executed object-relative wrist alignment."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from ur5_kinematics import UR5Kinematics
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1';kin=UR5Kinematics();rows=[]
for base,generation in [(O/'material-corrected/graspit',R/'artifacts/graspit/generation-v3'),(O/'general-quality128-mu08-physics',O/'general-legal128-mu08')]:
 paths=list(base.glob('*/static/evaluation.json')) if 'material-corrected' in str(base) else list(base.glob('*/evaluation.json'))
 for file in paths:
  report=json.loads(file.read_text());name=report['object'];saved=np.load(file.parent/'evaluation-replay.npz');g=np.load(generation/name/'grasps.npz');bodies=list(saved['body_names']);names=list(saved['joint_names']);arm=[names.index(x) for x in ('shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint')];wi=bodies.index('ability_hand');global_p=[];global_r=[];relative_p=[];relative_r=[]
  for row in report['records']:
   if not row['planned']:continue
   i=row['trial'];j=row['grasp_index'];actual=saved['body_poses'][0,i,wi];tool=saved['object_poses'][0,i];q=saved['joint_positions'][0,i,arm];T=kin.forward(q);aw=Rotation.from_quat(actual[3:]).as_matrix();tr=Rotation.from_quat(tool[3:]).as_matrix()
   global_p.append(np.linalg.norm(T[:3,3]-actual[:3]));global_r.append(Rotation.from_matrix(T[:3,:3]@aw.T).magnitude());relative_p.append(np.linalg.norm(tr.T@(actual[:3]-tool[:3])-g['translation'][j]));relative_r.append(Rotation.from_matrix(tr.T@aw@g['rotation'][j].T).magnitude())
  if global_p:
   row=dict(source=str(file),object=name,planned=len(global_p),max_global_arm_fk_position_m=float(max(global_p)),max_global_arm_fk_orientation_rad=float(max(global_r)),median_initial_relative_position_error_m=float(np.median(relative_p)),max_initial_relative_position_error_m=float(max(relative_p)),median_initial_relative_orientation_error_rad=float(np.median(relative_r)),max_initial_relative_orientation_error_rad=float(max(relative_r)))
   rows.append(row);print(row,flush=True)
result=dict(global_arm_fk_passed=all(r['max_global_arm_fk_position_m']<.001 and r['max_global_arm_fk_orientation_rad']<.001 for r in rows),records=rows,limitation='First saved physics frame is after one1/60s command step, not pre-step state. Relative mismatch includes initial physical settling, measured global FK does not.')
(O/'recorded-grasp-alignment.json').write_text(json.dumps(result,indent=2));assert result['global_arm_fk_passed']
