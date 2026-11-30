"""Three preserved geometry-designed wraps as a separate hand-capability diagnostic."""
import json
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from dexgraspnet_psyonic import PsyonicHand,ToolObject,MOTORS
R=Path(__file__).resolve().parents[1];A=R/'artifacts/experiment-audit-v1';O=A/'manual-hammer-control-generation/hammer';O.mkdir(parents=True,exist_ok=True)
asset=next(x for x in json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text()) if x['name']=='hammer')
sample=json.loads((R/'artifacts/tabletop-grasp/validation/table-scene-validation.json').read_text())['sample_tool_poses_xyzw'][0];rt=Rotation.from_quat(sample[3:]).as_matrix();yaw=np.arctan2(rt[1,0],rt[0,0]);rt=Rotation.from_euler('z',np.pi/2-yaw).as_matrix()@rt
center=np.asarray(asset['mesh_origin_offset']);tool=np.array([.56,-.055,.60])+rt@center;t=[];rot=[];motors=[]
for index in (4,5,6):
 g=json.loads((R/f'artifacts/secure-grasp/geometry-{index}.json').read_text());t.append(rt.T@(np.asarray(g['wrist_position_m'])-tool));rot.append(rt.T@np.asarray(g['wrist_rotation']));motors.append(g['hand_targets_rad'])
t=np.asarray(t);rot=np.asarray(rot);motors=np.asarray(motors);hand=PsyonicHand('cpu',71);hand.set_parameters(torch.tensor(np.c_[t,rot[:,:,0],rot[:,:,1],motors],dtype=torch.float32));obj=ToolObject(asset,3,'cpu',2000,71)
with torch.no_grad():penetration=hand.cal_distance(obj.surface_points_tensor).max(-1).values.clamp_min(0).numpy();clearance=hand.cal_dis_plane(obj.plane_parameters).min(-1).values.numpy()
np.savez_compressed(O/'grasps.npz',translation=t,rotation=rot,motors=motors,energy=np.arange(3,dtype=float),synthesis_valid=np.ones(3,dtype=bool),maximum_penetration=penetration,table_clearance=clearance,strict_geometric_valid=(penetration<=.002)&(clearance>=-.0005),motor_names=np.array(MOTORS))
(O/'generation.json').write_text(json.dumps(dict(method='GeometryControl',diagnostic_only=True,not_an_off_the_shelf_method_result=True,candidates=3,source_geometry_indices=[4,5,6],source='Preserved geometry-designed multi-finger wraps, no neural policy',canonical_frame_conversion='T_world_centeredtool = T_world_originaltool * Translation(mesh_origin_offset)',ranking='Fixed source geometry index, no physics-outcome selection',maximum_penetration_m=penetration.tolist(),table_clearance_m=clearance.tolist()),indent=2))
print('Manual capability control',penetration,clearance)
