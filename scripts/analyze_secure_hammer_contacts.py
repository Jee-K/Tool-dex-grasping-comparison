"""Locate the load-screen survivor's measured contacts on the benchmark hammer."""
import json,argparse
from pathlib import Path
import numpy as np,mujoco,trimesh
from scipy.spatial.transform import Rotation
from dexgraspnet_planning import SceneCollision
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1';folder=O/'corrected-robustness/limitedrange-firm/hammer';report=json.loads((folder/'evaluation.json').read_text());by={}
for row in report['records']:by.setdefault(row['source_trial'],[]).append(row)
winners=[i for i,rows in by.items() if len(rows)==18 and all(x['success'] for x in rows)];assert winners
p=argparse.ArgumentParser();p.add_argument('--trial',type=int);p.add_argument('--output',type=Path,default=O/'secure-hammer-contact-locations.json');a=p.parse_args();trial=winners[0] if a.trial is None else a.trial;assert trial in by
index=next(i for i,x in enumerate(report['records']) if x['source_trial']==trial and x['condition']=='gravity_nz');saved=np.load(folder/'evaluation-replay.npz');q=saved['joint_positions'][-1,index];tool=saved['object_poses'][-1,index];asset=report['asset'];checker=SceneCollision(asset);m=checker.model;d=checker.data
for name,value in zip(saved['joint_names'],q):d.qpos[checker.jids[str(name)]]=value
checker.set_tool(tool);mujoco.mj_forward(m,d);rr=Rotation.from_quat(tool[3:]).as_matrix();tool_geoms=np.flatnonzero(m.geom_bodyid==checker.tool);contacts=[]
for gid in range(m.ngeom):
 if not m.geom_contype[gid]:continue
 body=int(m.geom_bodyid[gid]);name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,body)
 if name not in checker.hand_body_names:continue
 closest=None
 for tid in tool_geoms:
  segment=np.zeros(6);distance=float(mujoco.mj_geomDistance(m,d,gid,int(tid),.1,segment))
  if closest is None or distance<closest['distance_m']:closest=dict(body=name,distance_m=distance,tool_local_point=((segment[3:]-tool[:3])@rr).tolist())
 if closest and closest['distance_m']<.004:contacts.append(closest)
mesh=trimesh.load(asset['visual'],force='mesh');vertices=np.asarray(mesh.vertices);bins=[]
for lo,hi in zip(np.linspace(asset['bounds_m'][0][0],asset['bounds_m'][1][0],11)[:-1],np.linspace(asset['bounds_m'][0][0],asset['bounds_m'][1][0],11)[1:]):
 points=vertices[(vertices[:,0]>=lo)&(vertices[:,0]<=hi)]
 if len(points):bins.append(dict(x_range_m=[float(lo),float(hi)],y_width_m=float(np.ptp(points[:,1])),z_width_m=float(np.ptp(points[:,2]))))
result=dict(source_trial=trial,grasp_index=report['records'][index]['grasp_index'],all18_passed=all(x['success'] for x in by[trial]),conditions_passed=sum(x['success'] for x in by[trial]),failed_conditions=[x for x in by[trial] if not x['success']],contact_regions=report['contact_regions'],hold_contact_fraction=report['records'][index]['hold_contact_fraction_by_region'],closest_measured_geometry_contacts=contacts,tool_sections=bins,interpretation='Measured final joint state with independent MuJoCo closest-surface queries; no functional-region labels inferred automatically, and this is not acquisition or actual hammering')
a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
