"""Compare geometric training targets with the actual retained hand posture."""
import json
import numpy as np,torch
from scipy.spatial.transform import Rotation
from dro_psyonic import AbilityDRO,ROOT
torch.set_num_threads(2);hand=AbilityDRO('cpu');rows=[]
assets=json.loads((ROOT/'artifacts/dro-grasp/general-assets/manifest.json').read_text())
for asset in assets:
    name=asset['name']
    for version in ['v2','v3']:
        folder=ROOT/f'artifacts/dro-grasp/teacher-physics-{version}'/name
        r=json.loads((folder/'evaluation.json').read_text());g=np.load(ROOT/f'artifacts/dro-grasp/teacher-generation-{version}'/name/'grasps.npz');d=np.load(folder/'evaluation-replay.npz')
        names=list(d['joint_names']);bodies=list(d['body_names']);wrist_index=bodies.index('ability_hand')
        for row in r['records']:
            if not row['success']:continue
            trial=row['trial'];index=row['grasp_index'];object_pose=d['object_poses'][-1,trial];wrist=d['body_poses'][-1,trial,wrist_index]
            Ro=Rotation.from_quat(object_pose[3:]).as_matrix();R=Ro.T@Rotation.from_quat(wrist[3:]).as_matrix();position=Ro.T@(wrist[:3]-object_pose[:3])
            command=g['motors'][index].copy();command[:5]+=.12;command=np.clip(command,hand.joints_lower.numpy()+.001,hand.joints_upper.numpy()-.001)
            actual=d['joint_positions'][-1,trial];measured=np.array([actual[names.index(n)] for n in ['index_mcp','middle_mcp','ring_mcp','pinky_mcp','thumb_mcp','thumb_cmc']])
            projected=measured.copy()
            for i,f in enumerate(['index','middle','ring','pinky']):projected[i]=(measured[i]+1.05851325*(actual[names.index(f+'_pip')]-.72349796))/(1+1.05851325**2)
            projected=np.clip(projected,hand.joints_lower.numpy()+.001,hand.joints_upper.numpy()-.001)
            actual_points=[]
            for body,points in hand.points_by_body.items():
                pose=d['body_poses'][-1,trial,bodies.index(hand.names[body])];Rb=Rotation.from_quat(pose[3:]).as_matrix()
                world=points.numpy()@Rb.T+pose[:3];actual_points.append((world-object_pose[:3])@Ro)
            actual_points=np.concatenate(actual_points)
            q=torch.tensor(np.stack([np.r_[position,R[:,0],R[:,1],m] for m in [command,projected]]),dtype=torch.float32)
            with torch.no_grad():cloud=hand.cloud(q).numpy()
            error=np.sqrt(((cloud-actual_points[None])**2).mean((1,2)))
            rows.append(dict(object=name,version=version,trial=trial,command_posture_point_rmse_mm=float(error[0]*1000),measured_projected_point_rmse_mm=float(error[1]*1000),
                maximum_motor_command_vs_measured_degrees=float(np.rad2deg(abs(command-measured)).max())))
report=dict(examples=len(rows),rows=rows,
    median_command_geometry_error_mm=float(np.median([x['command_posture_point_rmse_mm'] for x in rows])),
    median_measured_geometry_error_mm=float(np.median([x['measured_projected_point_rmse_mm'] for x in rows])))
(ROOT/'artifacts/experiment-audit-v1/dro-label-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='rows'}))
