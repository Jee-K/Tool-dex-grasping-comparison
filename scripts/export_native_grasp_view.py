"""Export manufacturer visual meshes and measured-joint replay for a CPU viewer."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/native-grasp'
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--base',type=Path,default=BASE,help='Task artifact root (native-grasp or tabletop-grasp).')
p.add_argument('--environment',type=int,help='Replay this environment rather than selecting the largest lift.')
p.add_argument('--successful',action='store_true',help='Select an episode whose runtime hold criterion passed.')
p.add_argument('--failed',action='store_true',help='Select the highest-lifting episode that did not pass the recorded hold criterion.')
p.add_argument('--recording',type=Path)
p.add_argument('--label',help='Explicit provenance caption, e.g. a scripted diagnostic rather than a policy.')
p.add_argument('--first-episode',action='store_true',help='Trim a stage-labelled replay before its first environment reset.')
p.add_argument('--validation',type=Path,default=BASE/'validation/validation.json')
args=p.parse_args()
if args.successful and args.failed:p.error('Choose either --successful or --failed')
BASE=args.base.resolve()
dest=BASE/'viewer';dest.mkdir(parents=True,exist_ok=True)
m=mujoco.MjModel.from_xml_path(str(BASE/'ur5e_ability.xml'));d=mujoco.MjData(m)
body_names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,i) for i in range(1,m.nbody)]
assets=[]
for bi,name in enumerate(body_names,1):
    meshes=[]
    for gi in range(m.ngeom):
        if m.geom_bodyid[gi]!=bi or m.geom_contype[gi]!=0:continue
        mi=m.geom_dataid[gi]
        if m.geom_type[gi]!=mujoco.mjtGeom.mjGEOM_MESH:continue
        a=m.mesh_vertadr[mi];n=m.mesh_vertnum[mi];f=m.mesh_faceadr[mi];nf=m.mesh_facenum[mi]
        mesh=trimesh.Trimesh(vertices=m.mesh_vert[a:a+n].copy(),faces=m.mesh_face[f:f+nf].copy(),process=False)
        T=np.eye(4);T[:3,:3]=Rotation.from_quat(m.geom_quat[gi][[1,2,3,0]]).as_matrix();T[:3,3]=m.geom_pos[gi]
        mesh.apply_transform(T);mesh.visual.vertex_colors=np.tile((m.geom_rgba[gi]*255).astype(np.uint8),(len(mesh.vertices),1));meshes.append(mesh)
    if meshes:
        file=dest/(name+'.glb');trimesh.util.concatenate(meshes).export(file)
        assets.append({'body':name,'mesh':str(file)})
(dest/'assets.json').write_text(json.dumps(assets,indent=2)+'\n')
if args.recording:
    r=np.load(args.recording,allow_pickle=False)
    # Show the environment with the largest recorded lift, labelled with the
    # aggregate policy evaluation as well; this is not an unbiased success rate.
    frames=slice(None)
    if args.failed:
        if 'success_flags' not in r:raise ValueError('Failure selection requires recorded success flags')
        length=int(r['episode_length_steps'])//4
        candidates=[]
        for start in range(0,len(r['heights'])-length+1,length):
            for env in range(r['heights'].shape[1]):
                end=start+length
                if not r['success_flags'][start:end,env].any():
                    candidates.append((float(r['heights'][start:end,env].max()),env,start))
        if not candidates:raise ValueError('No recorded failure found')
        _,env,start=max(candidates);frames=slice(start,start+length)
    elif args.successful:
        if 'success_flags' not in r or not r['success_flags'].any():raise ValueError('This recording contains no verified successful episode')
        env=int(np.flatnonzero(r['success_flags'].any(0))[0])
        first=int(np.flatnonzero(r['success_flags'][:,env])[0]);length=int(r['episode_length_steps'])//4
        start=(first//length)*length;frames=slice(start,start+length)
    else:env=args.environment if args.environment is not None else int(np.max(r['heights'],axis=0).argmax())
    if args.first_episode:
        if args.environment is None or ('stage' not in r and 'episode_id' not in r):raise ValueError('--first-episode requires --environment and labelled episodes')
        resets=np.flatnonzero(np.diff(r['episode_id'][:,env])!=0)+1 if 'episode_id' in r else np.flatnonzero(np.diff(r['stage'][:,env])<0)+1
        if len(resets):frames=slice(0,int(resets[0]))
    q=r['joint_positions'][frames,env];tool=r['object_poses'][frames,env];names=list(r['joint_names'])
    label='Recorded physics trajectory (largest recorded lift; controller provenance unavailable)'
    report_path=args.recording.parent/'evaluation.json'
    if report_path.exists():
        report=json.loads(report_path.read_text())
        if report.get('end_to_end_tabletop'):
            label=f"Full tabletop evaluation: {report['controller']} controller; {report['secure_successes']}/{report['episodes']} secure holds"
        elif report.get('task')=='continuous hammer pose reaching':
            label=f"Continuous-pose policy evaluation: {report['full_sequence_successes']}/{report['completed_episodes']} full sequences"
        elif report.get('task') in ('pickup -> static hold -> small upright rotations','pickup -> adjust grasp -> withstand loads -> upright'):
            label=f"Pickup/retention/upright policy: {report['full_sequence_successes']}/{report['episodes']} full sequences"
        elif report.get('task') in ('DexGraspNet PSYONIC construction-tool benchmark','GenDexGrasp PSYONIC construction-tool benchmark'):
            label=f"{report.get('method','DexGraspNet')} {report['object']} {report['protocol']} evaluation: {report['successes']}/{report['selected_grasps']} physical successes"
        else:label=('Trained PPO' if report['training_performed'] else 'Frozen checkpoint')+' evaluation: '+report['curriculum']
        label+=f' · environment {env}'
        if args.successful:label+=' (verified successful episode)'
        elif args.failed:label+=' (recorded unsuccessful episode with highest lift)'
        elif args.environment is None:label+=' (largest recorded lift)'
    fps=float(r['fps'])
    if args.label:label=args.label+f' · environment {env}'
else:
    r=json.loads(args.validation.read_text());env=r['best_candidate']
    if 'environment_origins_m' in r:origin=np.array(r['environment_origins_m'][env])
    else:
        # Older validation records predate explicit origin logging. Clones use
        # exact 2m grid offsets, inferred from the known initializer.
        origin=np.round((np.array(r['records'][0]['wrist_poses'][env][:3])-np.array([.53,-.03,.58]))/2)*2
    q=np.array([f['joint_positions'][env] for f in r['records']]);tool=np.array([f['object_poses'][env] for f in r['records']]);tool[:,:3]-=origin
    names=r['physical_joint_names'];label='Commanded physics validation: recorded successful grasp (not learned)';fps=6.
addresses=[m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in names]
poses=[]
if args.recording and 'body_poses' in r and 'body_names' in r:
    # Preserve the measured Isaac poses when available, including its base
    # transform, rather than reconstructing the trajectory in another engine.
    poses=r['body_poses'][frames,env];body_names=r['body_names']
else:
    for row in q:
        d.qpos[addresses]=row;mujoco.mj_forward(m,d)
        positions=d.xpos[1:].copy();positions[:,2]+=.12
        poses.append(np.concatenate((positions,d.xquat[1:, [1,2,3,0]]),axis=-1))
extra={}
if args.recording and 'goals' in r:extra['goals']=r['goals'][frames,env]
if args.recording:
    if 'stage_names' in r:extra['stage_names']=r['stage_names']
    if report_path.exists() and report.get('task')=='pickup -> static hold -> small upright rotations':
        extra['stage_names']=np.array(['pickup','static hold (10s)','upright rotation','verification hold (5s)'])
    elif report_path.exists() and report.get('task')=='pickup -> adjust grasp -> withstand loads -> upright':
        extra['stage_names']=np.array(['pickup','grasp adjustment','load test','upright and verification'])
    for key in ('forces','finger_count','secure','stage','goal_quaternions','tracking_position_error','tracking_angle_error','recovery_mode','episode_id'):
        if key in r:extra[key]=r[key][frames,env]
    for key in ('external_force','external_torque'):
        if key in r:extra[key]=r[key][frames,env]
pending=dest/'replay.pending.npz'
np.savez_compressed(pending,body_poses=np.array(poses),body_names=np.array(body_names),object_poses=tool,fps=fps,label=label,**extra)
pending.replace(dest/'replay.npz')
print(label,':',len(q),'frames, environment',env)
