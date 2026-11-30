"""Check actual table support, random placement, and collision-free approach reach."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from native_grasp_task import TABLE_CENTER,TABLE_SIZE,TABLE_TOP,HAND_R,ARM_JOINTS,HAND_MOTORS
from robot_collision import RobotCollisionChecker
from ur5_kinematics import UR5Kinematics


def check_table_scene(env,out):
    from pxr import UsdPhysics
    ids=torch.arange(env.num_envs,device=env.device)
    fixture_paths=[]
    for i in range(env.num_envs):
        for name in ('HeadSupport','TailSupport'):
            path=f'/World/envs/env_{i}/{name}'
            if env.sim.stage.GetPrimAtPath(path).IsValid():fixture_paths.append(path)
        table=env.sim.stage.GetPrimAtPath(f'/World/envs/env_{i}/Table/geometry/mesh')
        # Verify the table's collision API independently of importer path layout.
        from pxr import Usd
        root=env.sim.stage.GetPrimAtPath(f'/World/envs/env_{i}/Table')
        if not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(root)):
            raise RuntimeError('Tabletop has no physical collider')
    if fixture_paths:raise RuntimeError(f'Unexpected handle support fixtures: {fixture_paths}')
    checker=RobotCollisionChecker(conservative_visual=True,table_center=TABLE_CENTER,table_size=TABLE_SIZE)
    start_collisions=checker.check(env.names,env.home[0].cpu().numpy())
    if start_collisions:raise RuntimeError(f'Robot starts intersecting table/self: {start_collisions}')
    samples=[];forces=[];speeds=[]
    with torch.inference_mode():
        for trial in range(3):
            env.reset(ids)
            for _ in range(90):env.advance()
            pose=env.hammer.data.root_link_pose_w.torch.clone();pose[:,:3]-=env.scene.env_origins
            force=env.hammer_contact.data.net_forces_w.torch.reshape(env.num_envs,-1,3).sum(1)
            speed=env.hammer.data.root_vel_w.torch[:,:3].norm(dim=-1)
            samples.append(pose.cpu().numpy());forces.append(force.cpu().numpy());speeds.append(speed.cpu().numpy())
    samples=np.concatenate(samples);forces=np.concatenate(forces);speeds=np.concatenate(speeds)
    resting=(samples[:,2]>TABLE_TOP+.005)&(samples[:,2]<TABLE_TOP+.025)&(forces[:,2]>.5)&(speeds<.03)
    xmin,xmax,ymin,ymax=env.hammer_xy_bounds
    inside=(samples[:,0]>=xmin-.01)&(samples[:,0]<=xmax+.01)&(samples[:,1]>=ymin-.01)&(samples[:,1]<=ymax+.01)
    # This verifies approaches above each region; it does not claim that a
    # grasp can already be closed against the table or that pickup is learned.
    kin=UR5Kinematics();home=env.home[0,env.arm_ids].cpu().numpy();approaches=[]
    for x,y in ((xmin,ymin),(xmin,ymax),(xmax,ymin),(xmax,ymax),((xmin+xmax)/2,(ymin+ymax)/2)):
        position=np.array([x-.03,y+.025,TABLE_TOP+.24])
        try:
            q=kin.inverse(position,HAND_R,home)
            q=home+(q-home+np.pi)%(2*np.pi)-np.pi
            candidate=env.home[0].cpu().numpy().copy();candidate[env.arm_ids]=q
            collisions=checker.check(env.names,candidate)
            reachable=not collisions and np.all(np.abs(q-home)<=env.arm_window.cpu().numpy()+.01)
            approaches.append({'hammer_xy_m':[x,y],'approach_wrist_m':position.tolist(),'reachable':bool(reachable),'collisions':collisions})
        except RuntimeError as exc:approaches.append({'hammer_xy_m':[x,y],'reachable':False,'error':str(exc)})
    report={'scene':'tabletop','validation_revision':1,'passed':bool(resting.all() and inside.all() and all(a['reachable'] for a in approaches)),
        'support_fixtures':False,'table_top_m':TABLE_TOP,'table_size_m':TABLE_SIZE,
        'robot_initial_collisions':start_collisions,'robot_placement_error_m':env.maximum_initial_placement_error_m,
        'settled_samples':len(samples),'all_hammers_rest_on_table':bool(resting.all()),
        'all_samples_inside_workspace':bool(inside.all()),'hammer_xy_bounds_m':list(env.hammer_xy_bounds),
        'hammer_yaw_range_deg':env.hammer_yaw_range,'minimum_rest_z_m':float(samples[:,2].min()),'maximum_rest_z_m':float(samples[:,2].max()),
        'minimum_table_support_force_z_N':float(forces[:,2].min()),'maximum_rest_speed_m_s':float(speeds.max()),
        'approach_checks':approaches,'sample_tool_poses_xyzw':samples.tolist(),
        'pickup_success_validated':False,'note':'Physical scene and approach checks only; successful table pickup still requires policy evaluation.'}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'table-scene-validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='sample_tool_poses_xyzw'},indent=2),flush=True)
    if not report['passed']:raise RuntimeError('Flat-table scene validation failed; training not started')
    env.reset(ids)
    return report
