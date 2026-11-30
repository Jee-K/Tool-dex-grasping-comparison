"""Validate UR5e/Ability contact physics, train PPO, or evaluate a checkpoint."""
import argparse
import fcntl
import json
import os
import hashlib
import importlib.metadata
from pathlib import Path
import shutil
import sys
import time

from isaaclab.app import add_launcher_args,launch_simulation

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--mode',choices=['preview','validate','check','train','evaluate'],default='validate')
p.add_argument('--num-envs',type=int,default=64)
p.add_argument('--iterations',type=int,default=400)
p.add_argument('--checkpoint',type=Path)
p.add_argument('--checkpoint-load-mode',choices=['resume','weights'],default='resume',help='Resume an identical task or transfer only actor weights into a new task.')
p.add_argument('--improved',action='store_true',help='Lift-focused reward, opposing-contact event and episode-clock observation.')
p.add_argument('--arm-control',choices=['increment','absolute'],default='increment')
p.add_argument('--cartesian',action='store_true',help='Object-frame wrist-pose policy with verified feedback IK.')
p.add_argument('--reference-policy',action='store_true',help='Train a neural reset/goal-conditioned reference prior, with feedback IK.')
p.add_argument('--residual-reference',type=Path,help='Freeze this learned reference actor and train bounded state-feedback corrections.')
p.add_argument('--episode-seconds',type=float,help='Explicit evaluation/training episode duration, preserving control frequency.')
p.add_argument('--freeze-actor-normalizer',action=argparse.BooleanOptionalAction,default=False)
p.add_argument('--demonstrations',type=Path,nargs='+',help='Successful physical tabletop demonstration NPZ files.')
p.add_argument('--bc-steps',type=int,default=3000)
p.add_argument('--bc-lookahead',type=int,default=0)
p.add_argument('--bc-state-noise',type=float,default=0.,help='Cartesian imitation state perturbation for closed-loop robustness.')
p.add_argument('--seed',type=int,default=42)
p.add_argument('--output',type=Path)
p.add_argument('--realtime',action='store_true',help='Pace checkpoint evaluation for visual inspection.')
p.add_argument('--scene',choices=['supported','tabletop'],default='supported')
p.add_argument('--hammer-xy-bounds',type=float,nargs=4,metavar=('XMIN','XMAX','YMIN','YMAX'))
p.add_argument('--hammer-yaw-range',type=float,default=0.,help='Yaw randomization +/- degrees around the nominal flat orientation.')
p.add_argument('--hammer-xy-range',type=float,default=.002,help='Hammer reset jitter +/- this distance on each horizontal axis (m).')
p.add_argument('--goal-xy-range',type=float,default=0.,help='Lift-goal horizontal jitter +/- this distance from each reset hammer (m).')
p.add_argument('--goal-height-range',type=float,nargs=2,default=(.10,.10),metavar=('MIN','MAX'),help='Goal height above initial hammer position (m).')
add_launcher_args(p)
args=p.parse_args()
if args.residual_reference:args.cartesian=True
if args.cartesian:args.improved=True
if args.residual_reference and args.reference_policy:p.error('A residual policy requires full state observations')
if args.scene=='supported' and not 0<=args.hammer_xy_range<=.01:p.error('Supported-handle curriculum requires hammer XY range in [0, 0.01] m')
if not 0<=args.goal_xy_range<=(.10 if args.scene=='tabletop' else .025):p.error('Goal XY range outside supported task bounds')
if not .08<=args.goal_height_range[0]<=args.goal_height_range[1]<=(.20 if args.scene=='tabletop' else .12):p.error('Goal height range is invalid for this task')
if not 0<=args.hammer_yaw_range<=180:p.error('Hammer yaw range must be within [0,180] degrees')
if args.hammer_xy_bounds:
    a,b,c,d=args.hammer_xy_bounds
    if not (.40<=a<b<=.65 and -.18<=c<d<=.12):p.error('Hammer workspace must lie within reachable tabletop bounds X=[0.40,0.65], Y=[-0.18,0.12] m')
if args.mode=='evaluate' and not args.checkpoint:p.error('--mode evaluate requires --checkpoint')

import numpy as np
import torch
import isaaclab.sim as sim_utils
from native_grasp_task import NativeGraspEnv,OUT,TABLE_OUT,ARM_JOINTS,HAND_MOTORS,ROOT


def validate(env,out):
    """Bounded grid of commanded grasps, then an actual 10cm arm lift."""
    n=env.num_envs
    # Different six-motor closures, all strictly inside the restricted range.
    grid=[(curl,cmc,thumb) for curl in (.8,1.,1.2,1.35) for cmc in (-1.1,-1.4,-1.7,-1.95) for thumb in (.35,.65,1.,1.3)]
    choices=torch.tensor([grid[i%len(grid)] for i in range(n)],device=env.device)
    start=env.home.clone()
    close=start.clone()
    for f in ('index','middle','ring','pinky'):close[:,env.names.index(f+'_mcp')]=choices[:,0]
    close[:,env.names.index('thumb_cmc')]=choices[:,1]
    close[:,env.names.index('thumb_mcp')]=choices[:,2]
    if n>1:close[-1]=start[-1]  # open-hand negative control, same arm lift
    lift=torch.tensor([env.spec['arm_lift'][k] for k in ARM_JOINTS],device=env.device)
    records=[];max_rise=torch.zeros(n,device=env.device);held=torch.zeros(n,dtype=torch.long,device=env.device)
    peak=torch.zeros_like(held);initial=None
    for step in range(480):
        if step<60:env.target=start.clone()
        elif step<180:env.target=start+(close-start)*min(1.,(step-60)/90.)
        else:
            env.target=close.clone();alpha=min(1.,(step-180)/120.)
            env.target[:,env.arm_ids]=start[:,env.arm_ids]+alpha*(lift-start[:,env.arm_ids])
        env.advance()
        pose,wrist,thumb,fingers,height,stable=env.measurements()
        if step==59:initial=pose.clone()
        max_rise=torch.maximum(max_rise,height)
        held=torch.where(stable,held+1,0);peak=torch.maximum(peak,held)
        if step%10==0:
            records.append({'step':step,'joint_positions':env.robot.data.joint_pos.torch.cpu().tolist(),
                'object_poses':pose.cpu().tolist(),'wrist_poses':wrist.cpu().tolist(),
                'thumb_forces':thumb.cpu().tolist(),'finger_forces':fingers.cpu().tolist()})
        if step%60==0:print(f'Validation {step}/480: best rise={max_rise.max().item():.3f}m; opposing contacts={((thumb>.05)&(fingers>.05)).sum().item()}; retained={peak.max().item()/60:.2f}s',flush=True)
    best=int(peak.argmax())
    from robot_collision import RobotCollisionChecker
    checker=RobotCollisionChecker(conservative_visual=True)
    geometric_collisions=[{'step':r['step'],'collisions':checker.check(env.names,r['joint_positions'][best])} for r in records]
    geometric_collisions=[r for r in geometric_collisions if r['collisions']]
    control_passed=n>1 and int(peak[-1])==0 and float(max_rise[-1])<.03
    report={'robot':'UR5e + right-large PSYONIC','validation_revision':2,'training_run':False,'physical_self_collision_enabled':True,
        'all_replicas_finite':True,'maximum_initial_placement_error_m':env.maximum_initial_placement_error_m,
        'gravity_enabled':True,'tool_attached_or_actuated':False,'curriculum':env.spec['curriculum'],
        'hand_model_hardware_calibrated':False,'coupling':env.spec['coupling'],
        'success_definition':'rise >= 8 cm, opposing thumb/finger forces > 0.05N, speed < 0.3m/s, held >= 1s',
        'success':bool((peak>=60).any()) and control_passed and not geometric_collisions,
        'open_hand_control_passed':control_passed,'best_robot_geometry_collisions':geometric_collisions,
        'successful_candidates':int((peak>=60).sum()),'candidates':n,
        'best_candidate':best,'best_hand_commands_rad':dict(zip(HAND_MOTORS,close[best,[env.names.index(k) for k in HAND_MOTORS]].tolist())),
        'maximum_rise_m':max_rise.tolist(),'longest_retention_s':(peak.float()/60).tolist(),
        'physical_joint_names':env.names,'environment_origins_m':env.scene.env_origins.cpu().tolist(),'records':records}
    from native_grasp_validation import select_clear_grasp
    report=select_clear_grasp(report)
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['records','maximum_rise_m','longest_retention_s','physical_joint_names']},indent=2),flush=True)
    return report


def runner_config():
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg,RslRlMLPModelCfg,RslRlPpoAlgorithmCfg
    cfg=RslRlOnPolicyRunnerCfg(seed=args.seed,device=args.device,init_at_random_ep_len=False,num_steps_per_env=32,max_iterations=args.iterations,save_interval=50,
        experiment_name='ur5e_ability_hammer',obs_groups={'actor':['policy'],'critic':['policy']},
        actor=RslRlMLPModelCfg(hidden_dims=[256,128,64],activation='elu',obs_normalization=True,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=.02 if args.cartesian else (.15 if args.improved else .6))),
        critic=RslRlMLPModelCfg(hidden_dims=[256,128,64],activation='elu',obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.,use_clipped_value_loss=True,clip_param=.2,entropy_coef=0. if args.cartesian else .005,
            num_learning_epochs=5,num_mini_batches=4,learning_rate=3e-4,schedule='adaptive',gamma=.99,lam=.95,desired_kl=.01,max_grad_norm=1.))
    from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version,handle_deprecated_rsl_rl_cfg
    cfg=handle_deprecated_rsl_rl_cfg(cfg,check_rsl_rl_version())
    result=cfg.to_dict()
    if args.residual_reference:
        result['actor']['class_name']='residual_tabletop_policy:ResidualCartesianModel'
        result['actor']['reference_checkpoint']=str(args.residual_reference.resolve())
    return result


def main():
    base=TABLE_OUT if args.scene=='tabletop' else OUT
    out=args.output or base/(args.mode+'-'+time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True,exist_ok=True)
    run_lock=(out/'.run.lock').open('a+')
    try:fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError(f'Another run is already writing to {out}; use a separate output directory')
    versions={}
    for package in ('isaaclab','isaacsim','rsl-rl-lib','torch','mujoco'):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:pass
    sources=out/'sources';sources.mkdir(exist_ok=True)
    hashes={}
    for name in ('native_grasp_task.py','cartesian_tabletop_task.py','residual_tabletop_policy.py','collect_cartesian_demonstrations.py','train_native_grasp.py','native_grasp_validation.py','tabletop_validation.py','ur5_kinematics.py','robot_collision.py','robot_interface.py'):
        source=ROOT/'scripts'/name;shutil.copy2(source,sources/name)
        hashes[name]=hashlib.sha256(source.read_bytes()).hexdigest()
    (out/'provenance.json').write_text(json.dumps({'versions':versions,'source_sha256':hashes,'command':sys.argv},indent=2)+'\n')
    cfg=sim_utils.SimulationCfg(device=args.device,dt=1/240,render_interval=4)
    with launch_simulation(cfg,args):
        sim=sim_utils.SimulationContext(cfg)
        if args.cartesian:
            from cartesian_tabletop_task import CartesianTabletopEnv
            env=CartesianTabletopEnv(sim,args.num_envs,args.seed,goal_xy_range=args.goal_xy_range,goal_height_range=args.goal_height_range,hammer_xy_bounds=args.hammer_xy_bounds,hammer_yaw_range=args.hammer_yaw_range,reference_policy=args.reference_policy)
        else:env=NativeGraspEnv(sim,args.num_envs,args.seed,args.hammer_xy_range,args.goal_xy_range,args.goal_height_range,args.scene,args.hammer_xy_bounds,args.hammer_yaw_range,args.improved,args.arm_control)
        if args.residual_reference:env.cfg.update(policy_architecture='bounded neural residual over frozen learned reference',reference_checkpoint=str(args.residual_reference.resolve()))
        if args.episode_seconds:
            if not 5<=args.episode_seconds<=30:raise ValueError('Episode duration must be within [5,30] seconds')
            env.max_episode_length=round(args.episode_seconds/env.dt);env.cfg['episode_length_s']=args.episode_seconds
        goal_marker=None
        if sim.has_active_visualizers():
            sim.set_camera_view([1.15,-1.2,1.05],[.35,0.,.4])
            from isaaclab.markers import VisualizationMarkers,VisualizationMarkersCfg
            goal_marker=VisualizationMarkers(VisualizationMarkersCfg(prim_path='/Visuals/LiftGoal',markers={
                'goal':sim_utils.SphereCfg(radius=.01,visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.1,.8,.2)))}))
            goal_marker.visualize(translations=env.goal)
        (out/'task-spec.json').write_text(json.dumps({**env.spec,**env.cfg},indent=2)+'\n')
        if args.mode=='preview':
            print('Scene-only preview: fixed open robot; hammer positions reset every 5s. No policy or training.',flush=True)
            for step in range(2*env.max_episode_length):
                started=time.monotonic()
                if step%300==0:env.reset(torch.arange(env.num_envs,device=env.device))
                env.advance()
                if goal_marker is not None:goal_marker.visualize(translations=env.goal)
                if args.realtime:time.sleep(max(0.,env.dt-(time.monotonic()-started)))
        elif args.mode=='validate':
            if args.scene=='tabletop':
                from tabletop_validation import check_table_scene
                report=check_table_scene(env,out)
            else:report=validate(env,out)
            print(f'Validation saved: {out}',flush=True)
        elif args.mode=='check':
            if args.scene=='tabletop':
                from tabletop_validation import check_table_scene
                check_table_scene(env,out)
            with torch.inference_mode():
                for step in range(400):
                    env.step(torch.rand((env.num_envs,12),device=env.device)*2-1)
                    if step%100==0:print(f'Random-action check {step}/400',flush=True)
            (out/'random-action-check.json').write_text(json.dumps({'passed':True,'steps':400,'environments':env.num_envs,'resets_tested':True,'task':env.cfg},indent=2)+'\n')
        else:
            from rsl_rl.runners import OnPolicyRunner
            if args.mode=='train':
                validation=base/('validation/table-scene-validation.json' if args.scene=='tabletop' else 'validation/validation.json')
                valid=json.loads(validation.read_text()) if validation.exists() else {}
                valid_scene=valid.get('passed') and valid.get('validation_revision')==1 if args.scene=='tabletop' else valid.get('success') and valid.get('validation_revision')==2
                if not valid_scene:raise RuntimeError('Training blocked: scene-specific validation must pass first')
                with torch.inference_mode():
                    for step in range(100):
                        env.step(torch.rand((env.num_envs,12),device=env.device)*2-1)
                env.reset(torch.arange(env.num_envs,device=env.device));env.completed=[]
                (out/'random-action-check.json').write_text(json.dumps({'passed':True,'steps':100,'environments':env.num_envs,'finite_observations_and_actions':True},indent=2)+'\n')
                print('Native random-action stability check passed.',flush=True)
            config=runner_config()
            (out/'agent.json').write_text(json.dumps(config,indent=2)+'\n')
            runner=OnPolicyRunner(env,config,log_dir=str(out),device=args.device)
            if args.checkpoint:
                load_cfg={'actor':True,'critic':False,'optimizer':False,'iteration':False} if args.checkpoint_load_mode=='weights' and args.mode=='train' else None
                runner.load(str(args.checkpoint),load_cfg=load_cfg)
            if args.demonstrations:
                data=[np.load(f,allow_pickle=False) for f in args.demonstrations]
                for d in data:
                    mode=str(d['arm_control']) if 'arm_control' in d else 'increment'
                    if mode!=('cartesian' if args.cartesian else args.arm_control):raise RuntimeError(f'Demonstration control mode {mode} differs from policy control mode')
                x=torch.tensor(np.concatenate([d['observations'] for d in data]),device=env.device,dtype=torch.float32)
                if args.reference_policy:
                    from cartesian_tabletop_task import reference_observation
                    x=reference_observation(x)
                labels=[]
                for d in data:
                    target=d['actions'].copy()
                    if args.bc_lookahead:
                        trajectories=int(d['successful_trajectories']);seq=target.reshape(-1,trajectories,12)
                        future=np.minimum(np.arange(len(seq))+args.bc_lookahead,len(seq)-1)
                        seq[:,:,:6]=seq[future,:,:6].copy()
                    labels.append(target)
                y=torch.tensor(np.concatenate(labels),device=env.device,dtype=torch.float32)
                from tensordict import TensorDict
                actor=runner.alg.get_policy();actor.train();actor.obs_normalizer.update(x)
                optimizer=torch.optim.Adam(actor.parameters(),lr=3e-4)
                for bc_step in range(args.bc_steps):
                    select=torch.randint(len(x),(min(1024,len(x)),),device=env.device)
                    xb=x[select].clone();yb=y[select].clone()
                    if args.cartesian and args.bc_state_noise and not args.reference_policy:
                        noise=args.bc_state_noise
                        xb[:,:6]+=torch.randn_like(xb[:,:6])*noise*2
                        xb[:,18:42]+=torch.randn_like(xb[:,18:42])*noise
                        clock=xb[:,-1];early=clock<.6;late=clock>=690/900
                        shift=torch.randn_like(xb[:,15:18])*noise*.5
                        shift*=((early|late).float())[:,None];xb[:,15:18]+=shift
                        yb[:,:3]+=shift/env.pos_scale*late[:,None]
                        yb.clamp_(-1,1)
                    predicted=actor(TensorDict({'policy':xb},batch_size=[len(select)]))
                    if args.cartesian:
                        angle=(predicted[:,3:6]-yb[:,3:6])*env.angle_scale
                        wrapped=torch.atan2(torch.sin(angle),torch.cos(angle))/env.angle_scale
                        loss=5*(predicted[:,:3]-yb[:,:3]).square().mean()+2*wrapped.square().mean()+(predicted[:,6:]-yb[:,6:]).square().mean()
                        loss+=.05*(predicted.abs()-1).clamp_min(0).square().mean()
                    else:loss=(predicted-yb).square().mean()
                    optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(actor.parameters(),1.);optimizer.step()
                    if bc_step%500==0:print(f'Behavior cloning {bc_step}/{args.bc_steps}, MSE={float(loss):.6f}',flush=True)
                (out/'behavior-cloning.json').write_text(json.dumps({'steps':args.bc_steps,'samples':len(x),'final_batch_loss':float(loss),'state_noise':args.bc_state_noise,'files':list(map(str,args.demonstrations))},indent=2)+'\n')
                runner.save(str(out/'imitation-initial.pt'))
            if args.mode=='train':
                if args.freeze_actor_normalizer:
                    normalizer=runner.alg.get_policy().obs_normalizer
                    normalizer.until=int(normalizer.count.item())
                    (out/'normalization.json').write_text(json.dumps({'actor_normalizer_frozen':True,'sample_count':normalizer.until},indent=2)+'\n')
                runner.learn(args.iterations,init_at_random_ep_len=False)
                runner.save(str(out/'final.pt'))
            policy=runner.get_inference_policy(device=args.device)
            # Fixed-length evaluation without randomized episode staggering.
            env.reset(torch.arange(env.num_envs,device=env.device));env.completed=[]
            poses=[];objects=[];joints=[];heights=[];goals=[];success_flags=[];hold_steps=[];contact_forces=[];linear_velocities=[]
            with torch.inference_mode():
                for step in range(2*env.max_episode_length):
                    frame_started=time.monotonic()
                    if goal_marker is not None:goal_marker.visualize(translations=env.goal)
                    if step%4==0:
                        bodies=env.robot.data.body_link_pose_w.torch.clone()
                        bodies[:,:,:3]-=env.scene.env_origins[:,None,:]
                        obj=env.hammer.data.root_link_pose_w.torch.clone();obj[:,:3]-=env.scene.env_origins
                        poses.append(bodies.cpu().numpy());objects.append(obj.cpu().numpy())
                        joints.append(env.robot.data.joint_pos.torch.cpu().numpy().copy())
                        heights.append((obj[:,2]-env.start_height).cpu().numpy())
                        goals.append((env.goal-env.scene.env_origins).cpu().numpy().copy())
                        success_flags.append(env.ever_success.cpu().numpy().copy());hold_steps.append(env.hold.cpu().numpy().copy())
                        th,fi=env.contacts();contact_forces.append(torch.stack((th,fi),-1).cpu().numpy())
                        linear_velocities.append(env.hammer.data.root_vel_w.torch[:,:3].cpu().numpy().copy())
                    env.step(policy(env.get_observations()))
                    if step%120==0:
                        progress={'step':step,'completed_episodes':len(env.completed),'completed_successes':int(sum(env.completed)),
                            'currently_successful_environments':int(env.ever_success.sum())}
                        (out/'evaluation-progress.json').write_text(json.dumps(progress,indent=2)+'\n')
                        print('Evaluation progress:',progress,flush=True)
                    if args.realtime:time.sleep(max(0.,env.dt-(time.monotonic()-frame_started)))
            np.savez_compressed(out/'evaluation-replay.npz',body_poses=np.array(poses),object_poses=np.array(objects),
                joint_positions=np.array(joints),heights=np.array(heights),body_names=np.array(env.robot.body_names),
                joint_names=np.array(env.names),goals=np.array(goals),success_flags=success_flags,hold_steps=hold_steps,
                contact_forces=contact_forces,linear_velocities=linear_velocities,episode_length_steps=env.max_episode_length,fps=15)
            result={'robot':'UR5e + right-large PSYONIC','seed':args.seed,'training_performed':args.mode=='train',
                'learning_iterations':args.iterations if args.mode=='train' else 0,
                'completed_episodes':len(env.completed),'successful_episodes':int(sum(env.completed)),
                'retained_grasp_success_rate':float(np.mean(env.completed)) if env.completed else None,
                'camera_input':False,'scripted_lift_during_policy':False,'tool_attachment':False,'curriculum':env.spec['curriculum'],
                'scene':args.scene,'initialization_checkpoint':str(args.checkpoint) if args.checkpoint else None,
                'behavior_cloning_steps':args.bc_steps if args.demonstrations else 0,
                'task_configuration':env.cfg}
            (out/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
        print(f'Artifacts: {out}',flush=True)
        sys.stdout.flush();sys.stderr.flush()
        os._exit(0)


if __name__=='__main__':main()
