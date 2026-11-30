"""Train or benchmark a goal-conditioned hammer pose-reaching controller."""
import argparse,fcntl,hashlib,json,os,shutil,sys,time
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--mode',choices=('train','evaluate'),default='train')
p.add_argument('--num-envs',type=int,default=128);p.add_argument('--seed',type=int,default=119)
p.add_argument('--iterations',type=int,default=400);p.add_argument('--output',type=Path,required=True)
p.add_argument('--checkpoint',type=Path)
p.add_argument('--checkpoint-load-mode',choices=('resume','actor'),default='resume',help='Actor transfer keeps the policy and iteration label, with fresh critic/optimizer.')
p.add_argument('--pickup-checkpoint',type=Path,default=ROOT/'artifacts/tabletop-grasp/v5-reference-prior/final.pt')
p.add_argument('--grip-checkpoint',type=Path,default=ROOT/'artifacts/secure-grasp/overnight-v1/final.pt')
p.add_argument('--states',type=Path,default=ROOT/'artifacts/secure-grasp/curriculum-mixed-v1.npz')
p.add_argument('--reset-mode',choices=('mixed','held','tabletop'),default='mixed')
p.add_argument('--eval-reset-mode',choices=('held','tabletop'),default='tabletop')
p.add_argument('--upright-degrees',type=float,default=90.)
p.add_argument('--swing-degrees',type=float,default=25.)
p.add_argument('--loads',action=argparse.BooleanOptionalAction,default=True)
p.add_argument('--realtime',action='store_true')
p.add_argument('--overhand-start',action=argparse.BooleanOptionalAction,default=True)
p.add_argument('--timing-profile',choices=('long','legacy'),default='long')
p.add_argument('--gamma',type=float,default=.997)
p.add_argument('--skip-evaluation',action='store_true',help='Save after training without the automatic long rollout (smoke checks only).')
add_launcher_args(p);a=p.parse_args()
if not 0<a.upright_degrees<=90 or not 0<a.swing_degrees<=45:p.error('Invalid reorientation/swing angle')
import numpy as np,torch
import isaaclab.sim as su
from continuous_pose_task import ContinuousPoseEnv,STAGES
from cartesian_tabletop_task import qrot

def config():
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg,RslRlMLPModelCfg,RslRlPpoAlgorithmCfg
    from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version,handle_deprecated_rsl_rl_cfg
    cfg=RslRlOnPolicyRunnerCfg(seed=a.seed,device=a.device,num_steps_per_env=32,init_at_random_ep_len=False,max_iterations=a.iterations,save_interval=50,
      experiment_name='ur5e_hammer_continuous_pose',obs_groups={'actor':['policy'],'critic':['policy']},
      actor=RslRlMLPModelCfg(hidden_dims=[256,128,64],activation='elu',obs_normalization=True,
          distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=.025)),
      critic=RslRlMLPModelCfg(hidden_dims=[256,128,64],activation='elu',obs_normalization=True),
      algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.,use_clipped_value_loss=True,clip_param=.15,entropy_coef=.001,
          num_learning_epochs=5,num_mini_batches=4,learning_rate=1e-4,schedule='adaptive',gamma=a.gamma,lam=.95,desired_kl=.008,max_grad_norm=1.))
    cfg=handle_deprecated_rsl_rl_cfg(cfg,check_rsl_rl_version()).to_dict()
    cfg['actor'].update(class_name='pose_reaching_policy:PoseReachingPolicy',pickup_checkpoint=str(a.pickup_checkpoint.resolve()),grip_checkpoint=str(a.grip_checkpoint.resolve()))
    return cfg

def main():
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'.run.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    names=('train_continuous_pose.py','continuous_pose_task.py','pose_reaching_policy.py','pose_reaching_math.py',
           'native_grasp_task.py','cartesian_tabletop_task.py','secure_regrasp_task.py','secure_grip_servo.py','secure_grasp_metrics.py','pose_timing.py')
    source=a.output/'sources';source.mkdir(exist_ok=True)
    for name in names:shutil.copy2(ROOT/'scripts'/name,source/name)
    hashes={name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in names}
    (a.output/'provenance.json').write_text(json.dumps(dict(command=sys.argv,source_sha256=hashes),indent=2)+'\n')
    cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=4)
    with launch_simulation(cfg,a):
        sim=su.SimulationContext(cfg)
        env=ContinuousPoseEnv(sim,a.num_envs,a.seed,a.states,a.reset_mode,a.upright_degrees,a.swing_degrees,a.loads,a.overhand_start,a.timing_profile)
        if a.overhand_start and env.is_tabletop.any():
            wrist=env.robot.data.body_link_pose_w.torch[:,env.wrist_id]
            axis=torch.zeros((env.num_envs,3),device=env.device);axis[:,1]=1
            normal=qrot(wrist[:,3:],axis);selected=env.is_tabletop
            if not bool((normal[selected,2]<-.7).all()):raise RuntimeError('Overhand reset did not produce a downward palm normal')
            (a.output/'overhand-reset-validation.json').write_text(json.dumps(dict(
                passed=True,tabletop_starts=int(selected.sum()),palm_normal_world=normal[selected].cpu().tolist(),
                positions_world=(wrist[selected,:3]-env.scene.env_origins[selected]).cpu().tolist()),indent=2)+'\n')
        (a.output/'task-spec.json').write_text(json.dumps(env.cfg,indent=2)+'\n')
        from rsl_rl.runners import OnPolicyRunner
        agent=config();(a.output/'agent.json').write_text(json.dumps(agent,indent=2)+'\n')
        runner=OnPolicyRunner(env,agent,log_dir=str(a.output),device=a.device)
        save=runner.save
        def atomic_save(path,infos=None):
            destination=Path(path);pending=destination.with_suffix('.pending.pt')
            save(str(pending),infos);pending.replace(destination)
        runner.save=atomic_save
        if a.checkpoint:
            load_cfg={'actor':True,'critic':False,'optimizer':False,'iteration':True} if a.mode=='train' and a.checkpoint_load_mode=='actor' else None
            runner.load(str(a.checkpoint),load_cfg=load_cfg)
        if a.mode=='train':
            runner.learn(a.iterations,init_at_random_ep_len=False);runner.save(str(a.output/'final.pt'))
        elif not a.checkpoint:runner.save(str(a.output/'bootstrap.pt'))
        if a.skip_evaluation:
            print('Training saved; evaluation skipped by explicit option.',flush=True);sys.stdout.flush();os._exit(0)
        policy=runner.get_inference_policy(device=env.device)
        torch.manual_seed(a.seed+100000);np.random.seed(a.seed+100000)
        env.reset_mode=a.eval_reset_mode;env.reset(torch.arange(env.num_envs,device=env.device));env.completed_pose=[]
        first={};samples={k:[] for k in ('body_poses','object_poses','joint_positions','goals','goal_quaternions','heights','forces','stage','success_flags','tracking_position_error','tracking_angle_error','episode_id','recovery_mode','pickup_motion_steps')}
        markers=None
        if sim.has_active_visualizers():
            sim.set_camera_view([1.15,-1.2,1.05],[.35,0.,.4])
            from isaaclab.markers import VisualizationMarkers,VisualizationMarkersCfg
            markers=VisualizationMarkers(VisualizationMarkersCfg(prim_path='/Visuals/PoseGoal',markers={
              'goal':su.SphereCfg(radius=.008,visual_material=su.PreviewSurfaceCfg(diffuse_color=(.1,.8,.2)))}))
        with torch.inference_mode():
            for step in range(env.max_episode_length+1):
                started=time.monotonic()
                if markers is not None:markers.visualize(translations=env.goal)
                if step%4==0:
                    body=env.robot.data.body_link_pose_w.torch.clone();body[:,:,:3]-=env.scene.env_origins[:,None,:]
                    obj=env.hammer.data.root_link_pose_w.torch.clone();obj[:,:3]-=env.scene.env_origins
                    poserr,angerr=env.pose_errors()
                    from secure_grasp_metrics import contact_forces
                    values=dict(body_poses=body,object_poses=obj,joint_positions=env.robot.data.joint_pos.torch,
                        goals=env.goal-env.scene.env_origins,goal_quaternions=env.goal_quat,heights=obj[:,2]-env.start_height,
                        forces=contact_forces(env),stage=env.stage,success_flags=env.reached[:,3],tracking_position_error=poserr,tracking_angle_error=angerr,
                        episode_id=env.episode_id,recovery_mode=env.recovery_mode,pickup_motion_steps=env.pickup_ticks)
                    for name,value in values.items():samples[name].append(value.cpu().numpy().copy())
                env.step(policy(env.get_observations()))
                for record in env.completed_pose:
                    first.setdefault(record['environment'],record)
                env.completed_pose=[]
                if step%120==0:
                    status=dict(step=step,completed_episodes=len(first),stage_counts=torch.bincount(env.stage,minlength=4).cpu().tolist(),
                        successes=sum(r['success'] for r in first.values()))
                    (a.output/'evaluation-progress.json').write_text(json.dumps(status,indent=2)+'\n');print('Pose evaluation',status,flush=True)
                if len(first)==env.num_envs:break
                if a.realtime:time.sleep(max(0.,env.dt-(time.monotonic()-started)))
        records=list(first.values())
        stage_counts={stage:sum(r['reached'][i] for r in records) for i,stage in enumerate(STAGES)}
        report=dict(task='continuous hammer pose reaching',seed=a.seed,mode=a.mode,learning_iterations=a.iterations if a.mode=='train' else 0,
            reset_mode=a.eval_reset_mode,full_tabletop=a.eval_reset_mode=='tabletop',upright_degrees=a.upright_degrees,swing_degrees=a.swing_degrees,
            external_loads=a.loads,completed_episodes=len(records),expected_episodes=env.num_envs,stage_successes=stage_counts,
            full_sequence_successes=sum(r['success'] for r in records),dropped=sum(r['dropped'] for r in records),
            recovery_attempts=sum(r.get('recovery_attempts',0) for r in records),recovery_successes=sum(r.get('recovery_successes',0) for r in records),
            timing_profile=a.timing_profile,timing=env.timing.config(),
            checkpoint=str(a.output/'final.pt') if a.mode=='train' else str(a.checkpoint or a.output/'bootstrap.pt'),
            initialization_checkpoint=str(a.checkpoint) if a.checkpoint else None,
            finger_count_objective=False,grasp_latch=False,object_attachment=False,controlled_air_swing=True,workpiece_impact_tested=False,records=records)
        (a.output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
        np.savez_compressed(a.output/'evaluation-replay.npz',**{k:np.asarray(v) for k,v in samples.items()},body_names=env.robot.body_names,joint_names=env.names,fps=15,episode_length_steps=env.max_episode_length)
        print('POSE RESULT',{k:v for k,v in report.items() if k!='records'},flush=True);sys.stdout.flush();os._exit(0)

if __name__=='__main__':main()
