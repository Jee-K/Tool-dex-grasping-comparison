"""Diagnose pickup handoff, train retention, and test gated small rotations."""
import argparse,fcntl,hashlib,json,os,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
from isaaclab.app import add_launcher_args,launch_simulation
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--mode',choices=('evaluate','train'),default='evaluate')
p.add_argument('--task',choices=('retention','grasp-adjustment'),default='retention')
p.add_argument('--adjust-seconds',type=float,default=30.)
p.add_argument('--load-seconds',type=float,default=10.)
p.add_argument('--load-force',type=float,default=1.)
p.add_argument('--load-torque',type=float,default=.02)
p.add_argument('--controller',choices=('preserve','existing','learned'),default='preserve')
p.add_argument('--num-envs',type=int,default=64);p.add_argument('--seed',type=int,default=805)
p.add_argument('--checkpoint',type=Path,default=ROOT/'artifacts/continuous-pose/long-window-v1/full/final.pt')
p.add_argument('--states',type=Path,default=ROOT/'artifacts/secure-grasp/curriculum-mixed-v1.npz')
p.add_argument('--reset-mode',choices=('tabletop','held'),default=None)
p.add_argument('--rotation-degrees',type=float,default=0.)
p.add_argument('--rotation-speed',type=float,default=10.)
p.add_argument('--iterations',type=int,default=1000)
p.add_argument('--reset-head',action='store_true')
p.add_argument('--reset-residual',action='store_true')
p.add_argument('--resume',action='store_true')
p.add_argument('--output',type=Path,required=True);p.add_argument('--realtime',action='store_true')
add_launcher_args(p);a=p.parse_args()
if not 0<=a.rotation_degrees<=90:p.error('Rotation must be between 0 and 90deg')
if a.mode=='train' and a.controller!='learned':p.error('Training requires --controller learned')
if a.task=='grasp-adjustment' and (a.controller=='existing' or a.reset_mode=='held'):p.error('Grasp adjustment requires tabletop starts and preserve/learned control')
if a.adjust_seconds<2 or a.load_seconds<2 or min(a.load_force,a.load_torque)<0:p.error('Adjustment/load duration must be >=2s and loads nonnegative')
import numpy as np,torch
import isaaclab.sim as su
from grip_retention_task import GripRetentionEnv
from cartesian_tabletop_task import reference_observation
from tensordict import TensorDict

def agent_config():
 from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg,RslRlMLPModelCfg,RslRlPpoAlgorithmCfg
 from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version,handle_deprecated_rsl_rl_cfg
 cfg=RslRlOnPolicyRunnerCfg(seed=a.seed,device=a.device,num_steps_per_env=32,init_at_random_ep_len=False,max_iterations=a.iterations,save_interval=50,
   experiment_name='actual_pickup_grip_retention',obs_groups={'actor':['policy'],'critic':['policy']},
   actor=RslRlMLPModelCfg(hidden_dims=[256,128,64],activation='elu',obs_normalization=True,distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=.025)),
   critic=RslRlMLPModelCfg(hidden_dims=[256,128,64],activation='elu',obs_normalization=True),
   algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.,use_clipped_value_loss=True,clip_param=.15,entropy_coef=.001,
      num_learning_epochs=5,num_mini_batches=4,learning_rate=3e-5,schedule='fixed',gamma=.997,lam=.95,desired_kl=.008,max_grad_norm=1.))
 cfg=handle_deprecated_rsl_rl_cfg(cfg,check_rsl_rl_version()).to_dict()
 name='pose_reaching_policy:PoseReachingPolicy' if a.controller=='existing' else 'grip_retention_policy:GripRetentionPolicy'
 if a.task=='grasp-adjustment':name='grip_adjustment_policy:GripAdjustmentPolicy'
 cfg['actor'].update(class_name=name,pickup_checkpoint=str(ROOT/'artifacts/tabletop-grasp/v5-reference-prior/final.pt'),grip_checkpoint=str(ROOT/'artifacts/secure-grasp/overnight-v1/final.pt'))
 return cfg

def save_samples(samples,path):
 if not samples:return
 keys=samples[0].keys();np.savez_compressed(path,**{k:np.concatenate([d[k] for d in samples]) for k in keys})

def main():
 a.output.mkdir(parents=True,exist_ok=True);lock=(a.output/'.run.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if a.mode=='train':
  with np.load(a.states,allow_pickle=False) as data:
   if 'state_origin' not in data or not np.all(data['state_origin']=='actual_pickup'):raise ValueError('Retention training requires actual pickup snapshots')
 source=a.output/'sources';source.mkdir(exist_ok=True)
 names=('grip_adjustment_task.py','grip_adjustment_policy.py','grip_adjustment_math.py','grip_retention_task.py','grip_retention_policy.py','grip_retention_math.py','train_grip_retention.py','continuous_pose_task.py','pose_reaching_policy.py','pose_reaching_math.py','pose_timing.py','native_grasp_task.py','cartesian_tabletop_task.py','secure_regrasp_task.py','secure_grasp_metrics.py')
 for name in names:shutil.copy2(ROOT/'scripts'/name,source/name)
 (a.output/'provenance.json').write_text(json.dumps(dict(command=sys.argv,source_sha256={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names}),indent=2)+'\n')
 cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=4)
 with launch_simulation(cfg,a):
  sim=su.SimulationContext(cfg);reset=a.reset_mode or 'tabletop'
  environment=GripRetentionEnv;extra_args={}
  if a.task=='grasp-adjustment':
   from grip_adjustment_task import GripAdjustmentEnv
   environment=GripAdjustmentEnv;extra_args=dict(adjust_seconds=a.adjust_seconds,load_seconds=a.load_seconds,load_force=a.load_force,load_torque=a.load_torque)
  e=environment(sim,a.num_envs,a.seed,a.states,reset,a.controller,a.rotation_degrees,a.rotation_speed,**extra_args)
  (a.output/'task-spec.json').write_text(json.dumps(e.cfg,indent=2)+'\n')
  from rsl_rl.runners import OnPolicyRunner
  config=agent_config();(a.output/'agent.json').write_text(json.dumps(config,indent=2)+'\n')
  runner=OnPolicyRunner(e,config,log_dir=str(a.output),device=a.device)
  save=runner.save
  def atomic_save(path,infos=None):
   destination=Path(path);pending=destination.with_suffix('.pending.pt');save(str(pending),infos);pending.replace(destination)
  runner.save=atomic_save
  load_cfg=None if a.resume or a.mode=='evaluate' else {'actor':True,'critic':False,'optimizer':False,'iteration':True}
  runner.load(str(a.checkpoint),load_cfg=load_cfg)
  actor=runner.alg.get_policy()
  if a.controller=='learned':actor.distribution.std_param.requires_grad_(False)
  if a.reset_residual:
   from rsl_rl.modules import EmpiricalNormalization
   for layer in actor.mlp.modules():
    if isinstance(layer,torch.nn.Linear):layer.reset_parameters()
   actor.obs_normalizer=EmpiricalNormalization(actor.obs_dim).to(e.device)
  if a.reset_head or a.reset_residual:
   last=[m for m in actor.mlp.modules() if isinstance(m,torch.nn.Linear)][-1];torch.nn.init.zeros_(last.weight);torch.nn.init.zeros_(last.bias)
   with torch.no_grad():actor.distribution.std_param.fill_(.025)
  if a.mode=='train':
   (a.output/'training-state.json').write_text(json.dumps(dict(starting_iteration=runner.current_learning_iteration,target_iteration=runner.current_learning_iteration+a.iterations),indent=2)+'\n')
   runner.learn(a.iterations,init_at_random_ep_len=False);runner.save(str(a.output/'final.pt'))
  policy=runner.get_inference_policy(device=e.device)
  torch.manual_seed(a.seed+100000);np.random.seed(a.seed+100000)
  e.reset_mode='tabletop';e.reset(torch.arange(e.num_envs,device=e.device));e.test_records=[];e.pickup_samples=[];e.secure_samples=[]
  first={};recording={k:[] for k in ('body_poses','object_poses','joint_positions','joint_targets','goals','goal_quaternions','heights','forces','stage','episode_id','hold_failed','translation_slip','rotation_slip')}
  if a.task=='grasp-adjustment':recording.update(external_force=[],external_torque=[])
  with torch.inference_mode():
   for step in range(e.max_episode_length+1):
    started=time.monotonic();obs=e.get_observations()
    if a.controller=='preserve':command=torch.zeros((e.num_envs,12),device=e.device)
    else:command=policy(obs)
    # Protect the original pickup in every comparison. The correction policy
    # is trained only after real pickup states and cannot overwrite pickup.
    pickup=policy.pickup(TensorDict({'policy':reference_observation(obs['policy'][:,:76])},batch_size=[e.num_envs]))
    command=torch.where((e.stage==0)[:,None],pickup,command)
    if step%6==0:
     from secure_grasp_metrics import contact_forces
     body=e.robot.data.body_link_pose_w.torch.clone();body[:,:,:3]-=e.scene.env_origins[:,None,:]
     tool=e.hammer.data.root_link_pose_w.torch.clone();tool[:,:3]-=e.scene.env_origins
     values=dict(body_poses=body,object_poses=tool,joint_positions=e.robot.data.joint_pos.torch,joint_targets=e.target,
        goals=e.goal-e.scene.env_origins,goal_quaternions=e.goal_quat,heights=tool[:,2]-e.start_height,forces=contact_forces(e),
        stage=e.stage,episode_id=e.episode_id,hold_failed=e.hold_failed,translation_slip=e.retention_max_slip,rotation_slip=e.retention_max_angle)
     for name,value in values.items():recording[name].append(value.cpu().numpy().copy())
     if a.task=='grasp-adjustment':
      recording['external_force'].append(e.test_force.cpu().numpy().copy());recording['external_torque'].append(e.test_torque.cpu().numpy().copy())
    e.step(command)
    for r in e.test_records:first.setdefault(r['environment'],r)
    e.test_records=[]
    if step%120==0:
     status=dict(step=step,completed=len(first),pickups=sum(r['pickup'] for r in first.values()),holds=sum(r['hold_passed'] for r in first.values()),rotations=sum(r['rotation_passed'] for r in first.values()),
        current_lifted=int(e.ever_reached[:,0].sum()),currently_holding=int((e.stage==1).sum()))
     status['stage_counts']=torch.bincount(e.stage,minlength=4).cpu().tolist()
     (a.output/'evaluation-progress.json').write_text(json.dumps(status,indent=2)+'\n');print('Retention evaluation',status,flush=True)
    if len(first)==e.num_envs:break
    if a.realtime:time.sleep(max(0.,e.dt-(time.monotonic()-started)))
  records=list(first.values());picked=sum(r['pickup'] for r in records);held=sum(r['hold_passed'] for r in records)
  report=dict(task='pickup -> static hold -> small upright rotations',controller=a.controller,seed=a.seed,episodes=len(records),expected_episodes=e.num_envs,
    pickup_successes=picked,hold_successes=held,conditional_hold_rate=held/picked if picked else 0.,
    rotation_successes=sum(r['rotation_passed'] for r in records),full_sequence_successes=sum(r['success'] for r in records),
    rotation_degrees=a.rotation_degrees,hold_seconds=10.,rotation_speed_degrees_per_s=a.rotation_speed,
    maximum_handoff_target_change_rad=max((r['handoff_target_change_rad'] for r in records),default=0.),
    checkpoint=str(a.output/'final.pt') if a.mode=='train' else str(a.checkpoint),records=records)
  if a.task=='grasp-adjustment':
   report.update(task='pickup -> adjust grasp -> withstand loads -> upright',adjustment_successes=sum(r['adjustment_passed'] for r in records),
                 load_successes=held,hold_seconds=a.load_seconds,adjustment_seconds=a.adjust_seconds,load_force_n=a.load_force,load_torque_nm=a.load_torque)
  (a.output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
  save_samples(e.pickup_samples,a.output/'pickup-states.npz');save_samples(e.secure_samples,a.output/'secure-hold-states.npz')
  np.savez_compressed(a.output/'evaluation-replay.npz',**{k:np.asarray(v) for k,v in recording.items()},body_names=e.robot.body_names,joint_names=e.names,fps=10,episode_length_steps=e.max_episode_length)
  print('RETENTION RESULT',{k:v for k,v in report.items() if k!='records'},flush=True);sys.stdout.flush();os._exit(0)

if __name__=='__main__':main()
