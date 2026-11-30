"""Train/evaluate a state-feedback regrasp policy on real pickup-state curricula."""
import argparse,fcntl,hashlib,json,os,sys,time,shutil
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--num-envs',type=int,default=128);p.add_argument('--seed',type=int,default=72)
p.add_argument('--iterations',type=int,default=300);p.add_argument('--output',type=Path,required=True)
p.add_argument('--states',type=Path,default=Path('artifacts/secure-grasp/regrasp-reactive-3/pickup-states.npz'))
p.add_argument('--checkpoint',type=Path);p.add_argument('--evaluate-only',action='store_true')
p.add_argument('--secure-latch',action='store_true')
add_launcher_args(p);a=p.parse_args()
import numpy as np,torch
import isaaclab.sim as su
from secure_regrasp_task import SecureRegraspEnv
from secure_grasp_metrics import grasp_quality

def main():
 a.output.mkdir(parents=True,exist_ok=True)
 lock=(a.output/'.run.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 (a.output/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
 names=('native_grasp_task.py','cartesian_tabletop_task.py','secure_grasp_metrics.py','secure_regrasp_task.py','secure_grip_servo.py','train_secure_regrasp.py')
 sources={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in names}
 (a.output/'sources').mkdir(exist_ok=True)
 for name in names:shutil.copy2(Path(__file__).parent/name,a.output/'sources'/name)
 (a.output/'source-hashes.json').write_text(json.dumps(sources,indent=2)+'\n')
 cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=4)
 with launch_simulation(cfg,a):
  sim=su.SimulationContext(cfg);e=SecureRegraspEnv(sim,a.num_envs,a.seed,a.states,secure_latch=a.secure_latch)
  (a.output/'task-spec.json').write_text(json.dumps(e.cfg,indent=2)+'\n')
  from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg,RslRlMLPModelCfg,RslRlPpoAlgorithmCfg
  from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version,handle_deprecated_rsl_rl_cfg
  from rsl_rl.runners import OnPolicyRunner
  config=RslRlOnPolicyRunnerCfg(seed=a.seed,device=a.device,init_at_random_ep_len=False,num_steps_per_env=32,max_iterations=a.iterations,save_interval=50,
   experiment_name='ur5e_secure_regrasp',obs_groups={'actor':['policy'],'critic':['policy']},
   actor=RslRlMLPModelCfg(hidden_dims=[128,128,64],activation='elu',obs_normalization=True,distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=.12)),
   critic=RslRlMLPModelCfg(hidden_dims=[128,128,64],activation='elu',obs_normalization=True),
   algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.,use_clipped_value_loss=True,clip_param=.15,entropy_coef=.001,num_learning_epochs=5,num_mini_batches=4,
    learning_rate=1e-4,schedule='adaptive',gamma=.99,lam=.95,desired_kl=.008,max_grad_norm=1.))
  config=handle_deprecated_rsl_rl_cfg(config,check_rsl_rl_version()).to_dict()
  (a.output/'agent.json').write_text(json.dumps(config,indent=2)+'\n')
  runner=OnPolicyRunner(e,config,log_dir=str(a.output),device=a.device)
  original_save=runner.save
  def atomic_save(path,infos=None):
   destination=Path(path);pending=destination.with_suffix('.pending.pt')
   original_save(str(pending),infos);pending.replace(destination)
  runner.save=atomic_save
  if a.checkpoint:runner.load(str(a.checkpoint))
  else:
   actor=runner.alg.get_policy();last=[m for m in actor.mlp.modules() if isinstance(m,torch.nn.Linear)][-1]
   torch.nn.init.zeros_(last.weight);torch.nn.init.zeros_(last.bias)
  if not a.evaluate_only:
   runner.learn(a.iterations,init_at_random_ep_len=False);runner.save(str(a.output/'final.pt'))
  policy=runner.get_inference_policy(device=a.device)
  ids=torch.arange(e.num_envs,device=e.device);e.reset(ids);e.secure_completed=[];e.four_completed=[];e.completed=[]
  samples={k:[] for k in ('object_poses','joint_positions','goals','heights','forces','finger_count','secure','wrap')}
  with torch.inference_mode():
   for step in range(2*e.max_episode_length):
    if step%4==0:
     q=grasp_quality(e);obj=e.hammer.data.root_link_pose_w.torch.clone();obj[:,:3]-=e.scene.env_origins
     values=dict(object_poses=obj,joint_positions=e.robot.data.joint_pos.torch,goals=e.goal-e.scene.env_origins,heights=obj[:,2]-e.start_height,
      forces=q['forces'],finger_count=q['finger_count'],secure=q['secure'],wrap=q['wrap'])
     for k,v in values.items():samples[k].append(v.cpu().numpy().copy())
    e.step(policy(e.get_observations()))
    if step%120==0:print('Curriculum evaluation',step,'secure successes',sum(e.secure_completed),'episodes',len(e.secure_completed),flush=True)
  report=dict(curriculum_only=True,end_to_end_tabletop_result=False,seed=a.seed,training_iterations=0 if a.evaluate_only else a.iterations,
   episodes=len(e.secure_completed),secure_successes=int(sum(e.secure_completed)),secure_rate=float(np.mean(e.secure_completed)),
   all_four_successes=int(sum(e.four_completed)),all_four_rate=float(np.mean(e.four_completed)),
   states=str(a.states),state_count=e.state_count,checkpoint=str(a.checkpoint or a.output/'final.pt'),task=e.cfg)
  (a.output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
  np.savez_compressed(a.output/'evaluation-replay.npz',**{k:np.asarray(v) for k,v in samples.items()},joint_names=e.names,fps=15)
  print('RESULT',json.dumps(report),flush=True);sys.stdout.flush();os._exit(0)
if __name__=='__main__':main()
