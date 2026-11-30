"""Full tabletop pickup -> reactive regrasp -> external disturbance evaluation.

Every episode begins with the original raised arm and hammer on the table.
Saved held states are never used in this evaluation.
"""
import argparse,json,os,sys,time
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--num-envs',type=int,default=128);p.add_argument('--seed',type=int,default=805)
p.add_argument('--controller',choices=('prior','learned'),default='prior')
p.add_argument('--checkpoint',type=Path);p.add_argument('--output',type=Path,required=True)
p.add_argument('--disturbance',action=argparse.BooleanOptionalAction,default=True)
p.add_argument('--secure-latch',action='store_true',help='Apply explicit contact-reflex stabilization around the learned controller.')
p.add_argument('--realtime',action='store_true',help='Pace live visual playback at the control rate.')
add_launcher_args(p);a=p.parse_args()
if a.controller=='learned' and a.checkpoint is None:p.error('Learned regrasp requires --checkpoint')
import numpy as np,torch
import isaaclab.sim as su
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from cartesian_tabletop_task import CartesianTabletopEnv,reference_observation,qrot,qconj,qmul
from secure_regrasp_task import reactive_observation,reactive_command
from secure_grasp_metrics import grasp_quality,CONTACT_NAMES
from secure_grip_servo import SecureGripServo
ROOT=Path(__file__).resolve().parents[1]

def make_actor(obs,dimensions,checkpoint,device):
 model=MLPModel(obs,{'actor':['policy']},'actor',12,hidden_dims=dimensions,activation='elu',obs_normalization=True,
   distribution_cfg={'class_name':'GaussianDistribution','init_std':.12}).to(device)
 model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=False)['actor_state_dict']);model.eval()
 return model

def main():
 a.output.mkdir(parents=True,exist_ok=True)
 cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=4)
 with launch_simulation(cfg,a):
  sim=su.SimulationContext(cfg);e=CartesianTabletopEnv(sim,a.num_envs,a.seed,goal_xy_range=.03,goal_height_range=(.10,.14),hammer_yaw_range=180,full_hand_contacts=True)
  e.max_episode_length=1800;e.reset(torch.arange(e.num_envs,device=e.device))
  e.cfg.update(episode_length_s=26.,pickup_stage_s=15.,regrasp_stage_s=6.,disturbance_stage_s=5.)
  if sim.has_active_visualizers():sim.set_camera_view([1.15,-1.2,1.05],[.35,0.,.4])
  # A failed trial stays failed; do not silently respawn a new hammer/goal.
  e._augment_step=lambda actions,reward,done,extra:(reward,torch.zeros_like(done),extra)
  prior=make_actor(e.get_observations(),[256,128,64],ROOT/'artifacts/tabletop-grasp/v5-reference-prior/final.pt',e.device)
  last=torch.zeros((e.num_envs,12),device=e.device);anchor=torch.zeros((e.num_envs,6),device=e.device)
  active=torch.zeros(e.num_envs,device=e.device,dtype=torch.bool)
  learner=make_actor(reactive_observation(e,last),[128,128,64],a.checkpoint,e.device) if a.controller=='learned' else None
  servo=SecureGripServo(e) if a.secure_latch else None
  secure_hold=torch.zeros(e.num_envs,device=e.device,dtype=torch.long);peak=secure_hold.clone();peak4=secure_hold.clone();hold4=secure_hold.clone()
  picked=torch.zeros_like(active);allfour=torch.zeros_like(active);wrap_hold=secure_hold.clone();wrap_peak=secure_hold.clone()
  data={k:[] for k in ('body_poses','object_poses','joint_positions','goals','heights','forces','finger_count','secure','wrap','all_four_secure','hold_steps','success_flags','linear_velocities')}
  pre=None;before_push=None;before_push_pos=None;before_push_q=None;slip=None;angle=None
  before_push_secure=None;max_post_slip=torch.zeros(e.num_envs,device=e.device);max_post_angle=max_post_slip.clone()
  with torch.inference_mode():
   for step in range(1560):
    started=time.monotonic()
    obs=e.get_observations();obs['policy'][:,-1]=min(step/900,1.)
    command=prior(TensorDict({'policy':reference_observation(obs['policy'])},batch_size=[e.num_envs]))
    quality=grasp_quality(e)
    if step==900:
     pre={k:v.cpu().tolist() for k,v in quality.items()}
     active=quality['lifted']&(quality['forces'][:,0]>.15)&(quality['forces'][:,1:5].sum(-1)>.15)
     anchor[:]=e.target[:,e.motor_ids[6:]]
    if step>=900 and learner is not None:
     correction=learner(reactive_observation(e,last));command=torch.where(active[:,None],reactive_command(e,correction,anchor),command)
     last=torch.where(active[:,None],correction,last)
    if step>=900 and servo is not None:command=servo(command)
    composer=e.hammer.permanent_wrench_composer;composer.reset()
    if a.disturbance and (1260<=step<1275 or 1380<=step<1395):
     forces=torch.zeros((e.num_envs,1,3),device=e.device);torques=torch.zeros_like(forces)
     ids=torch.arange(e.num_envs,device=e.device);axes=(ids%2);sign=torch.where(ids%4<2,1.,-1.)
     if step>=1380:sign=-sign
     forces[ids,0,axes]=2.*sign;torques[:,0,2]=.03*sign
     composer.add_forces_and_torques(forces,torques,is_global=True)
    if step==1260:
     before_push={k:v.cpu().tolist() for k,v in quality.items()}
     wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id];tool=e.hammer.data.root_link_pose_w.torch
     before_push_pos=qrot(qconj(wrist[:,3:]),tool[:,:3]-wrist[:,:3]);before_push_q=qmul(qconj(wrist[:,3:]),tool[:,3:])
     before_push_secure=(peak>=60).clone()
    e.step(command);quality=grasp_quality(e)
    picked|=e.ever_success
    secure_hold=torch.where(quality['secure'],secure_hold+1,0);peak=torch.maximum(peak,secure_hold)
    hold4=torch.where(quality['all_four_secure'],hold4+1,0);peak4=torch.maximum(peak4,hold4)
    wh=quality['wrap']&quality['lifted'];wrap_hold=torch.where(wh,wrap_hold+1,0);wrap_peak=torch.maximum(wrap_peak,wrap_hold)
    if step>=1260:
     wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id];tool=e.hammer.data.root_link_pose_w.torch
     pos=qrot(qconj(wrist[:,3:]),tool[:,:3]-wrist[:,:3]);q=qmul(qconj(wrist[:,3:]),tool[:,3:])
     slip=(pos-before_push_pos).norm(dim=-1);angle=2*torch.acos((q*before_push_q).sum(-1).abs().clamp(max=1.))
     max_post_slip=torch.maximum(max_post_slip,slip);max_post_angle=torch.maximum(max_post_angle,angle)
    if step%4==0:
     b=e.robot.data.body_link_pose_w.torch.clone();b[:,:,:3]-=e.scene.env_origins[:,None,:]
     o=e.hammer.data.root_link_pose_w.torch.clone();o[:,:3]-=e.scene.env_origins
     values=dict(body_poses=b,object_poses=o,joint_positions=e.robot.data.joint_pos.torch,goals=e.goal-e.scene.env_origins,
      heights=o[:,2]-e.start_height,forces=quality['forces'],finger_count=quality['finger_count'],secure=quality['secure'],wrap=quality['wrap'],
      all_four_secure=quality['all_four_secure'],hold_steps=secure_hold,success_flags=peak>=60,linear_velocities=e.hammer.data.root_vel_w.torch[:,:3])
     for k,v in values.items():data[k].append(v.cpu().numpy().copy())
    if step%120==0:print('Full-chain evaluation',step,'pickup',int(picked.sum()),'secure',int((peak>=60).sum()),'four fingers',int((peak4>=60).sum()),flush=True)
    if a.realtime:time.sleep(max(0.,e.dt-(time.monotonic()-started)))
  final=grasp_quality(e)
  survived=before_push_secure&final['secure']&(max_post_slip<.01)&(max_post_angle<np.deg2rad(15))
  report=dict(end_to_end_tabletop=True,curriculum_starts=False,controller=a.controller,seed=a.seed,episodes=e.num_envs,
   pickup_successes=int(picked.sum()),secure_successes=int((peak>=60).sum()),all_four_secure_successes=int((peak4>=60).sum()),
   wrap_successes=int((wrap_peak>=60).sum()),final_lifted=int(final['lifted'].sum()),final_secure=int(final['secure'].sum()),
   secure_before_disturbance=int(before_push_secure.sum()),disturbance_survivors=int(survived.sum()),
   disturbance=dict(enabled=a.disturbance,force_n=2.,torque_nm=.03,pulses=2,pulse_seconds=.25,
    allowed_max_translation_slip_m=.01,allowed_max_rotation_slip_degrees=15),
   max_post_push_translation_m=max_post_slip.cpu().tolist(),max_post_push_rotation_degrees=torch.rad2deg(max_post_angle).cpu().tolist(),
   pre_regrasp=pre,pre_disturbance=before_push,final={k:v.cpu().tolist() for k,v in final.items()},
   secure_hold_seconds=(peak/60).cpu().tolist(),all_four_hold_seconds=(peak4/60).cpu().tolist(),
   checkpoint=str(a.checkpoint) if a.checkpoint else None,contact_names=CONTACT_NAMES,
   camera_input=False,tool_attachment=False,expert_regrasp_during_evaluation=False,contact_reflex_servo=a.secure_latch,
   task_configuration=e.cfg)
  (a.output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
  np.savez_compressed(a.output/'evaluation-replay.npz',**{k:np.asarray(v) for k,v in data.items()},body_names=e.robot.body_names,joint_names=e.names,fps=15,episode_length_steps=1560)
  print('RESULT',{k:v for k,v in report.items() if not isinstance(v,(dict,list,tuple))},flush=True);sys.stdout.flush();os._exit(0)
if __name__=='__main__':main()
