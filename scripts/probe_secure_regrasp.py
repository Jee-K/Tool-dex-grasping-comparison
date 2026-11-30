"""Physical diagnostic: frozen pickup policy, then measured regrasp candidates.

Regrasp commands here are diagnostic/expert commands, not learned-policy scores.
Only the optional disturbance test applies an external wrench to the hammer.
"""
import argparse,json,os,sys
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--num-envs',type=int,default=128);p.add_argument('--seed',type=int,default=321)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--mode',choices=('baseline','close','grid','geometry'),default='grid')
p.add_argument('--geometry',type=Path,default=Path('artifacts/secure-grasp/geometry-4.json'))
p.add_argument('--randomize',action='store_true');p.add_argument('--disturbance',action='store_true')
p.add_argument('--reset-recording',type=Path);p.add_argument('--reset-env',type=int,default=111)
p.add_argument('--freeze-wrap',action='store_true');p.add_argument('--goal-feedback',action='store_true')
p.add_argument('--fill-fingers',action='store_true')
p.add_argument('--pickup-states',type=Path);p.add_argument('--state-env',type=int,default=111)
add_launcher_args(p);a=p.parse_args()
import numpy as np,torch
import isaaclab.sim as su
from rsl_rl.models import MLPModel
from cartesian_tabletop_task import CartesianTabletopEnv,reference_observation,qmul,qconj,qrot,qeuler
from secure_grasp_metrics import grasp_quality,CONTACT_NAMES
from tensordict import TensorDict

ROOT=Path(__file__).resolve().parents[1]
def main():
 a.output.mkdir(parents=True,exist_ok=True)
 cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=4)
 with launch_simulation(cfg,a):
  sim=su.SimulationContext(cfg)
  e=CartesianTabletopEnv(sim,a.num_envs,a.seed,goal_xy_range=.03 if a.randomize else 0.,goal_height_range=(.10,.14) if a.randomize else (.12,.12),hammer_yaw_range=180,full_hand_contacts=True)
  e.max_episode_length=2100;ids=torch.arange(e.num_envs,device=e.device);e.reset(ids,randomize=a.randomize)
  if a.reset_recording:
   with np.load(a.reset_recording,allow_pickle=False) as replay:
    po=torch.tensor(replay['object_poses'][0,a.reset_env],device=e.device).expand(e.num_envs,-1).clone()
    po[:,:3]+=e.scene.env_origins
    e.hammer.write_root_pose_to_sim_index(root_pose=po,env_ids=ids)
    e.hammer.write_root_velocity_to_sim_index(root_velocity=torch.zeros((e.num_envs,6),device=e.device),env_ids=ids)
    e.goal[:]=torch.tensor(replay['goals'][0,a.reset_env],device=e.device)+e.scene.env_origins
    e.scene.update(0.);e._set_frames(ids)
  if a.pickup_states:
   with np.load(a.pickup_states,allow_pickle=False) as state:
    i=a.state_env
    target=torch.tensor(state['joint_targets'][i],device=e.device).expand(e.num_envs,-1).clone();e.target[:]=target
    e.robot.write_joint_state_to_sim_index(position=torch.tensor(state['joint_positions'][i],device=e.device).expand(e.num_envs,-1).clone(),velocity=torch.tensor(state['joint_velocities'][i],device=e.device).expand(e.num_envs,-1).clone(),env_ids=ids)
    e.robot.set_joint_position_target_index(target=target)
    po=torch.tensor(state['object_poses'][i],device=e.device).expand(e.num_envs,-1).clone();po[:,:3]+=e.scene.env_origins
    e.hammer.write_root_pose_to_sim_index(root_pose=po,env_ids=ids)
    e.hammer.write_root_velocity_to_sim_index(root_velocity=torch.tensor(state['object_velocities'][i],device=e.device).expand(e.num_envs,-1).clone(),env_ids=ids)
    e.goal[:]=torch.tensor(state['goals'][i],device=e.device)+e.scene.env_origins
    e.scene.reset(ids);e.sim.forward();e.scene.update(0.);e._set_frames(ids)
  actor=MLPModel(e.get_observations(),{'actor':['policy']},'actor',12,hidden_dims=[256,128,64],activation='elu',obs_normalization=True,distribution_cfg={'class_name':'GaussianDistribution','init_std':.02}).to(e.device)
  checkpoint=ROOT/'artifacts/tabletop-grasp/v5-reference-prior/final.pt'
  actor.load_state_dict(torch.load(checkpoint,map_location=e.device,weights_only=False)['actor_state_dict']);actor.eval()
  g=json.loads(a.geometry.read_text());gq=qeuler(torch.tensor(g['euler_xyz'],device=e.device).expand(e.num_envs,-1))
  offset=torch.tensor(g['tool_in_hand_m'],device=e.device).expand(e.num_envs,-1)
  hand_ids=e.motor_ids[6:];lo=e.lower[hand_ids];hi=e.upper[hand_ids]
  hand=torch.tensor(g['hand_targets_rad'],device=e.device).expand(e.num_envs,-1).clone()
  # Independent closure preload grid. Candidate zero is a baseline control.
  grid=[(s,preload,release) for s in (0.,.25,.5,.75,1.) for preload in (0.,.10,.22,.35) for release in (0.,.15,.3)]
  pars=torch.tensor([grid[i%len(grid)] for i in range(e.num_envs)],device=e.device)
  if a.mode=='geometry':pars[:,0]=1
  if a.mode=='close':pars[:,0]=0
  if a.mode=='baseline':pars[:]=0
  hand[:,:4]+=pars[:,1,None];hand[:,4]+=pars[:,1]*.5
  norm=lambda h:(2*(h-lo)/(hi-lo)-1).clamp(-1,1)
  samples={k:[] for k in ('body_poses','object_poses','joint_positions','goals','heights','forces','finger_count','wrap','secure','all_four_secure','hold_steps','success_flags','linear_velocities')}
  wrap_hold=torch.zeros(e.num_envs,device=e.device,dtype=torch.long);peak_wrap=wrap_hold.clone();peak_secure=wrap_hold.clone();secure_hold=wrap_hold.clone()
  baseline=None;before=None
  locked=torch.zeros(e.num_envs,device=e.device,dtype=torch.bool);locked_command=torch.zeros((e.num_envs,12),device=e.device)
  with torch.inference_mode():
   for step in range(900 if a.pickup_states else 0,1800):
    obs=e.get_observations();obs['policy'][:,-1]=min(step/900,1.)
    prior=actor(TensorDict({'policy':reference_observation(obs['policy'])},batch_size=[e.num_envs]))
    command=prior.clone()
    if step==900:
     quality=grasp_quality(e);baseline={k:v.cpu().tolist() for k,v in quality.items()}
     before=e.hammer.data.root_link_pose_w.torch.clone()
     np.savez_compressed(a.output/'pickup-states.npz',joint_positions=e.robot.data.joint_pos.torch.cpu().numpy(),
      joint_velocities=e.robot.data.joint_vel.torch.cpu().numpy(),joint_targets=e.target.cpu().numpy(),
      object_poses=(torch.cat((before[:,:3]-e.scene.env_origins,before[:,3:]),-1)).cpu().numpy(),
      object_velocities=e.hammer.data.root_vel_w.torch.cpu().numpy(),goals=(e.goal-e.scene.env_origins).cpu().numpy(),
      lifted=quality['lifted'].cpu().numpy(),forces=quality['forces'].cpu().numpy())
     startpos,startq=e.wrist_local();startpos=startpos.clone();startq=startq.clone()
     start_hand=e.target[:,hand_ids].clone()
     # Keep orientation changes small early; no object state is overwritten.
     from scipy.spatial.transform import Rotation
     sample=json.loads((ROOT/'artifacts/tabletop-grasp/validation/table-scene-validation.json').read_text())['sample_tool_poses_xyzw'][0]
     rt=Rotation.from_quat(sample[3:]).as_matrix();yaw=np.arctan2(rt[1,0],rt[0,0]);rt=Rotation.from_euler('z',np.pi/2-yaw).as_matrix()@rt
     canonical=torch.tensor(Rotation.from_matrix(rt).as_quat(),device=e.device,dtype=torch.float32).expand(e.num_envs,-1)
     current=qmul(qconj(e.frame_q),before[:,3:])
     goalq=qmul(qconj(e.Hq),qmul(qmul(current,qconj(canonical)),qmul(e.Hq,gq)))
     goalq=torch.where((goalq*startq).sum(-1,keepdim=True)<0,-goalq,goalq)
     tool=e.to_frame(before[:,:3]);targetpos=tool-qrot(qmul(e.Hq,goalq),offset)
    if step>=900 and a.mode!='baseline':
     t=min(1.,(step-960)/420);t=max(0.,t);scale=pars[:,0:1]*t
     q=(1-scale)*startq+scale*goalq;q=q/q.norm(dim=-1,keepdim=True)
     pos=startpos+scale*(targetpos-startpos)
     h=start_hand+min(1.,(step-900)/180)*(hand-start_hand)
     # Brief thumb unloading permits rolling, while the four fingers close.
     h[:,4]-=pars[:,2]*max(0.,1-abs(step-1150)/200)
     command=e.encode_pose(pos,q,norm(h))
     command[0]=prior[0]
     if a.freeze_wrap:
      quality=grasp_quality(e);acquire=quality['wrap']&quality['lifted']&~locked
      locked_command[acquire]=command[acquire];locked|=acquire
      if a.fill_fingers:
       missing=quality['forces'][:,1:5]<.5
       locked_command[:,6:10]+=.002*missing.float()*locked[:,None]
       locked_command[:,6:10].clamp_(-1,1)
      command=torch.where(locked[:,None],locked_command,command)
     if a.goal_feedback:
      quality=grasp_quality(e);held=quality['lifted']&(quality['forces'][:,0]>.15)&(quality['forces'][:,1:5].sum(-1)>.15)
      delta=qrot(qconj(e.frame_q),e.goal-e.hammer.data.root_link_pose_w.torch[:,:3])
      wrist=e.wrist_local()[0]
      command[:,:3]=torch.where(held[:,None],(wrist+delta.clamp(-.025,.025)-e.pos_center)/e.pos_scale,command[:,:3])
    if a.disturbance:
     composer=e.hammer.permanent_wrench_composer;composer.reset()
     if 1500<=step<1515 or 1590<=step<1605:
      f=torch.zeros((e.num_envs,1,3),device=e.device);tau=torch.zeros_like(f)
      f[:,:,0]=2. if step<1515 else -2.;tau[:,:,2]=.03
      composer.add_forces_and_torques(f,tau,is_global=True)
    e.step(command)
    quality=grasp_quality(e)
    wrap=quality['wrap']&quality['lifted'];wrap_hold=torch.where(wrap,wrap_hold+1,0);peak_wrap=torch.maximum(peak_wrap,wrap_hold)
    secure_hold=torch.where(quality['secure'],secure_hold+1,0);peak_secure=torch.maximum(peak_secure,secure_hold)
    if step%4==0:
     body=e.robot.data.body_link_pose_w.torch.clone();body[:,:,:3]-=e.scene.env_origins[:,None,:]
     obj=e.hammer.data.root_link_pose_w.torch.clone();obj[:,:3]-=e.scene.env_origins
     values=dict(body_poses=body,object_poses=obj,joint_positions=e.robot.data.joint_pos.torch,goals=e.goal-e.scene.env_origins,
      heights=obj[:,2]-e.start_height,forces=quality['forces'],finger_count=quality['finger_count'],wrap=quality['wrap'],secure=quality['secure'],
      all_four_secure=quality['all_four_secure'],hold_steps=e.hold,success_flags=e.ever_success,linear_velocities=e.hammer.data.root_vel_w.torch[:,:3])
     for k,v in values.items():samples[k].append(v.cpu().numpy().copy())
    if step%120==0:print(json.dumps(dict(step=step,lifted=int(quality['lifted'].sum()),wrap=int(wrap.sum()),secure=int(quality['secure'].sum()),peak_wrap_s=float(peak_wrap.max())/60)),flush=True)
  final=grasp_quality(e)
  score=peak_secure.float()*10+peak_wrap.float()+final['finger_count'].float()
  best=int(score.argmax())
  report=dict(diagnostic_only=True,mode=a.mode,seed=a.seed,randomized=a.randomize,checkpoint=str(checkpoint),episodes=e.num_envs,
   baseline_at_15s=baseline,final={k:v.cpu().tolist() for k,v in final.items()},candidate_parameters=pars.cpu().tolist(),
   wrap_hold_seconds=(peak_wrap/60).cpu().tolist(),secure_hold_seconds=(peak_secure/60).cpu().tolist(),
   secure_successes=int((peak_secure>=60).sum()),wrap_successes=int((peak_wrap>=60).sum()),best_candidate=best,
   freeze_on_wrap=a.freeze_wrap,goal_feedback=a.goal_feedback,locked_candidates=locked.cpu().tolist(),
   fill_missing_fingers=a.fill_fingers,starts_from_pickup_state=bool(a.pickup_states),
   disturbance=dict(enabled=a.disturbance,force_n=2.,torque_nm=.03,pulse_seconds=.25),contact_names=CONTACT_NAMES,
   physical_parameters_unchanged=True,tool_attachment=False)
  (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
  np.savez_compressed(a.output/'evaluation-replay.npz',**{k:np.asarray(v) for k,v in samples.items()},body_names=e.robot.body_names,joint_names=e.names,fps=15,episode_length_steps=900 if a.pickup_states else 1800)
  print('RESULT',report['secure_successes'],report['wrap_successes'],'best',best,flush=True);sys.stdout.flush();os._exit(0)
if __name__=='__main__':main()
