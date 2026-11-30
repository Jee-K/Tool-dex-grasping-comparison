"""Generate physical flat-table demonstrations using a Cartesian feedback expert.

The expert is only a data source. Trained policy evaluation does not call it.
"""
import argparse,json,os,sys
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--num-envs',type=int,default=128);p.add_argument('--seed',type=int,default=21)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--policy-checkpoint',type=Path);p.add_argument('--expert-weight',type=float,default=.7)
add_launcher_args(p);a=p.parse_args()
import numpy as np,torch
import isaaclab.sim as su
from cartesian_tabletop_task import CartesianTabletopEnv,qrot,qmul,qeuler

def main():
 a.output.mkdir(parents=True,exist_ok=True)
 cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=4)
 with launch_simulation(cfg,a):
  sim=su.SimulationContext(cfg);e=CartesianTabletopEnv(sim,a.num_envs,a.seed,goal_xy_range=.03,goal_height_range=(.10,.14),hammer_yaw_range=180)
  ids=torch.arange(e.num_envs,device=e.device);e.reset(ids)
  for _ in range(45):e.advance()
  initpos,initq=e.wrist_local();initpos=initpos.clone();initq=initq.clone()
  pars=json.loads((Path(__file__).resolve().parents[1]/'artifacts/tabletop-grasp/physical-grasp-2-feedback/result.json').read_text())
  params=torch.tensor(pars['parameters'],device=e.device);offset=params[:3].expand(e.num_envs,-1)
  gq=qeuler(params[[3,7,8]].expand(e.num_envs,-1));gq=torch.where((gq*initq).sum(-1,keepdim=True)<0,-gq,gq)
  tool=e.to_frame(e.hammer.data.root_link_pose_w.torch[:,:3]);grasp=tool-qrot(qmul(e.Hq,gq),offset)
  above=grasp.clone();above[:,2]+=.12
  hand_ids=e.motor_ids[6:];hstart=e.home[:,hand_ids].clone();pre=hstart.clone();close=hstart.clone()
  pre[:,:4]=params[4]-.12;pre[:,4]=params[6]-.12;pre[:,5]=params[5]
  close[:,:4]=params[4]+pars['grip_preload'][0];close[:,4]=params[6]+pars['grip_preload'][1];close[:,5]=params[5]+pars['grip_preload'][2]
  lo=e.lower[hand_ids];hi=e.upper[hand_ids]
  norm=lambda h:(2*(h-lo)/(hi-lo)-1).clamp(-1,1)
  observations=[];actions=[];poses=[];objects=[];joints=[];goals=[];heights=[]
  success=torch.zeros(e.num_envs,device=e.device,dtype=torch.bool);peak=torch.zeros(e.num_envs,device=e.device)
  learner=None
  if a.policy_checkpoint:
   from rsl_rl.models import MLPModel
   learner=MLPModel(e.get_observations(),{'actor':['policy']},'actor',12,hidden_dims=[256,128,64],activation='elu',obs_normalization=True,distribution_cfg={'class_name':'GaussianDistribution','init_std':.02}).to(e.device)
   learner.load_state_dict(torch.load(a.policy_checkpoint,map_location=e.device,weights_only=False)['actor_state_dict']);learner.eval()
  lift_start=grasp.clone();lift_end=grasp.clone()
  for step in range(900):
   observations.append(e.get_observations()['policy'].cpu().numpy())
   if step<240:
    t=min(1.,step/220.);pos=initpos+t*(above-initpos)
    q=(1-t)*initq+t*gq;q=q/q.norm(dim=-1,keepdim=True)
    hand=hstart+min(1.,step/180.)*(pre-hstart)
   elif step<420:
    t=(step-240)/180;pos=above+t*(grasp-above);q=gq;hand=pre
   elif step<540:
    pos=grasp;q=gq;hand=pre+min(1.,(step-420)/90)*(close-pre)
   else:
    if step==540:
     lift_start=e.wrist_local()[0].clone();delta=qrot(torch.cat((-e.frame_q[:,:3],e.frame_q[:,3:]),-1),e.goal-e.hammer.data.root_link_pose_w.torch[:,:3])
     lift_end=lift_start+delta
    pos=lift_start+min(1.,(step-540)/150)*(lift_end-lift_start);q=gq;hand=close
    if step>=690:
     delta=qrot(torch.cat((-e.frame_q[:,:3],e.frame_q[:,3:]),-1),e.goal-e.hammer.data.root_link_pose_w.torch[:,:3])
     pos=e.wrist_local()[0]+delta.clamp(-.035,.035)
   command=e.encode_pose(pos,q,norm(hand));actions.append(command.cpu().numpy())
   if learner is not None:
    with torch.no_grad():predicted=learner(e.get_observations())
    command=a.expert_weight*command+(1-a.expert_weight)*predicted.clamp(-1,1)
   e.step(command);success|=e.ever_success;peak=torch.maximum(peak,e.hold.float())
   if step%6==0:
    po=e.hammer.data.root_link_pose_w.torch.clone();po[:,:3]-=e.scene.env_origins
    bp=e.robot.data.body_link_pose_w.torch.clone();bp[:,:,:3]-=e.scene.env_origins[:,None,:]
    poses.append(bp.cpu().numpy());objects.append(po.cpu().numpy());joints.append(e.robot.data.joint_pos.torch.cpu().numpy().copy());goals.append((e.goal-e.scene.env_origins).cpu().numpy());heights.append((po[:,2]-e.start_height).cpu().numpy())
   if step%120==0:print('expert step',step,'successful',int(success.sum()),'longest hold',float(peak.max())/60,flush=True)
  keep=success.cpu().numpy();report={'successes':int(keep.sum()),'episodes':e.num_envs,'seed':a.seed,'expert_only':learner is None,'expert_weight':a.expert_weight if learner is not None else 1.,'table_support_fixtures':False,'tool_attachment':False,'retention_s':(peak/60).cpu().tolist()}
  (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
  if learner is not None:
   np.savez_compressed(a.output/'demonstrations.npz',observations=np.array(observations).reshape(-1,76),actions=np.array(actions).reshape(-1,12),successful_trajectories=int(keep.sum()),arm_control='cartesian',dataset_type='dagger_all_states',num_trajectories=e.num_envs)
  elif keep.any():np.savez_compressed(a.output/'demonstrations.npz',observations=np.array(observations)[:,keep].reshape(-1,76),actions=np.array(actions)[:,keep].reshape(-1,12),successful_trajectories=int(keep.sum()),arm_control='cartesian')
  np.savez_compressed(a.output/'replay.npz',body_poses=poses,object_poses=objects,joint_positions=joints,goals=goals,heights=heights,body_names=e.robot.body_names,joint_names=e.names,fps=10)
  print('RESULT',report,flush=True);sys.stdout.flush();os._exit(0)
if __name__=='__main__':main()
