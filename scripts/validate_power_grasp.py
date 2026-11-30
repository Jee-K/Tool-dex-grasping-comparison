"""Capability test of geometry-derived wraps under real PhysX contact/gravity.

Starts with an airborne hammer and a touching hand. This tests grasp stability,
not pickup or the ability of a policy to reach the grasp.
"""
import argparse,json,os,sys
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--num-envs',type=int,default=96);p.add_argument('--output',type=Path,required=True)
add_launcher_args(p);a=p.parse_args()
import numpy as np,torch
from scipy.spatial.transform import Rotation
import isaaclab.sim as su
from cartesian_tabletop_task import CartesianTabletopEnv
from secure_grasp_metrics import grasp_quality
from ur5_kinematics import UR5Kinematics
ROOT=Path(__file__).resolve().parents[1]

def main():
 a.output.mkdir(parents=True,exist_ok=True)
 cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=4)
 with launch_simulation(cfg,a):
  sim=su.SimulationContext(cfg);e=CartesianTabletopEnv(sim,a.num_envs,90,full_hand_contacts=True)
  ids=torch.arange(e.num_envs,device=e.device);e.max_episode_length=1200
  geometries=[json.loads((ROOT/f'artifacts/secure-grasp/geometry-{i}.json').read_text()) for i in (4,5,6)]
  sample=json.loads((ROOT/'artifacts/tabletop-grasp/validation/table-scene-validation.json').read_text())['sample_tool_poses_xyzw'][0]
  rt=Rotation.from_quat(sample[3:]).as_matrix();yaw=np.arctan2(rt[1,0],rt[0,0]);rt=Rotation.from_euler('z',np.pi/2-yaw).as_matrix()@rt
  qt=Rotation.from_matrix(rt).as_quat();tool=np.array([.56,-.055,.54]);kin=UR5Kinematics()
  home=e.home.cpu().numpy();current=[];targets=[];parameters=[]
  for i in range(e.num_envs):
   g=geometries[i%3];preload=(.02,.06,.12,.20)[(i//3)%4]
   arm=kin.inverse(np.array(g['wrist_position_m'])+np.array([0,0,-.06]),np.array(g['wrist_rotation']),home[i,e.arm_ids]);arm=home[i,e.arm_ids]+(arm-home[i,e.arm_ids]+np.pi)%(2*np.pi)-np.pi
   q=home[i].copy();q[e.arm_ids]=arm;q[e.motor_ids[6:]]=g['hand_targets_rad']
   q[e.pip_ids]=np.maximum(.767,.72349796+1.05851325*q[e.mcp_ids])
   target=q.copy()
   for j in e.motor_ids[6:11]:target[j]+=preload
   target[e.motor_ids[-1]]+=(0.,-.05,.05)[(i//12)%3]
   current.append(q);targets.append(target);parameters.append(dict(geometry=i%3+4,preload=preload))
  q=torch.tensor(np.asarray(current),device=e.device,dtype=torch.float32);target=torch.tensor(np.asarray(targets),device=e.device,dtype=torch.float32)
  target.clamp_(min=e.lower+.001,max=e.upper-.001);e.target[:]=target
  e.robot.write_joint_state_to_sim_index(position=q,velocity=torch.zeros_like(q),env_ids=ids)
  e.robot.set_joint_position_target_index(target=target)
  po=torch.tensor([*tool,*qt],device=e.device,dtype=torch.float32).expand(e.num_envs,-1).clone();po[:,:3]+=e.scene.env_origins
  e.hammer.write_root_pose_to_sim_index(root_pose=po,env_ids=ids);e.hammer.write_root_velocity_to_sim_index(root_velocity=torch.zeros((e.num_envs,6),device=e.device),env_ids=ids)
  e.goal[:]=po[:,:3];e.scene.reset(ids);e.sim.forward();e.scene.update(0.)
  hold=torch.zeros(e.num_envs,dtype=torch.long,device=e.device);peak=hold.clone();hold4=hold.clone();peak4=hold.clone()
  samples={k:[] for k in ('object_poses','joint_positions','forces','secure','all_four_secure','heights','goals')}
  for step in range(600):
   e.target[:]=target;e.advance();quality=grasp_quality(e)
   hold=torch.where(quality['secure'],hold+1,0);peak=torch.maximum(peak,hold)
   hold4=torch.where(quality['all_four_secure'],hold4+1,0);peak4=torch.maximum(peak4,hold4)
   if step%4==0:
    obj=e.hammer.data.root_link_pose_w.torch.clone();obj[:,:3]-=e.scene.env_origins
    values=dict(object_poses=obj,joint_positions=e.robot.data.joint_pos.torch,forces=quality['forces'],secure=quality['secure'],all_four_secure=quality['all_four_secure'],heights=obj[:,2]-e.start_height,goals=e.goal-e.scene.env_origins)
    for k,v in values.items():samples[k].append(v.cpu().numpy().copy())
   if step%120==0:print('Power grasp physical test',step,'secure',int((peak>=60).sum()),'all four',int((peak4>=60).sum()),flush=True)
  before=e.hammer.data.root_link_pose_w.torch
  np.savez_compressed(a.output/'final-states.npz',joint_positions=e.robot.data.joint_pos.torch.cpu().numpy(),joint_velocities=e.robot.data.joint_vel.torch.cpu().numpy(),joint_targets=e.target.cpu().numpy(),object_poses=torch.cat((before[:,:3]-e.scene.env_origins,before[:,3:]),-1).cpu().numpy(),object_velocities=e.hammer.data.root_vel_w.torch.cpu().numpy(),goals=(e.goal-e.scene.env_origins).cpu().numpy(),lifted=quality['lifted'].cpu().numpy(),forces=quality['forces'].cpu().numpy())
  report=dict(diagnostic_only=True,initially_airborne=True,end_to_end_pickup=False,candidates=e.num_envs,parameters=parameters,secure_hold_seconds=(peak/60).cpu().tolist(),all_four_hold_seconds=(peak4/60).cpu().tolist(),secure_successes=int((peak>=60).sum()),all_four_successes=int((peak4>=60).sum()),final={k:v.cpu().tolist() for k,v in quality.items()})
  (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
  np.savez_compressed(a.output/'evaluation-replay.npz',**{k:np.asarray(v) for k,v in samples.items()},joint_names=e.names,fps=15)
  print('RESULT',report['secure_successes'],report['all_four_successes'],flush=True);sys.stdout.flush();os._exit(0)
if __name__=='__main__':main()
