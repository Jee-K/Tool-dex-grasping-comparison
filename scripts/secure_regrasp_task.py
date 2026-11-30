"""Reactive regrasp curriculum initialized from saved physical contact states.

Curriculum starts are explicitly separate from chained tabletop evaluations.
No tool attachment or external stabilizing wrench is used.
"""
from pathlib import Path
import numpy as np
import torch
from tensordict import TensorDict
from cartesian_tabletop_task import CartesianTabletopEnv,qrot,qmul,qconj,qeuler,rot6
from secure_grasp_metrics import grasp_quality,contact_forces

def reactive_observation(e,last_actions):
    wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id]
    tool=e.hammer.data.root_link_pose_w.torch
    qi=qconj(wrist[:,3:]);hand_ids=e.motor_ids[6:]
    q=e.robot.data.joint_pos.torch[:,hand_ids];qd=e.robot.data.joint_vel.torch[:,hand_ids]
    vel=e.hammer.data.root_vel_w.torch-e.robot.data.body_link_vel_w.torch[:,e.wrist_id]
    state=torch.cat((qrot(qi,tool[:,:3]-wrist[:,:3]),rot6(qmul(qi,tool[:,3:])),q,qd*.1,
      e.target[:,hand_ids]-q,contact_forces(e).clamp(0,20)*.1,
      qrot(qi,vel[:,:3])*.1,qrot(qi,vel[:,3:])*.1,
      qrot(qi,e.goal-tool[:,:3]),(tool[:,2]-e.start_height)[:,None],
      torch.zeros((e.num_envs,1),device=e.device),last_actions),-1)
    return TensorDict({'policy':state.clamp(-10,10)},batch_size=[e.num_envs])

def reactive_command(e,actions,hand_anchor):
    """Rate-limited local wrist correction and six hand-target corrections."""
    actions=actions.clamp(-1,1)
    wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id]
    desired_pos=wrist[:,:3]+qrot(wrist[:,3:],actions[:,:3]*.02)
    desired_q=qmul(wrist[:,3:],qeuler(actions[:,3:6]*.12))
    local_q=qmul(qconj(e.Hq),qmul(qconj(e.frame_q),desired_q))
    ids=e.motor_ids[6:]
    desired_hand=hand_anchor+.35*actions[:,6:]
    desired_hand=2*(desired_hand-e.lower[ids])/(e.upper[ids]-e.lower[ids])-1
    return e.encode_pose(e.to_frame(desired_pos),local_q,desired_hand)

class SecureRegraspEnv(CartesianTabletopEnv):
    def __init__(self,sim,num_envs,seed,states_path,secure_latch=False):
        super().__init__(sim,num_envs,seed,goal_xy_range=.03,goal_height_range=(.10,.14),hammer_yaw_range=180,full_hand_contacts=True)
        data=np.load(states_path,allow_pickle=False)
        keep=data['lifted']&(data['forces'][:,0]>.15)&(data['forces'][:,1:5].sum(-1)>.15)
        if keep.sum()<4:raise ValueError('Need at least four physically achieved pickup states')
        self.pickup_states={k:torch.tensor(data[k][keep],device=self.device) for k in ('joint_positions','joint_velocities','joint_targets','object_poses','object_velocities','goals')}
        self.state_count=int(keep.sum());self.max_episode_length=360
        self.hand_anchor=torch.zeros((num_envs,6),device=self.device)
        self.reactive_last=torch.zeros((num_envs,12),device=self.device)
        self.secure_hold=torch.zeros(num_envs,dtype=torch.long,device=self.device)
        self.secure_ever=torch.zeros(num_envs,dtype=torch.bool,device=self.device)
        self.secure_completed=[]
        self.four_hold=torch.zeros_like(self.secure_hold)
        self.four_ever=torch.zeros_like(self.secure_ever)
        self.four_completed=[]
        from secure_grip_servo import SecureGripServo
        self.grip_servo=SecureGripServo(self) if secure_latch else None
        origins=data['state_origin'][keep] if 'state_origin' in data else np.full(keep.sum(),'physical_pickup')
        labels,counts=np.unique(origins,return_counts=True)
        self.cfg.update(task='UR5eAbilitySecureRegrasp-v1',curriculum_starts='saved held states; not full tabletop episodes',
            curriculum_source_counts=dict(zip(map(str,labels),map(int,counts))),reward_version='secure-wrap-plus-all-four-v2',
            pickup_states=str(Path(states_path).resolve()),observation_dim=56,episode_length_s=6.,
            success='original lift/goal/retention criterion AND thumb + >=3 fingers + palm, continuously for 1s',
            full_hand_contacts=True,contact_reflex_servo=secure_latch,secure_force_thresholds_n={'thumb':.15,'finger':.15,'palm':.10})
        self.reset(torch.arange(num_envs,device=self.device))

    @torch.inference_mode()
    def reset(self,ids,randomize=True):
        super().reset(ids,randomize)
        if not hasattr(self,'pickup_states'):return
        choice=torch.randint(self.state_count,(len(ids),),device=self.device)
        d=self.pickup_states
        self.target[ids]=d['joint_targets'][choice]
        self.robot.write_joint_state_to_sim_index(position=d['joint_positions'][choice],velocity=d['joint_velocities'][choice],env_ids=ids)
        self.robot.set_joint_position_target_index(target=self.target[ids],env_ids=ids)
        po=d['object_poses'][choice].clone();po[:,:3]+=self.scene.env_origins[ids]
        self.hammer.write_root_pose_to_sim_index(root_pose=po,env_ids=ids)
        self.hammer.write_root_velocity_to_sim_index(root_velocity=d['object_velocities'][choice],env_ids=ids)
        self.goal[ids]=d['goals'][choice]+self.scene.env_origins[ids]
        self.hand_anchor[ids]=self.target[ids][:,self.motor_ids[6:]]
        self.reactive_last[ids]=0;self.secure_hold[ids]=0;self.secure_ever[ids]=False
        self.four_hold[ids]=0;self.four_ever[ids]=False
        if self.grip_servo is not None:self.grip_servo.reset(ids)
        self.scene.reset(ids)
        for sensor in self.contact_sensors.values():sensor.reset(ids)
        self.sim.forward();self.scene.update(0.);self._set_frames(ids)

    def get_observations(self):
        if not hasattr(self,'reactive_last'):return super().get_observations()
        return reactive_observation(self,self.reactive_last)

    def step(self,actions):
        self.reactive_last[:]=actions.clamp(-1,1)
        command=reactive_command(self,actions,self.hand_anchor)
        if self.grip_servo is not None:command=self.grip_servo(command)
        return super().step(command)

    def _augment_step(self,actions,reward,done,extra):
        if not hasattr(self,'secure_hold'):return reward,done,extra
        q=grasp_quality(self)
        self.secure_hold=torch.where(q['secure'],self.secure_hold+1,0)
        self.secure_ever|=self.secure_hold>=60
        self.four_hold=torch.where(q['all_four_secure'],self.four_hold+1,0)
        self.four_ever|=self.four_hold>=60
        forces=q['forces'];finger_score=(forces[:,1:5]/.8).clamp(0,1).sum(-1)
        thumb=(forces[:,0]/.8).clamp(0,1);palm=(forces[:,5]/.8).clamp(0,1)
        lifted=q['lifted'].float()
        reward=lifted*(2*finger_score+3*thumb+3*palm+8*q['secure'].float()+12*(self.secure_hold>=60).float())
        reward+=lifted*(10*q['all_four_secure'].float()+20*(self.four_hold>=60).float())
        reward-=8*q['goal_error'].clamp(0,.3)
        reward-=.03*(forces-12).clamp_min(0).sum(-1)+.02*self.reactive_last.square().mean(-1)
        drop=(~q['lifted'])&(self.episode_length_buf>30)
        reward-=15*drop.float();done|=drop
        ids=done.nonzero(as_tuple=False).flatten()
        if len(ids):
            self.secure_completed.extend(self.secure_ever[ids].cpu().tolist())
            self.four_completed.extend(self.four_ever[ids].cpu().tolist())
            extra['log']['Episode/secure_rate']=self.secure_ever[ids].float().mean()
            extra['log']['Episode/all_four_secure_rate']=self.four_ever[ids].float().mean()
        extra['log'].update({'Secure/finger_count':q['finger_count'].float().mean(),'Secure/wrap':q['wrap'].float().mean(),
            'Secure/retained':self.secure_ever.float().mean(),'Secure/all_four_retained':self.four_ever.float().mean(),'Secure/lifted':lifted.mean()})
        return reward,done,extra
