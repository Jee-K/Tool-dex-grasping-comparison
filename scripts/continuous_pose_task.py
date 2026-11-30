"""Pickup -> upright -> controlled air swing -> retention under external load.

Goal-conditioned residual wrist/finger control stays active during all motion.
There is no grasp latch, finger-count reward, object attachment or object servo
force. A 6D robot-joint servo tracks pose goals. Held-state curriculum starts are
identified separately from full tabletop evaluation episodes.
"""
from pathlib import Path
import json
import math
import numpy as np
import torch
from tensordict import TensorDict
from cartesian_tabletop_task import CartesianTabletopEnv,qmul,qconj,qrot,qeuler,rot6
from secure_regrasp_task import reactive_observation
from secure_grasp_metrics import contact_forces
from pose_reaching_math import rotation_error,swing_pose,feedback_wrist_pose,rotvec_quaternion,relative_grasp_velocity
from pose_timing import timing_profile

STAGES=('pickup','upright','swing','loaded_hold')

class ContinuousPoseEnv(CartesianTabletopEnv):
    def __init__(self,sim,num_envs,seed,states_path,reset_mode='mixed',upright_degrees=90.,swing_degrees=25.,loads=True,overhand_start=True,timing='long'):
        super().__init__(sim,num_envs,seed,goal_xy_range=.03,goal_height_range=(.10,.14),hammer_yaw_range=180,full_hand_contacts=True)
        data=np.load(states_path,allow_pickle=False)
        keep=data['lifted']&(data['forces'].sum(-1)>.1)
        self.starts={k:torch.tensor(data[k][keep],device=self.device) for k in ('joint_positions','joint_velocities','joint_targets','object_poses','object_velocities','goals')}
        self.start_count=int(keep.sum());self.reset_mode=reset_mode
        self.upright_degrees=upright_degrees;self.swing_degrees=swing_degrees;self.loads=loads
        self.legacy_home=self.home.clone();self.overhand_start=overhand_start
        preset=Path(__file__).resolve().parents[1]/'artifacts/continuous-pose/overhand-reset.json'
        self.overhand_spec=json.loads(preset.read_text())
        self.overhand_arm=torch.tensor(self.overhand_spec['arm_joint_positions'],device=self.device)
        self.overhand_quat=torch.tensor(self.overhand_spec['quaternion_xyzw'],device=self.device).expand(num_envs,-1)
        self.reset_rotation=rotation_error(self.Hq,self.overhand_quat)
        # The pickup task's +/-1.25rad wrist windows excluded upright solutions.
        # Physical joint limits and joint velocity/effort limits remain intact.
        self.arm_window=torch.tensor([1.75,1.75,1.75,4*math.pi,4*math.pi,4*math.pi],device=self.device)
        self.timing=timing_profile(timing)
        self.stage_limits=torch.tensor(self.timing.stage_steps(),device=self.device)
        self.max_episode_length=self.timing.steps(self.timing.episode_s)
        n=num_envs;device=self.device
        self.stage=torch.zeros(n,dtype=torch.long,device=device)
        self.stage_ticks=torch.zeros_like(self.stage);self.goal_hold=torch.zeros_like(self.stage)
        self.waypoint=torch.zeros_like(self.stage);self.pose_last=torch.zeros((n,12),device=device)
        self.hand_anchor=torch.zeros((n,6),device=device)
        self.goal_quat=torch.zeros((n,4),device=device);self.goal_quat[:,3]=1
        self.upright_quat=self.goal_quat.clone();self.center=torch.zeros((n,3),device=device)
        self.best_distance=torch.zeros(n,device=device)
        self.is_tabletop=torch.zeros(n,dtype=torch.bool,device=device)
        self.reached=torch.zeros((n,4),dtype=torch.bool,device=device)
        self.load_reference_pos=torch.zeros((n,3),device=device);self.load_reference_q=self.goal_quat.clone()
        self.max_slip=torch.zeros(n,device=device);self.max_rotation_slip=torch.zeros(n,device=device)
        self.load_good=torch.zeros_like(self.stage);self.completed_pose=[]
        self.lost_contact=torch.zeros_like(self.stage);self.load_valid_steps=torch.zeros_like(self.stage)
        self.initial_stage=torch.zeros_like(self.stage)
        self.spent_ticks=torch.zeros((n,4),device=device,dtype=torch.long)
        self.pickup_ticks=torch.zeros_like(self.stage)
        self.recovery_mode=torch.zeros_like(self.stage) # 0: policy, 1: raise/open, 2: return home
        self.recovery_ticks=torch.zeros_like(self.stage);self.recovery_ready=torch.zeros_like(self.stage)
        self.recovery_attempts=torch.zeros_like(self.stage);self.recovery_successes=torch.zeros_like(self.stage)
        self.recovery_raise_pos=torch.zeros((n,3),device=device);self.recovery_raise_q=self.goal_quat.clone()
        self.ever_reached=torch.zeros_like(self.reached)
        self.waypoint_credited=torch.zeros((n,12),device=device,dtype=torch.bool)
        self.episode_id=torch.full((n,),-1,device=device,dtype=torch.long)
        self.applied_load=torch.zeros(n,device=device,dtype=torch.bool)
        self.swing_angles=torch.tensor([-swing_degrees*i/3 for i in (1,2,3)]+[-swing_degrees+2*swing_degrees*i/6 for i in range(1,7)]+[swing_degrees*(1-i/3) for i in (1,2,3)],device=device)*math.pi/180
        self.cfg.update(task='UR5eAbilityContinuousHammerPose-v2',observation_dim=142,stages=STAGES,
            reset_mode=reset_mode,held_state_count=self.start_count,upright_degrees=upright_degrees,swing_degrees=swing_degrees,
            finger_count_objective=False,grasp_latch=False,external_loads=loads,
            overhand_start=overhand_start,overhand_reset=self.overhand_spec,pickup_orientation_adapter_seconds=3.,
            arm_target_window_rad=self.arm_window.cpu().tolist(),episode_length_s=self.timing.episode_s,
            timing_profile=timing,timing=self.timing.config(),pickup_motion_clock_s=15.,
            recovery='robot-only raise/open, return home, and reapproach the actual tool; no tool/joint-state teleport during a trial',
            success='pickup, upright pose, all swing waypoints, then stable low-slip loaded hold; any finger pattern',
            reward_version='pose-progress-load-retention-v1',
            pose_position_tolerance_m=.025,pose_orientation_tolerance_degrees=10.,
            load_force_n=2.,load_torque_nm=.03,load_slip_tolerance_m=.01,load_rotation_tolerance_degrees=15.,
            curriculum_note='Tabletop and saved held-state starts are reported separately; motion is an air swing, not striking a workpiece.')
        self.reset(torch.arange(n,device=device))

    @torch.inference_mode()
    def reset(self,ids,randomize=True):
        if not hasattr(self,'stage'):
            super().reset(ids,randomize);return
        self.hammer.permanent_wrench_composer.reset(env_ids=ids)
        tabletop=torch.ones(len(ids),device=self.device,dtype=torch.bool)
        if self.reset_mode=='held':tabletop[:]=False
        elif self.reset_mode=='mixed':tabletop=torch.rand(len(ids),device=self.device)<.25
        self.home[ids]=self.legacy_home[ids]
        if self.overhand_start:
            over=ids[tabletop]
            if len(over):self.home[over[:,None],torch.tensor(self.arm_ids,device=self.device)[None,:]]=self.overhand_arm
        super().reset(ids,randomize)
        self.is_tabletop[ids]=tabletop
        held=ids[~tabletop]
        if len(held):
            choice=torch.randint(self.start_count,(len(held),),device=self.device);d=self.starts
            self.target[held]=d['joint_targets'][choice]
            self.robot.write_joint_state_to_sim_index(position=d['joint_positions'][choice],velocity=d['joint_velocities'][choice],env_ids=held)
            self.robot.set_joint_position_target_index(target=self.target[held],env_ids=held)
            po=d['object_poses'][choice].clone();po[:,:3]+=self.scene.env_origins[held]
            self.hammer.write_root_pose_to_sim_index(root_pose=po,env_ids=held)
            self.hammer.write_root_velocity_to_sim_index(root_velocity=d['object_velocities'][choice],env_ids=held)
            self.goal[held]=d['goals'][choice]+self.scene.env_origins[held]
        self.scene.reset(ids)
        for sensor in self.contact_sensors.values():sensor.reset(ids)
        self.sim.forward();self.scene.update(0.);self._set_frames(ids)
        self.stage[ids]=(~tabletop).long();self.initial_stage[ids]=self.stage[ids]
        self.stage_ticks[ids]=0;self.goal_hold[ids]=0;self.waypoint[ids]=0;self.pose_last[ids]=0
        self.reached[ids]=False;self.load_good[ids]=0;self.max_slip[ids]=0;self.max_rotation_slip[ids]=0
        self.lost_contact[ids]=0;self.load_valid_steps[ids]=0
        self.spent_ticks[ids]=0;self.pickup_ticks[ids]=0;self.recovery_mode[ids]=0
        self.recovery_ticks[ids]=0;self.recovery_ready[ids]=0
        self.recovery_attempts[ids]=0;self.recovery_successes[ids]=0;self.ever_reached[ids]=False
        self.waypoint_credited[ids]=False;self.episode_id[ids]+=1;self.applied_load[ids]=False
        self.hand_anchor[ids]=self.target[ids][:,self.motor_ids[6:]]
        tool=self.hammer.data.root_link_pose_w.torch
        self.goal_quat[ids]=tool[ids,3:]
        # Upright means the tool's +X handle-to-head axis points upward.
        qyaw=qmul(self.frame_q[ids],qeuler(torch.tensor([0.,0.,math.pi/2],device=self.device).expand(len(ids),-1)))
        self.upright_quat[ids]=qmul(qyaw,qeuler(torch.tensor([0.,-math.pi/2,0.],device=self.device).expand(len(ids),-1)))
        self.center[ids]=torch.tensor([.46,-.03,.54],device=self.device)+self.scene.env_origins[ids]
        if len(held):self.goal[held]=tool[held,:3]
        self.best_distance[ids]=self.pose_distance()[ids]

    def pose_errors(self):
        tool=self.hammer.data.root_link_pose_w.torch
        return (tool[:,:3]-self.goal).norm(dim=-1),rotation_error(tool[:,3:],self.goal_quat).norm(dim=-1)

    def pose_distance(self):
        p,a=self.pose_errors();return p+.10*a

    def get_observations(self):
        if not hasattr(self,'stage'):return CartesianTabletopEnv.get_observations(self)
        raw=CartesianTabletopEnv.get_observations(self)['policy'].clone()
        clock=torch.where(self.stage==0,self.pickup_ticks,self.stage_ticks)
        raw[:,75]=(clock.float()/self.timing.steps(self.timing.pickup_motion_s)).clamp(max=1)
        stable=reactive_observation(self,self.pose_last)['policy']
        tool=self.hammer.data.root_link_pose_w.torch
        wrist=self.robot.data.body_link_pose_w.torch[:,self.wrist_id]
        linear,angular=relative_grasp_velocity(wrist,self.robot.data.body_link_vel_w.torch[:,self.wrist_id],tool,self.hammer.data.root_link_vel_w.torch)
        stable[:,33:36]=linear*.1;stable[:,36:39]=angular*.1
        error=rot6(qmul(qconj(tool[:,3:]),self.goal_quat))
        phase=torch.nn.functional.one_hot(self.stage,4).float()
        obs=torch.cat((raw,stable,error,phase),-1)
        if not torch.isfinite(obs).all():raise RuntimeError('Nonfinite pose-reaching observation')
        return TensorDict({'policy':obs.clamp(-10,10)},batch_size=[self.num_envs])

    def step(self,actions):
        self.pose_last[:]=actions.clamp(-1,1)
        tool=self.hammer.data.root_link_pose_w.torch;wrist=self.robot.data.body_link_pose_w.torch[:,self.wrist_id]
        position,quat=feedback_wrist_pose(wrist,tool,self.goal,self.goal_quat,actions)
        localq=qmul(qconj(self.Hq),qmul(qconj(self.frame_q),quat))
        ids=self.motor_ids[6:];desired=self.hand_anchor+.35*actions[:,6:]
        hand=2*(desired-self.lower[ids])/(self.upper[ids]-self.lower[ids])-1
        moving=self.encode_pose(self.to_frame(position),localq,hand)
        pickup=actions
        if self.overhand_start:
            u=(self.pickup_ticks.float()/180).clamp(0,1);fade=(1-3*u*u+2*u*u*u)[:,None]
            original_q=qmul(qmul(self.frame_q,self.Hq),qeuler(actions[:,3:6]*self.angle_scale))
            adapted=qmul(rotvec_quaternion(self.reset_rotation*fade),original_q)
            adapted=qmul(qconj(self.Hq),qmul(qconj(self.frame_q),adapted))
            pickup=self.encode_pose(self.pos_center+actions[:,:3]*self.pos_scale,adapted,actions[:,6:])
        command=torch.where((self.stage==0)[:,None],pickup,moving)
        recovering=self.recovery_mode>0
        if recovering.any():
            desired_pos=self.recovery_raise_pos.clone();desired_q=self.recovery_raise_q.clone()
            returning=self.recovery_mode==2
            desired_pos[returning]=torch.tensor(self.spec['wrist_start_m'],device=self.device)+self.scene.env_origins[returning]
            desired_q[returning]=self.overhand_quat[returning] if self.overhand_start else self.Hq[returning]
            local=qmul(qconj(self.Hq),qmul(qconj(self.frame_q),desired_q))
            open_hand=self.legacy_home[:,ids]
            normalized=2*(open_hand-self.lower[ids])/(self.upper[ids]-self.lower[ids])-1
            recovery_command=self.encode_pose(self.to_frame(desired_pos),local,normalized)
            command=torch.where(recovering[:,None],recovery_command,command)
        composer=self.hammer.permanent_wrench_composer;composer.reset()
        load_start=self.timing.steps(self.timing.load_settle_s)
        load_end=load_start+self.timing.steps(self.timing.load_duration_s)
        loaded=(self.stage==3)&(self.stage_ticks>=load_start)&(self.stage_ticks<load_end)&self.loads
        self.applied_load[:]=loaded
        if loaded.any():
            f=torch.zeros((self.num_envs,1,3),device=self.device);t=torch.zeros_like(f)
            # The load is horizontal plus downward; it never supports the tool.
            sign=torch.where((self.stage_ticks//60)%2==0,1.,-1.)
            f[:,0,0]=1.5*sign*loaded;f[:,0,2]=-1.3*loaded;t[:,0,2]=.03*sign*loaded
            composer.add_forces_and_torques_index(f,t,is_global=True)
        return super().step(command)

    def set_swing_goal(self,ids):
        angle=self.swing_angles[self.waypoint[ids]]
        self.goal[ids],self.goal_quat[ids]=swing_pose(self.center[ids],self.upright_quat[ids],angle)
        self.goal_hold[ids]=0;self.best_distance[ids]=self.pose_distance()[ids]

    def begin_recovery(self,ids):
        """Start a physical robot-only retreat; keep the object and episode intact."""
        wrist=self.robot.data.body_link_pose_w.torch[ids,self.wrist_id]
        tool=self.hammer.data.root_link_pose_w.torch[ids]
        self.recovery_raise_pos[ids]=wrist[:,:3]
        safe_z=self.scene.env_origins[ids,2]+.70
        self.recovery_raise_pos[ids,2]=torch.maximum(wrist[:,2],safe_z).minimum(self.scene.env_origins[ids,2]+.75)
        self.recovery_raise_q[ids]=wrist[:,3:]
        self.recovery_mode[ids]=1;self.recovery_ticks[ids]=0;self.recovery_ready[ids]=0
        self.recovery_attempts[ids]+=1
        self.stage[ids]=0;self.stage_ticks[ids]=0;self.pickup_ticks[ids]=0
        self.reached[ids,1:]=False;self.goal_hold[ids]=0;self.lost_contact[ids]=0
        self.load_good[ids]=0;self.load_valid_steps[ids]=0
        self.max_slip[ids]=0;self.max_rotation_slip[ids]=0
        self.goal[ids]=tool[:,:3];self.goal_quat[ids]=tool[:,3:]
        self.best_distance[ids]=0

    def advance_recovery(self):
        wrist=self.robot.data.body_link_pose_w.torch[:,self.wrist_id]
        raised=(self.recovery_mode==1)&(wrist[:,2]>=self.recovery_raise_pos[:,2]-.02)
        self.recovery_mode[raised]=2
        home=torch.tensor(self.spec['wrist_start_m'],device=self.device)+self.scene.env_origins
        target_q=self.overhand_quat if self.overhand_start else self.Hq
        at_home=((wrist[:,:3]-home).norm(dim=-1)<.02)&(rotation_error(wrist[:,3:],target_q).norm(dim=-1)<math.radians(10))
        tool=self.hammer.data.root_link_pose_w.torch
        settled=(self.hammer.data.root_link_vel_w.torch[:,:3].norm(dim=-1)<.08)&(tool[:,2]-self.start_height<.04)
        ready=(self.recovery_mode==2)&at_home&settled
        self.recovery_ready=torch.where(ready,self.recovery_ready+1,0)
        ids=(self.recovery_ready>=self.timing.steps(self.timing.recovery_settle_s)).nonzero(as_tuple=False).flatten()
        if not len(ids):return
        # Rebase perception/goal context to the real resting tool, not a new spawn.
        self._set_frames(ids)
        self.goal[ids]=tool[ids,:3];self.goal[ids,2]+=.12;self.goal_quat[ids]=tool[ids,3:]
        yaw=qmul(self.frame_q[ids],qeuler(torch.tensor([0.,0.,math.pi/2],device=self.device).expand(len(ids),-1)))
        self.upright_quat[ids]=qmul(yaw,qeuler(torch.tensor([0.,-math.pi/2,0.],device=self.device).expand(len(ids),-1)))
        self.recovery_mode[ids]=0;self.recovery_ticks[ids]=0;self.recovery_ready[ids]=0
        self.stage_ticks[ids]=0;self.pickup_ticks[ids]=0;self.pose_last[ids]=0;self.lost_contact[ids]=0
        self.best_distance[ids]=self.pose_distance()[ids]

    def _augment_step(self,actions,reward,done,extra):
        if not hasattr(self,'stage'):return reward,done,extra
        hard_termination=done&~extra['time_outs']
        self.spent_ticks.scatter_add_(1,self.stage[:,None],torch.ones_like(self.stage[:,None]))
        self.stage_ticks+=1
        self.pickup_ticks+=((self.stage==0)&(self.recovery_mode==0)).long()
        self.recovery_ticks+=(self.recovery_mode>0).long()
        tool=self.hammer.data.root_link_pose_w.torch
        forces=contact_forces(self);height=tool[:,2]-self.start_height
        supported=forces.sum(-1)>.1
        poserr,angerr=self.pose_errors();distance=poserr+.10*angerr
        progress=(self.best_distance-distance).clamp_min(0)
        self.best_distance=torch.minimum(self.best_distance,distance)
        angular_tolerance=torch.where(self.stage==2,math.radians(4),math.radians(10))
        close=(poserr<.025)&(angerr<angular_tolerance)&(height>=.08)&supported
        speed=self.hammer.data.root_vel_w.torch[:,:3].norm(dim=-1)
        self.goal_hold=torch.where(close&(speed<.25),self.goal_hold+1,0)
        # Reward new progress, not indefinite reward for parking near a goal.
        reward=150*progress-.5*poserr-.05*angerr
        reward-=.02*self.pose_last.square().mean(-1)+.015*(forces-25).clamp_min(0).sum(-1)
        # Pickup uses progress-based approach/lift shaping from its prior warm start.
        pickup=(self.stage==0)&(self.recovery_mode==0)
        reward+=pickup.float()*2*height.clamp(0,.12)/.12
        finish_pickup=pickup&(self.pickup_ticks>=self.timing.steps(self.timing.pickup_motion_s))
        pickup_ok=finish_pickup&(height>=.08)&supported
        pickup_failed=finish_pickup&~pickup_ok
        if self.timing.recovery_enabled:
            pickup_failed&=self.pickup_ticks>=self.timing.steps(self.timing.pickup_motion_s+self.timing.pickup_settle_s)
        if pickup_ok.any():
            ids=pickup_ok.nonzero(as_tuple=False).flatten();self.reached[ids,0]=True
            self.recovery_successes[ids]+=(self.recovery_attempts[ids]>0).long()
            self.stage[ids]=1;self.stage_ticks[ids]=0;self.goal_hold[ids]=0
            self.hand_anchor[ids]=self.target[ids][:,self.motor_ids[6:]]
            self.goal[ids]=tool[ids,:3];self.goal_quat[ids]=tool[ids,3:]
            self.best_distance[ids]=0.;reward[ids]+=20*(~self.ever_reached[ids,0]).float();self.ever_reached[ids,0]=True
        start_upright=(self.stage==1)&(self.stage_ticks==60)
        if start_upright.any():
            ids=start_upright.nonzero(as_tuple=False).flatten()
            if self.upright_degrees==90:self.goal_quat[ids]=self.upright_quat[ids]
            else:
                # Partial-angle training curriculum; full evaluation always uses 90deg.
                error=rotation_error(tool[ids,3:],self.upright_quat[ids])
                from pose_reaching_math import rotvec_quaternion
                self.goal_quat[ids]=qmul(rotvec_quaternion(error*(self.upright_degrees/90)),tool[ids,3:])
                self.upright_quat[ids]=self.goal_quat[ids]
            self.goal[ids]=self.center[ids];self.goal_hold[ids]=0;self.best_distance[ids]=self.pose_distance()[ids]
        upright_done=(self.stage==1)&(self.stage_ticks>60)&(self.goal_hold>=30)
        if upright_done.any():
            ids=upright_done.nonzero(as_tuple=False).flatten();self.reached[ids,1]=True
            self.stage[ids]=2;self.stage_ticks[ids]=0;self.waypoint[ids]=0
            self.set_swing_goal(ids);reward[ids]+=40*(~self.ever_reached[ids,1]).float();self.ever_reached[ids,1]=True
        waypoint_done=(self.stage==2)&(self.goal_hold>=12)
        if waypoint_done.any():
            ids=waypoint_done.nonzero(as_tuple=False).flatten()
            reward[ids]+=8*(~self.waypoint_credited[ids,self.waypoint[ids]]).float()
            self.waypoint_credited[ids,self.waypoint[ids]]=True;self.waypoint[ids]+=1
            last=ids[self.waypoint[ids]>=len(self.swing_angles)];more=ids[self.waypoint[ids]<len(self.swing_angles)]
            if len(more):self.set_swing_goal(more)
            if len(last):
                self.reached[last,2]=True;self.stage[last]=3;self.stage_ticks[last]=0;self.goal_hold[last]=0
                self.goal[last]=self.center[last];self.goal_quat[last]=self.upright_quat[last]
                wrist=self.robot.data.body_link_pose_w.torch[last,self.wrist_id]
                self.load_reference_pos[last]=qrot(qconj(wrist[:,3:]),tool[last,:3]-wrist[:,:3])
                self.load_reference_q[last]=qmul(qconj(wrist[:,3:]),tool[last,3:])
                self.best_distance[last]=self.pose_distance()[last];reward[last]+=40*(~self.ever_reached[last,2]).float();self.ever_reached[last,2]=True
        load=self.stage==3
        if load.any():
            wrist=self.robot.data.body_link_pose_w.torch[:,self.wrist_id]
            relative=qrot(qconj(wrist[:,3:]),tool[:,:3]-wrist[:,:3])
            relativeq=qmul(qconj(wrist[:,3:]),tool[:,3:])
            load_start=self.timing.steps(self.timing.load_settle_s)
            capture=load&(self.stage_ticks==load_start)
            self.load_reference_pos[capture]=relative[capture];self.load_reference_q[capture]=relativeq[capture]
            measuring=load&(self.stage_ticks>=load_start)
            slip=(relative-self.load_reference_pos).norm(dim=-1)
            rotation=rotation_error(self.load_reference_q,relativeq).norm(dim=-1)
            self.max_slip=torch.where(measuring,torch.maximum(self.max_slip,slip),self.max_slip)
            self.max_rotation_slip=torch.where(measuring,torch.maximum(self.max_rotation_slip,rotation),self.max_rotation_slip)
            good=close&(speed<.15)&(slip<.01)&(rotation<math.radians(15))
            load_end=load_start+self.timing.steps(self.timing.load_duration_s)
            eligible=self.applied_load if self.loads else measuring&(self.stage_ticks<load_end)
            self.load_valid_steps+=(good&eligible).long()
            self.load_good=torch.where(load&good,self.load_good+1,torch.where(load,0,self.load_good))
            reward+=load.float()*(4*good.float()-10*slip.clamp(max=.2))
        finish_load=load&(self.stage_ticks>=self.timing.steps(self.timing.hold_s))
        required_valid=math.ceil(.9*self.timing.steps(self.timing.load_duration_s))
        successful=finish_load&(self.load_good>=60)&(self.load_valid_steps>=required_valid)&(self.max_slip<.01)&(self.max_rotation_slip<math.radians(15))
        self.reached[successful,3]=True;self.ever_reached[successful,3]=True;reward+=successful.float()*100
        unsupported=~supported
        if self.timing.recovery_enabled:unsupported|=height<.035
        self.lost_contact=torch.where(~unsupported,0,self.lost_contact+1)
        grip_lost=(self.stage>0)&(self.lost_contact>=self.timing.steps(self.timing.contact_grace_s))&(self.stage_ticks>60)
        if self.timing.recovery_enabled:
            home_xy=torch.tensor(self.spec['wrist_start_m'][:2],device=self.device)+self.scene.env_origins[:,:2]
            # Recovery's home and pickup poses must fit the Cartesian action box.
            out_of_reach=((tool[:,:2]-home_xy).abs()>self.pos_scale[:2]).any(-1)
            physical_failure=hard_termination|out_of_reach
            self.advance_recovery()
            retry=(pickup_failed|grip_lost)&~physical_failure&(self.recovery_mode==0)&(self.spent_ticks[:,0]<self.stage_limits[0])
            ids=retry.nonzero(as_tuple=False).flatten()
            if len(ids):self.begin_recovery(ids)
            drop=physical_failure
            done|=physical_failure
            reward-=20*(retry|physical_failure).float()
        else:
            drop=(self.stage>0)&((height<.035)|grip_lost)
            done|=pickup_failed|drop;reward-=20*(pickup_failed|drop).float()
        spent=self.spent_ticks.gather(1,self.stage[:,None]).squeeze(-1)
        timeout=(spent>=self.stage_limits[self.stage])&~finish_load
        done|=timeout|finish_load
        extra['time_outs']|=timeout
        ids=done.nonzero(as_tuple=False).flatten()
        for i in ids.cpu().tolist():
            self.completed_pose.append(dict(tabletop=bool(self.is_tabletop[i]),reached=self.ever_reached[i].cpu().tolist(),
                environment=i,episode_id=int(self.episode_id[i]),current_attempt_reached=self.reached[i].cpu().tolist(),
                success=bool(successful[i]),max_translation_slip_m=float(self.max_slip[i]),
                max_rotation_slip_degrees=float(torch.rad2deg(self.max_rotation_slip[i])),
                position_error_m=float(poserr[i]),orientation_error_degrees=float(torch.rad2deg(angerr[i])),
                final_waypoint=int(self.waypoint[i]),dropped=bool(drop[i]),stage=int(self.stage[i]),
                recovery_attempts=int(self.recovery_attempts[i]),recovery_successes=int(self.recovery_successes[i]),
                timed_out=bool(timeout[i] or self.episode_length_buf[i]>=self.max_episode_length),
                elapsed_seconds=float(self.episode_length_buf[i])*self.dt,stage_seconds=(self.spent_ticks[i].float()*self.dt).cpu().tolist()))
        extra['log'].update({'Pose/position_error_m':poserr.mean(),'Pose/orientation_error_deg':torch.rad2deg(angerr).mean(),
            'Pose/upright_reached':self.reached[:,1].float().mean(),'Pose/swing_reached':self.reached[:,2].float().mean(),
            'Pose/load_hold_success':self.reached[:,3].float().mean(),'Pose/supported':supported.float().mean()})
        extra['log']['Pose/recovering']=(self.recovery_mode>0).float().mean()
        if len(ids):extra['log']['Episode/pose_success']=successful[ids].float().mean()
        return reward,done,extra
