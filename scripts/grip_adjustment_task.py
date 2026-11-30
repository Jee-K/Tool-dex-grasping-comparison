"""Hammer: real pickup -> free grasp adjustment -> load test -> upright.

Only physical robot commands act on the grasp. External wrenches resist it.
In-hand motion during adjustment is allowed, without a finger-count target.
"""
import math
import torch
from grip_retention_task import GripRetentionEnv
from native_grasp_task import NativeGraspEnv
from continuous_pose_task import ContinuousPoseEnv
from cartesian_tabletop_task import qconj,qmul,qrot
from pose_reaching_math import rotation_error,relative_grasp_velocity,rotvec_quaternion
from grip_retention_math import upright_rotation_vector,rotation_goal
from grip_adjustment_math import test_load_wrench
from secure_grasp_metrics import contact_forces

class GripAdjustmentEnv(GripRetentionEnv):
    def __init__(self,*args,adjust_seconds=30.,load_seconds=10.,load_force=1.,load_torque=.02,**kwargs):
        super().__init__(*args,**kwargs)
        self.adjust_seconds=adjust_seconds;self.load_seconds=load_seconds
        self.load_force=load_force;self.load_torque=load_torque
        self.adjustment_passed=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.verifying=torch.zeros_like(self.adjustment_passed)
        self.adjustment_motion=torch.zeros(self.num_envs,device=self.device)
        self.rotation_good=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
        self.verify_good=torch.zeros_like(self.rotation_good)
        self.adjust_wrist_position=torch.zeros((self.num_envs,3),device=self.device)
        self.adjust_wrist_origin=self.adjust_wrist_position.clone()
        self.adjust_wrist_quaternion=torch.zeros((self.num_envs,4),device=self.device);self.adjust_wrist_quaternion[:,3]=1
        self.adjust_wrist_initial_quaternion=self.adjust_wrist_quaternion.clone()
        self.test_force=torch.zeros((self.num_envs,3),device=self.device);self.test_torque=torch.zeros_like(self.test_force)
        self.cfg.update(task='UR5eAbilityHammerGraspAdjustment-v1',
            stages=['pickup','grasp_adjustment','load_test','upright_and_verification'],
            adjustment_seconds=adjust_seconds,load_test_seconds=load_seconds,verification_seconds=5.,
            adjustment_hand_velocity_rad_s=.5,maintenance_hand_velocity_rad_s=.1,
            adjustment_wrist_velocity_m_s=.03,adjustment_wrist_velocity_rad_s=.4,
            adjustment_wrist_translation_limit_m=.06,adjustment_wrist_rotation_limit_degrees=45.,
            hand_correction_rate_rad_s=.5,external_loads=True,reward_version='adjust-load-upright-v1',
            phase_limits_seconds=[45.,adjust_seconds,load_seconds,60.],
            curriculum_note='Hammer only. Free in-hand adjustment precedes a static-arm load test and slow upright rotation.',
            adjustment_slip_allowed=True,grip_reference='recaptured after grasp adjustment',
            load_force_horizontal_n=load_force,load_force_downward_n=.5*load_force,load_torque_component_nm=load_torque,
            load_ramp_seconds=2.,load_arm_targets_fixed=True,finger_count_objective=False,
            observation_phases=['pickup','adjustment','load','upright'],
            success='real pickup, stable end of free adjustment, 10s load resistance, then upright and 5s verification')
        self.reset(torch.arange(self.num_envs,device=self.device))

    @torch.inference_mode()
    def reset(self,ids,randomize=True):
        super().reset(ids,randomize)
        if not hasattr(self,'adjustment_passed'):return
        self.adjustment_passed[ids]=False;self.verifying[ids]=False;self.adjustment_motion[ids]=0
        self.rotation_good[ids]=0;self.verify_good[ids]=0
        self.test_force[ids]=0;self.test_torque[ids]=0

    def capture_hold(self,ids,record_pickup=True):
        super().capture_hold(ids,record_pickup)
        if not hasattr(self,'adjust_wrist_position'):return
        wrist=self.robot.data.body_link_pose_w.torch[ids,self.wrist_id]
        self.adjust_wrist_position[ids]=wrist[:,:3];self.adjust_wrist_origin[ids]=wrist[:,:3]
        self.adjust_wrist_quaternion[ids]=wrist[:,3:];self.adjust_wrist_initial_quaternion[ids]=wrist[:,3:]

    def advance(self):
        if not hasattr(self,'adjustment_passed'):
            return NativeGraspEnv.advance(self)
        post=self.hold_captured&(self.stage>0)
        hand_ids=self.motor_ids[6:]
        # During load testing the arm cannot compensate for an insecure grip.
        static=post&((self.stage==2)|((self.stage==1)&(self.controller=='preserve')))
        rows=static.nonzero(as_tuple=False).flatten()
        if len(rows):self.target[rows[:,None],torch.tensor(self.arm_ids,device=self.device)[None,:]]=self.hold_targets[rows][:,self.arm_ids]
        if self.controller=='preserve':
            rows=post.nonzero(as_tuple=False).flatten()
            if len(rows):self.target[rows[:,None],torch.tensor(hand_ids,device=self.device)[None,:]]=self.hold_targets[rows][:,hand_ids]
        delta=(self.target[:,hand_ids]-self.previous_hand).abs().max(-1).values
        self.adjustment_motion+=delta*(self.stage==1)
        difference=(self.target[:,hand_ids]-self.hold_targets[:,hand_ids]).abs().max(-1).values
        self.maximum_target_change=torch.where(post,torch.maximum(self.maximum_target_change,difference),self.maximum_target_change)
        first=(self.stage==1)&(self.stage_ticks==0)
        self.handoff_change[first]=difference[first]
        # ContinuousPoseEnv clears its wrench composer each step. Add loads at
        # this boundary, after that clearing and before any physics substeps.
        elapsed=self.stage_ticks.float()*self.dt
        force,torque=test_load_wrench(elapsed,self.load_force,self.load_torque)
        loaded=self.stage==2
        self.test_force[:]=force*loaded[:,None];self.test_torque[:]=torque*loaded[:,None]
        if loaded.any():self.hammer.permanent_wrench_composer.add_forces_and_torques_index(self.test_force[:,None],self.test_torque[:,None],is_global=True)
        self.applied_load[:]=loaded
        NativeGraspEnv.advance(self)

    def step(self,actions):
        self.previous_hand[:]=self.target[:,self.motor_ids[6:]]
        command=actions.clone()
        # Post-pickup hand actions are velocities, allowing substantial changes
        # without tying the hand to a tiny residual around its original pinch.
        post=self.stage>0
        self.hand_anchor[post]=self.previous_hand[post]
        speed=torch.where(self.stage==1,.5,.1)
        command[post,6:]=actions[post,6:].clamp(-1,1)*(speed[post,None]*self.dt/.35)
        adjust=(self.stage==1)&(self.controller=='learned')
        if adjust.any():
            wrist=self.robot.data.body_link_pose_w.torch[:,self.wrist_id];tool=self.hammer.data.root_link_pose_w.torch
            desired=self.adjust_wrist_position+actions[:,:3].clamp(-1,1)*(.03*self.dt)
            offset=desired-self.adjust_wrist_origin
            offset*=.06/offset.norm(dim=-1,keepdim=True).clamp_min(.06)
            desired=self.adjust_wrist_origin+offset
            desired_q=qmul(rotvec_quaternion(actions[:,3:6].clamp(-1,1)*(.4*self.dt)),self.adjust_wrist_quaternion)
            rotation=rotation_error(self.adjust_wrist_initial_quaternion,desired_q)
            rotation*=math.radians(45)/rotation.norm(dim=-1,keepdim=True).clamp_min(math.radians(45))
            desired_q=qmul(rotvec_quaternion(rotation),self.adjust_wrist_initial_quaternion)
            self.adjust_wrist_position[adjust]=desired[adjust];self.adjust_wrist_quaternion[adjust]=desired_q[adjust]
            relative=qrot(qconj(wrist[:,3:]),tool[:,:3]-wrist[:,:3])
            relative_q=qmul(qconj(wrist[:,3:]),tool[:,3:])
            self.goal[adjust]=(desired+qrot(desired_q,relative))[adjust]
            self.goal_quat[adjust]=qmul(desired_q,relative_q)[adjust]
            command[adjust,:6]=0
        turning=(self.stage==3)&~self.verifying
        if turning.any():
            elapsed=self.stage_ticks.float()*self.dt
            length=self.goal_rotvec.norm(dim=-1,keepdim=True)
            travelled=(elapsed[:,None]*math.radians(self.rotation_speed)).minimum(length)
            pos,q=rotation_goal(self.pivot_position,self.pivot_offset,self.tool_to_wrist,self.initial_rotation_q,
                                self.goal_rotvec*travelled/length.clamp_min(1e-8))
            self.goal[turning]=pos[turning];self.goal_quat[turning]=q[turning]
        return ContinuousPoseEnv.step(self,command)

    def capture_load_reference(self,ids,wrist,tool,relative,relative_q):
        self.adjustment_passed[ids]=True;self.stage[ids]=2;self.stage_ticks[ids]=0
        self.reference_position[ids]=relative[ids];self.reference_quaternion[ids]=relative_q[ids]
        self.hold_targets[ids]=self.target[ids]
        self.goal[ids]=tool[ids,:3];self.goal_quat[ids]=tool[ids,3:]
        self.retention_max_slip[ids]=0;self.retention_max_angle[ids]=0
        self.retention_good[ids]=0;self.retention_contact[ids]=0;self.hold_failed[ids]=False
        self.lost_contact[ids]=0

    def _augment_step(self,actions,reward,done,extra):
        if not hasattr(self,'adjustment_passed'):return reward,done,extra
        hard=done.clone();self.stage_ticks+=1
        self.spent_ticks.scatter_add_(1,self.stage[:,None],torch.ones_like(self.stage[:,None]))
        self.pickup_ticks+=((self.stage==0)&(self.recovery_mode==0)).long()
        tool=self.hammer.data.root_link_pose_w.torch;wrist=self.robot.data.body_link_pose_w.torch[:,self.wrist_id]
        forces=contact_forces(self);supported=forces.sum(-1)>.1;height=tool[:,2]-self.start_height
        self.lost_contact=torch.where(supported,0,self.lost_contact+1)
        relative=qrot(qconj(wrist[:,3:]),tool[:,:3]-wrist[:,:3])
        relative_q=qmul(qconj(wrist[:,3:]),tool[:,3:])
        linear,angular=relative_grasp_velocity(wrist,self.robot.data.body_link_vel_w.torch[:,self.wrist_id],tool,self.hammer.data.root_link_vel_w.torch)
        corners=qrot(tool[:,None,3:],self.tool_corners[None].expand(self.num_envs,-1,-1))+tool[:,None,:3]
        clear=corners[:,:,2].min(-1).values>self.scene.env_origins[:,2]+.405
        quiet=clear&supported&(linear.norm(dim=-1)<.05)&(angular.norm(dim=-1)<.5)
        reward=-.01*self.pose_last.square().mean(-1)-.015*(forces-25).clamp_min(0).sum(-1)
        pickup=(self.stage==0)&(self.recovery_mode==0)
        reward+=pickup.float()*2*height.clamp(0,.12)/.12
        picked=pickup&(self.pickup_ticks>=900)&(height>=.08)&supported
        if picked.any():
            ids=picked.nonzero(as_tuple=False).flatten();self.ever_reached[ids,0]=True;self.capture_hold(ids);reward[ids]+=20
        if (self.recovery_mode>0).any():self.advance_recovery()
        retry=pickup&~picked&(self.pickup_ticks>=1080)&~hard&(self.spent_ticks[:,0]<2700)
        if retry.any():self.begin_recovery(retry.nonzero(as_tuple=False).flatten())
        adjust=self.stage==1
        # No pose-slip penalty in adjustment: moving within the hand is allowed.
        self.retention_good=torch.where(adjust&quiet,self.retention_good+1,0)
        reward+=adjust.float()*(quiet.float()+.5*supported.float())
        adjust_finished=adjust&(self.stage_ticks>=round(self.adjust_seconds/self.dt))
        adjust_ok=adjust_finished&(self.retention_good>=120)&~hard
        finished=adjust_finished&~adjust_ok
        if adjust_ok.any():
            ids=adjust_ok.nonzero(as_tuple=False).flatten();self.capture_load_reference(ids,wrist,tool,relative,relative_q);reward[ids]+=30
        slip=(relative-self.reference_position).norm(dim=-1)
        angle=rotation_error(self.reference_quaternion,relative_q).norm(dim=-1)
        testing=self.stage>=2
        self.retention_max_slip=torch.where(testing,torch.maximum(self.retention_max_slip,slip),self.retention_max_slip)
        self.retention_max_angle=torch.where(testing,torch.maximum(self.retention_max_angle,angle),self.retention_max_angle)
        stable=quiet&(slip<=.01)&(angle<=math.radians(15))
        self.hold_failed|=testing&(~clear|(slip>.01)|(angle>math.radians(15))|(self.lost_contact>=60))
        self.goal_hold=torch.where(testing&stable,self.goal_hold+1,0)
        self.retention_contact+=(testing&supported).long()
        load=self.stage==2
        reward+=load.float()*(2*stable.float()-10*slip.clamp(max=.2))
        load_finished=load&(self.stage_ticks>=round(self.load_seconds/self.dt))
        load_ok=load_finished&~self.hold_failed&(self.goal_hold>=60)&(self.retention_contact>=round(.9*self.load_seconds/self.dt))
        self.hold_passed|=load_ok;finished|=load_finished&~load_ok
        successful=load_ok&(self.rotation_degrees==0)
        finished|=successful
        if load_ok.any():
            ids=load_ok.nonzero(as_tuple=False).flatten();reward[ids]+=50;self.secure_samples.append(self.snapshot(ids))
            if self.rotation_degrees>0:
                self.stage[ids]=3;self.stage_ticks[ids]=0;self.goal_hold[ids]=0
                self.pivot_position[ids]=wrist[ids,:3];self.pivot_offset[ids]=relative[ids]
                self.tool_to_wrist[ids]=qmul(qconj(tool[ids,3:]),wrist[ids,3:]);self.initial_rotation_q[ids]=tool[ids,3:]
                self.goal[ids]=tool[ids,:3];self.goal_quat[ids]=tool[ids,3:]
                v=upright_rotation_vector(tool[ids,3:]);length=v.norm(dim=-1,keepdim=True)
                if self.rotation_degrees<90:v*=length.clamp(max=math.radians(self.rotation_degrees))/length.clamp_min(1e-8)
                self.goal_rotvec[ids]=v
        position_error,angle_error=self.pose_errors()
        turn=(self.stage==3)&~self.verifying
        reward+=turn.float()*(2*stable.float()-4*angle_error-10*position_error)
        ramp_done=self.stage_ticks.float()*self.dt>=self.goal_rotvec.norm(dim=-1)/math.radians(self.rotation_speed)
        reached=turn&ramp_done&stable&(position_error<.025)&(angle_error<math.radians(5))
        self.rotation_good=torch.where(reached,self.rotation_good+1,0)
        rotated=turn&(self.rotation_good>=60)
        if rotated.any():
            self.rotation_passed[rotated]=True;self.verifying[rotated]=True;self.stage_ticks[rotated]=0;self.goal_hold[rotated]=0;reward[rotated]+=50
        verify=(self.stage==3)&self.verifying
        self.verify_good=torch.where(verify&stable&(position_error<.025)&(angle_error<math.radians(5)),self.verify_good+1,0)
        verified=verify&(self.stage_ticks>=300)
        successful|=verified&~self.hold_failed&(self.verify_good>=300)
        finished|=verified
        drop=(self.stage>0)&(~clear|(self.lost_contact>=60))
        timeout=((self.stage==0)&(self.spent_ticks[:,0]>=2700))|((self.stage==3)&~self.verifying&(self.stage_ticks>=3600))
        done|=finished|drop|timeout
        reward+=successful.float()*100-20*(hard|drop).float()
        for i in done.nonzero(as_tuple=False).flatten().cpu().tolist():
            self.test_records.append(dict(environment=i,episode_id=int(self.episode_id[i]),tabletop=bool(self.is_tabletop[i]),
                pickup=bool(self.ever_reached[i,0]),adjustment_passed=bool(self.adjustment_passed[i]),hold_passed=bool(self.hold_passed[i]),
                rotation_passed=bool(self.rotation_passed[i]),success=bool(successful[i]),
                max_translation_slip_m=float(self.retention_max_slip[i]),max_rotation_slip_degrees=float(torch.rad2deg(self.retention_max_angle[i])),
                handoff_target_change_rad=float(self.handoff_change[i]),maximum_finger_target_change_rad=float(self.maximum_target_change[i]),
                adjustment_joint_travel_rad=float(self.adjustment_motion[i]),elapsed_seconds=float(self.episode_length_buf[i])*self.dt,
                hard_failure=bool(hard[i]),timed_out=bool(timeout[i])))
        extra['log'].update({'Adjustment/passed':self.adjustment_passed.float().mean(),'Adjustment/load_passed':self.hold_passed.float().mean(),
                            'Adjustment/upright_passed':self.rotation_passed.float().mean()})
        if done.any():extra['log']['Episode/adjustment_success']=successful[done].float().mean()
        return reward,done,extra
