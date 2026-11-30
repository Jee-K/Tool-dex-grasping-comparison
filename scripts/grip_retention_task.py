"""Actual pickup -> 10s static retention -> slow small rotation -> verification.

Training held states must come from real pickup rollouts, never geometry starts.
Evaluation always identifies whether pickup happened in this trial. No grasp
attachment or object reset is used between pickup, hold and rotation.
"""
import math
import numpy as np
import torch
from pathlib import Path
from continuous_pose_task import ContinuousPoseEnv
from cartesian_tabletop_task import qconj,qmul,qrot
from pose_reaching_math import rotation_error,relative_grasp_velocity
from grip_retention_math import upright_rotation_vector,rotation_goal
from secure_grasp_metrics import contact_forces

class GripRetentionEnv(ContinuousPoseEnv):
    def __init__(self,sim,num_envs,seed,states_path,reset_mode='tabletop',controller='preserve',rotation_degrees=0.,rotation_speed=10.):
        super().__init__(sim,num_envs,seed,states_path,reset_mode,90.,25.,False,True,'long')
        self.controller=controller;self.rotation_degrees=rotation_degrees;self.rotation_speed=rotation_speed
        n=num_envs;d=self.device
        self.hold_targets=self.target.clone();self.previous_hand=self.target[:,self.motor_ids[6:]].clone()
        self.reference_position=torch.zeros((n,3),device=d);self.reference_quaternion=torch.zeros((n,4),device=d);self.reference_quaternion[:,3]=1
        self.hold_failed=torch.zeros(n,dtype=torch.bool,device=d);self.hold_passed=self.hold_failed.clone()
        self.rotation_passed=self.hold_failed.clone();self.hold_captured=self.hold_failed.clone()
        self.retention_good=torch.zeros(n,dtype=torch.long,device=d);self.retention_contact=self.retention_good.clone()
        self.retention_max_slip=torch.zeros(n,device=d);self.retention_max_angle=torch.zeros(n,device=d)
        self.maximum_target_change=torch.zeros(n,device=d);self.handoff_change=torch.zeros(n,device=d)
        self.pivot_position=torch.zeros((n,3),device=d);self.pivot_offset=self.pivot_position.clone()
        self.tool_to_wrist=self.reference_quaternion.clone();self.initial_rotation_q=self.reference_quaternion.clone()
        self.goal_rotvec=self.pivot_position.clone();self.test_records=[];self.pickup_samples=[];self.secure_samples=[]
        self.sampled_pickup=torch.zeros(n,dtype=torch.bool,device=d)
        self.tool_corners=self.collision_corners()
        self.cfg.update(task='UR5eAbilityPickupRetention-v1',controller=controller,
            stages=['pickup','static_hold_10s','slow_reorientation','verification_hold'],
            hold_test_seconds=10.,verification_seconds=5.,rotation_degrees=rotation_degrees,rotation_speed_degrees_per_s=rotation_speed,
            hand_correction_rate_rad_s=.25,grip_reference='actual pickup motor targets',
            no_position_goal_jump=True,training_starts=reset_mode,
            success='retain actual pickup for 10s without table support or >1cm/15deg slip, then pass the requested rotation and verification')
        self.reset(torch.arange(n,device=d))

    def collision_corners(self):
        root=Path(__file__).resolve().parents[1]/'vendor/simtoolreal/assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer_collision'
        points=[]
        for file in sorted(root.glob('decomp_*.obj')):
            vertices=np.array([[float(v) for v in line.split()[1:4]] for line in file.read_text().splitlines() if line.startswith('v ')])
            lo=vertices.min(0);hi=vertices.max(0)
            points.extend([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        return torch.tensor(points,device=self.device,dtype=torch.float32)

    @torch.inference_mode()
    def reset(self,ids,randomize=True):
        super().reset(ids,randomize)
        if not hasattr(self,'hold_captured'):return
        self.hold_targets[ids]=self.target[ids];self.previous_hand[ids]=self.target[ids][:,self.motor_ids[6:]]
        self.hold_captured[ids]=False;self.hold_failed[ids]=False;self.hold_passed[ids]=False;self.rotation_passed[ids]=False
        self.retention_good[ids]=0;self.retention_contact[ids]=0
        self.retention_max_slip[ids]=0;self.retention_max_angle[ids]=0
        self.maximum_target_change[ids]=0;self.handoff_change[ids]=0;self.sampled_pickup[ids]=False
        held=ids[self.stage[ids]>0]
        if len(held):self.capture_hold(held,record_pickup=False)

    def snapshot(self,ids):
        tool=self.hammer.data.root_link_pose_w.torch[ids].clone();tool[:,:3]-=self.scene.env_origins[ids]
        return dict(joint_positions=self.robot.data.joint_pos.torch[ids].cpu().numpy().copy(),
            joint_velocities=self.robot.data.joint_vel.torch[ids].cpu().numpy().copy(),joint_targets=self.target[ids].cpu().numpy().copy(),
            object_poses=tool.cpu().numpy(),object_velocities=self.hammer.data.root_link_vel_w.torch[ids].cpu().numpy().copy(),
            goals=(self.goal[ids]-self.scene.env_origins[ids]).cpu().numpy().copy(),
            lifted=np.ones(len(ids),dtype=bool),forces=contact_forces(self)[ids].cpu().numpy().copy(),
            state_origin=np.full(len(ids),'actual_pickup'))

    def capture_hold(self,ids,record_pickup=True):
        wrist=self.robot.data.body_link_pose_w.torch[ids,self.wrist_id];tool=self.hammer.data.root_link_pose_w.torch[ids]
        self.hold_targets[ids]=self.target[ids];self.hand_anchor[ids]=self.target[ids][:,self.motor_ids[6:]]
        self.previous_hand[ids]=self.hand_anchor[ids];self.hold_captured[ids]=True
        self.reference_position[ids]=qrot(qconj(wrist[:,3:]),tool[:,:3]-wrist[:,:3])
        self.reference_quaternion[ids]=qmul(qconj(wrist[:,3:]),tool[:,3:])
        self.goal[ids]=tool[:,:3];self.goal_quat[ids]=tool[:,3:]
        self.stage[ids]=1;self.stage_ticks[ids]=0;self.goal_hold[ids]=0;self.best_distance[ids]=0
        if record_pickup:
            fresh=ids[~self.sampled_pickup[ids]]
            if len(fresh):self.pickup_samples.append(self.snapshot(fresh));self.sampled_pickup[fresh]=True

    def advance(self):
        if hasattr(self,'hold_captured'):
            post=self.hold_captured&(self.stage>0)
            static=post&(self.stage==1)
            hand_ids=self.motor_ids[6:]
            if self.controller=='preserve':
                self.target[static[:,None].expand_as(self.target)]=self.hold_targets[static[:,None].expand_as(self.target)]
                rows=post.nonzero(as_tuple=False).flatten()
                if len(rows):self.target[rows[:,None],torch.tensor(hand_ids,device=self.device)[None,:]]=self.hold_targets[rows][:,hand_ids]
            elif self.controller=='learned':
                rows=static.nonzero(as_tuple=False).flatten()
                if len(rows):self.target[rows[:,None],torch.tensor(self.arm_ids,device=self.device)[None,:]]=self.hold_targets[rows][:,self.arm_ids]
                desired=self.previous_hand+(self.target[:,hand_ids]-self.previous_hand).clamp(-.25*self.dt,.25*self.dt)
                rows=post.nonzero(as_tuple=False).flatten()
                if len(rows):self.target[rows[:,None],torch.tensor(hand_ids,device=self.device)[None,:]]=desired[rows]
            difference=(self.target[:,hand_ids]-self.hold_targets[:,hand_ids]).abs().max(-1).values
            self.maximum_target_change=torch.where(post,torch.maximum(self.maximum_target_change,difference),self.maximum_target_change)
            first=static&(self.stage_ticks==0)
            self.handoff_change[first]=difference[first]
        super().advance()

    def step(self,actions):
        self.previous_hand[:]=self.target[:,self.motor_ids[6:]]
        turn=self.stage==2
        if turn.any():
            elapsed=self.stage_ticks.float()*self.dt
            length=self.goal_rotvec.norm(dim=-1,keepdim=True)
            travelled=(elapsed[:,None]*math.radians(self.rotation_speed)).minimum(length)
            v=self.goal_rotvec*(travelled/length.clamp_min(1e-8))
            pos,quat=rotation_goal(self.pivot_position,self.pivot_offset,self.tool_to_wrist,self.initial_rotation_q,v)
            self.goal[turn]=pos[turn];self.goal_quat[turn]=quat[turn]
        return super().step(actions)

    def _augment_step(self,actions,reward,done,extra):
        if not hasattr(self,'hold_captured'):return reward,done,extra
        hard=done.clone();self.stage_ticks+=1
        self.spent_ticks.scatter_add_(1,self.stage[:,None],torch.ones_like(self.stage[:,None]))
        self.pickup_ticks+=((self.stage==0)&(self.recovery_mode==0)).long()
        tool=self.hammer.data.root_link_pose_w.torch;wrist=self.robot.data.body_link_pose_w.torch[:,self.wrist_id]
        forces=contact_forces(self);supported=forces.sum(-1)>.1;height=tool[:,2]-self.start_height
        self.lost_contact=torch.where(supported,0,self.lost_contact+1)
        error_pos,error_angle=self.pose_errors();distance=error_pos+.1*error_angle
        progress=(self.best_distance-distance).clamp_min(0);self.best_distance=torch.minimum(self.best_distance,distance)
        reward=100*progress-.01*self.pose_last.square().mean(-1)-.015*(forces-25).clamp_min(0).sum(-1)
        pickup=(self.stage==0)&(self.recovery_mode==0)
        reward+=pickup.float()*2*height.clamp(0,.12)/.12
        mature=pickup&(self.pickup_ticks>=900)
        picked=mature&(height>=.08)&supported
        if picked.any():
            ids=picked.nonzero(as_tuple=False).flatten();self.ever_reached[ids,0]=True;self.capture_hold(ids)
            self.recovery_successes[ids]+=(self.recovery_attempts[ids]>0).long();reward[ids]+=20
        if (self.recovery_mode>0).any():self.advance_recovery()
        retry=pickup&~picked&(self.pickup_ticks>=1080)&~hard&(self.spent_ticks[:,0]<2700)
        if retry.any():self.begin_recovery(retry.nonzero(as_tuple=False).flatten())
        post=self.hold_captured&(self.stage>0)
        relative=qrot(qconj(wrist[:,3:]),tool[:,:3]-wrist[:,:3])
        relative_q=qmul(qconj(wrist[:,3:]),tool[:,3:])
        slip=(relative-self.reference_position).norm(dim=-1)
        angle=rotation_error(self.reference_quaternion,relative_q).norm(dim=-1)
        self.retention_max_slip=torch.where(post,torch.maximum(self.retention_max_slip,slip),self.retention_max_slip)
        self.retention_max_angle=torch.where(post,torch.maximum(self.retention_max_angle,angle),self.retention_max_angle)
        corners=qrot(tool[:,None,3:],self.tool_corners[None].expand(self.num_envs,-1,-1))+tool[:,None,:3]
        clear=corners[:,:,2].min(-1).values>self.scene.env_origins[:,2]+.405
        linear,angular=relative_grasp_velocity(wrist,self.robot.data.body_link_vel_w.torch[:,self.wrist_id],tool,self.hammer.data.root_link_vel_w.torch)
        stable=clear&supported&(slip<=.01)&(angle<=math.radians(15))&(linear.norm(dim=-1)<.05)&(angular.norm(dim=-1)<.5)
        violation=~clear|(slip>.01)|(angle>math.radians(15))|(self.lost_contact>=60)
        self.hold_failed|=post&violation
        self.retention_good=torch.where(post&stable,self.retention_good+1,0)
        self.retention_contact+=(post&supported).long()
        hold=self.stage==1;reward+=hold.float()*(1.5*stable.float()-10*slip.clamp(max=.2))
        hold_finished=hold&(self.stage_ticks>=600)
        hold_ok=hold_finished&~self.hold_failed&(self.retention_good>=60)&(self.retention_contact>=540)
        self.hold_passed|=hold_ok
        finished=hold_finished.clone();successful=hold_ok&(self.rotation_degrees==0)
        if hold_ok.any():
            ids=hold_ok.nonzero(as_tuple=False).flatten();self.secure_samples.append(self.snapshot(ids));reward[ids]+=50
            if self.rotation_degrees>0:
                self.stage[ids]=2;self.stage_ticks[ids]=0;self.goal_hold[ids]=0;finished[ids]=False
                self.pivot_position[ids]=wrist[ids,:3];self.pivot_offset[ids]=relative[ids]
                self.tool_to_wrist[ids]=qmul(qconj(tool[ids,3:]),wrist[ids,3:]);self.initial_rotation_q[ids]=tool[ids,3:]
                v=upright_rotation_vector(tool[ids,3:]);length=v.norm(dim=-1,keepdim=True)
                if self.rotation_degrees<90:v*=length.clamp(max=math.radians(self.rotation_degrees))/length.clamp_min(1e-8)
                self.goal_rotvec[ids]=v;self.best_distance[ids]=0
        turning=self.stage==2
        # Dense pose error is necessary while the target is ramping: a running
        # minimum initialized at the measured grasp cannot reward later turns.
        reward+=turning.float()*(2*stable.float()-4*error_angle-10*error_pos)
        length=self.goal_rotvec.norm(dim=-1)
        ramp_done=self.stage_ticks.float()*self.dt>=length/math.radians(self.rotation_speed)
        on_goal=(error_pos<.025)&(error_angle<math.radians(5))&stable
        self.goal_hold=torch.where(turning&ramp_done&on_goal,self.goal_hold+1,0)
        rotated=turning&(self.goal_hold>=60)
        if rotated.any():
            ids=rotated.nonzero(as_tuple=False).flatten();self.rotation_passed[ids]=True
            self.stage[ids]=3;self.stage_ticks[ids]=0;self.retention_good[ids]=0;reward[ids]+=50
        verifying=self.stage==3;reward+=verifying.float()*2*stable.float()
        verify_finished=verifying&(self.stage_ticks>=300)
        successful|=verify_finished&~self.hold_failed&(self.retention_good>=60)
        finished|=verify_finished
        timeout=((self.stage==0)&(self.spent_ticks[:,0]>=2700))|((self.stage==2)&(self.stage_ticks>=3600))
        rotation_failure=turning&((self.lost_contact>=60)|~clear)
        done|=finished|timeout|rotation_failure
        reward+=successful.float()*100-20*(hard|rotation_failure).float()
        for i in done.nonzero(as_tuple=False).flatten().cpu().tolist():
            self.test_records.append(dict(environment=i,episode_id=int(self.episode_id[i]),tabletop=bool(self.is_tabletop[i]),
                pickup=bool(self.ever_reached[i,0]),hold_passed=bool(self.hold_passed[i]),rotation_passed=bool(self.rotation_passed[i]),success=bool(successful[i]),
                max_translation_slip_m=float(self.retention_max_slip[i]),max_rotation_slip_degrees=float(torch.rad2deg(self.retention_max_angle[i])),
                handoff_target_change_rad=float(self.handoff_change[i]),maximum_finger_target_change_rad=float(self.maximum_target_change[i]),
                elapsed_seconds=float(self.episode_length_buf[i])*self.dt,hard_failure=bool(hard[i]),timed_out=bool(timeout[i])))
        extra['log'].update({'Retention/hold_passed':self.hold_passed.float().mean(),'Retention/rotation_passed':self.rotation_passed.float().mean(),
            'Retention/slip_m':slip[post].mean() if post.any() else torch.tensor(0.,device=self.device)})
        if done.any():extra['log']['Episode/retention_success']=successful[done].float().mean()
        return reward,done,extra
