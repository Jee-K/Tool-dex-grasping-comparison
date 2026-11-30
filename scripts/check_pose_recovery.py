"""Physical integration check: release a tool onto the table and reapproach it.

This is a diagnostic, not a learned-policy performance evaluation. It explicitly
opens the fingers to cause a real release; no object poses are changed afterward.
"""
import argparse,json,os,sys
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=4)
add_launcher_args(p);a=p.parse_args()
import torch
import isaaclab.sim as su
from continuous_pose_task import ContinuousPoseEnv

ROOT=Path(__file__).resolve().parents[1]
def main():
    a.output.mkdir(parents=True,exist_ok=True)
    cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=4)
    with launch_simulation(cfg,a):
        sim=su.SimulationContext(cfg)
        e=ContinuousPoseEnv(sim,a.num_envs,719,ROOT/'artifacts/secure-grasp/curriculum-mixed-v1.npz',reset_mode='held')
        initial_ids=e.episode_id.clone();initial_clock=e.episode_length_buf.clone()
        object_writes=[];joint_writes=[]
        original_object=e.hammer.write_root_pose_to_sim_index;original_joints=e.robot.write_joint_state_to_sim_index
        def track_object(*args,**kwargs):object_writes.append(True);return original_object(*args,**kwargs)
        def track_joints(*args,**kwargs):joint_writes.append(True);return original_joints(*args,**kwargs)
        e.hammer.write_root_pose_to_sim_index=track_object;e.robot.write_joint_state_to_sim_index=track_joints
        observed_grace=False;observed_recovery=False;resumed=torch.zeros(e.num_envs,device=e.device,dtype=torch.bool)
        snapshots=[]
        for step in range(1800):
            if not observed_recovery:
                # Keep the arm at its real cached pose; physically open the hand.
                e.target[:,e.motor_ids[6:]]=e.legacy_home[:,e.motor_ids[6:]]
                e.advance();e.episode_length_buf+=1
                extra={'log':{},'time_outs':torch.zeros(e.num_envs,device=e.device,dtype=torch.bool)}
                _,done,_=e._augment_step(torch.zeros_like(e.pose_last),torch.zeros(e.num_envs,device=e.device),torch.zeros(e.num_envs,device=e.device,dtype=torch.bool),extra)
                if (e.lost_contact>=6).any() and not e.recovery_attempts.any():observed_grace=True
                assert not done.any(),'A table release should not immediately terminate the episode'
                observed_recovery=bool((e.recovery_mode>0).any())
            else:
                previous=e.recovery_mode.clone()
                e.step(torch.zeros_like(e.pose_last))
                resumed|=(previous>0)&(e.recovery_mode==0)
            assert torch.equal(e.episode_id,initial_ids),'Recovery reset an episode'
            assert not object_writes and not joint_writes,'Recovery teleported a tool or robot state'
            if step%60==0:
                snapshot=dict(step=step,lost_contact=e.lost_contact.cpu().tolist(),recovery_mode=e.recovery_mode.cpu().tolist(),
                    pickup_clock=e.pickup_ticks.cpu().tolist(),episode_clock=e.episode_length_buf.cpu().tolist())
                snapshots.append(snapshot);print('Recovery check',snapshot,flush=True)
            if resumed.any():break
        assert observed_grace,'The 0.1-second contact gap was not tolerated'
        assert observed_recovery,'Recovery never began'
        assert resumed.any(),'No robot completed its physical return and reapproach preparation'
        assert (e.episode_length_buf>initial_clock).all()
        assert (e.pickup_ticks[resumed]==0).all(),'The retry did not restart its 15-second pickup clock'
        report=dict(passed=True,contact_grace_verified=True,physical_recovery_verified=True,
            object_pose_writes_during_trial=len(object_writes),robot_state_teleports_during_trial=len(joint_writes),
            episode_id_unchanged=True,resumed_environments=resumed.cpu().tolist(),timing=e.timing.config(),snapshots=snapshots)
        (a.output/'recovery-validation.json').write_text(json.dumps(report,indent=2)+'\n')
        print('RECOVERY VALIDATION PASSED',flush=True);sys.stdout.flush();os._exit(0)

if __name__=='__main__':main()
