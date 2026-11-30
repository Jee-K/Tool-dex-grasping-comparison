"""Bounded physical grasp search: fixed UR5e reset, actual flat table and hammer.

Diagnostic commands are not a learned-policy result. Objects are never attached,
actuated or repositioned after reset. Successful trials can supply demonstrations.
"""
import argparse,json,os,sys
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--num-envs',type=int,default=128);p.add_argument('--seed',type=int,default=1)
p.add_argument('--output',type=Path,required=True);p.add_argument('--preset',type=Path)
p.add_argument('--randomize',action='store_true')
p.add_argument('--grip-grid',action='store_true')
p.add_argument('--goal-feedback',action='store_true')
p.add_argument('--record-demonstrations',action='store_true')
p.add_argument('--absolute',action='store_true')
add_launcher_args(p);args=p.parse_args()
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
import isaaclab.sim as su
from native_grasp_task import NativeGraspEnv,HAND_R,ARM_JOINTS,HAND_MOTORS
from ur5_kinematics import UR5Kinematics

def main():
    args.output.mkdir(parents=True,exist_ok=True)
    cfg=su.SimulationCfg(device=args.device,dt=1/240,render_interval=4)
    with launch_simulation(cfg,args):
        sim=su.SimulationContext(cfg)
        e=NativeGraspEnv(sim,args.num_envs,args.seed,goal_xy_range=.03 if args.record_demonstrations else 0.,goal_height_range=(.10,.14) if args.record_demonstrations else (.12,.12),scene='tabletop',hammer_yaw_range=180,improved=args.record_demonstrations,arm_control='absolute' if args.absolute else 'increment')
        ids=torch.arange(e.num_envs,device=e.device);e.reset(ids,randomize=args.randomize)
        for _ in range(45):e.advance()
        initial=e.hammer.data.root_link_pose_w.torch.clone();local=initial[:,:3]-e.scene.env_origins
        if not args.record_demonstrations:e.start_height[:]=initial[:,2];e.goal[:]=initial[:,:3];e.goal[:,2]+=.12
        rng=qmc.LatinHypercube(d=7,seed=args.seed);x=rng.random(e.num_envs)
        lo=np.array([-.06,-.005,.065,-1.5,.65,-2.05,.05]);hi=np.array([.025,.075,.15,1.5,1.4,-.5,1.4])
        params=lo+x*(hi-lo)
        # Include the previous supported-grasp geometry and tight top-down pinch.
        params[0]=[-.025,.03,.105,0.,1.35,-1.1,.65]
        if args.preset:
            preset=json.loads(args.preset.read_text());params=np.tile(preset['parameters'],(e.num_envs,1))
        preload=np.tile(preset.get('grip_preload',[0.,0.,0.]) if args.preset else [0.,0.,0.],(e.num_envs,1))
        if args.grip_grid:
            grid=[(f,t,c) for f in (0.,.05,.10,.18,.28) for t in (0.,.05,.10,.2,.35) for c in (-.05,0.,.05)]
            preload=np.array([grid[i%len(grid)] for i in range(e.num_envs)])
        kin=UR5Kinematics();home=e.home.cpu().numpy();grasp=[];above=[];lift=[];valid=[]
        for i,a in enumerate(params):
            yaw=Rotation.from_quat(initial[i,3:].cpu().numpy()).as_euler('xyz')[2]-np.pi/2
            R=Rotation.from_euler('z',yaw).as_matrix()@HAND_R@Rotation.from_euler('xyz',[a[3],a[7] if len(a)>7 else 0.,a[8] if len(a)>8 else 0.]).as_matrix()
            pos=local[i].cpu().numpy()-R@a[:3]
            seed=home[i,e.arm_ids]
            try:
                g=kin.inverse(pos,R,seed);g=seed+(g-seed+np.pi)%(2*np.pi)-np.pi
                ap=kin.inverse(pos+np.array([0,0,.12]),R,g);ap=g+(ap-g+np.pi)%(2*np.pi)-np.pi
                li=kin.inverse(pos+np.array([0,0,.12]),R,g);li=g+(li-g+np.pi)%(2*np.pi)-np.pi
                ok=all(np.all(z>e.lower[e.arm_ids].cpu().numpy()) and np.all(z<e.upper[e.arm_ids].cpu().numpy()) for z in (g,ap,li))
            except RuntimeError:g=ap=li=seed;ok=False
            grasp.append(g);above.append(ap);lift.append(li);valid.append(ok)
        grasp=torch.tensor(np.array(grasp),device=e.device,dtype=torch.float32)
        above=torch.tensor(np.array(above),device=e.device,dtype=torch.float32)
        lift=torch.tensor(np.array(lift),device=e.device,dtype=torch.float32)
        start=e.home.clone();pre=start.clone();close=start.clone()
        for f in ('index','middle','ring','pinky'):
            j=e.names.index(f+'_mcp');pre[:,j]=torch.tensor(np.maximum(.02,params[:,4]-.12),device=e.device)
            close[:,j]=torch.tensor(np.minimum(1.4,params[:,4]+preload[:,0]),device=e.device)
        pre[:,e.names.index('thumb_cmc')]=torch.tensor(params[:,5],device=e.device)
        pre[:,e.names.index('thumb_mcp')]=torch.tensor(np.maximum(.02,params[:,6]-.12),device=e.device)
        close[:,e.names.index('thumb_cmc')]=torch.tensor(np.clip(params[:,5]+preload[:,2],-2.08,-.01),device=e.device)
        close[:,e.names.index('thumb_mcp')]=torch.tensor(np.minimum(1.4,params[:,6]+preload[:,1]),device=e.device)
        held=torch.zeros(e.num_envs,device=e.device,dtype=torch.long);peak=held.clone();rise=torch.zeros(e.num_envs,device=e.device)
        poses=[];objects=[];joints=[];targets=[];goals=[];forces=[]
        correction=torch.zeros((e.num_envs,6),device=e.device)
        observations=[];expert_actions=[]
        for step in range(900):
            if args.record_demonstrations:
                observations.append(e.get_observations()['policy'].cpu().numpy())
                previous_target=e.target.clone()
            if step<180:
                t=min(1.,step/150);e.target[:]=start+(pre-start)*t
                e.target[:,e.arm_ids]=start[:,e.arm_ids]+t*(above-start[:,e.arm_ids])
            elif step<360:
                t=(step-180)/180;e.target[:]=pre;e.target[:,e.arm_ids]=above+t*(grasp-above)
            elif step<480:
                t=min(1.,(step-360)/90);e.target[:]=pre+t*(close-pre);e.target[:,e.arm_ids]=grasp
            else:
                t=min(1.,(step-480)/150);e.target[:]=close;e.target[:,e.arm_ids]=grasp+t*(lift-grasp)
            if args.goal_feedback and step>=630:
                po,wr,th,fi,h,_=e.measurements()
                error=(2.*(e.goal-po[:,:3])-.8*e.hammer.data.root_vel_w.torch[:,:3]).clamp(-.08,.08)
                error*=((h>.04)&(th>.05)&(fi>.05))[:,None]
                base_dofs=e.robot.num_base_dofs
                jacobi_body=e.wrist_id-(0 if base_dofs else 1)
                J=e.robot.data.body_link_jacobian_w.torch[:,jacobi_body,:,:][:,:,[base_dofs+i for i in e.arm_ids]]
                if step==630:
                    numerical=kin.jacobian(e.robot.data.joint_pos.torch[0,e.arm_ids].cpu().numpy())
                    print('Wrist Jacobian shape/base DOFs:',tuple(e.robot.data.body_link_jacobian_w.shape),base_dofs,'maximum numerical-FK disagreement:',float(np.max(np.abs(J[0].cpu().numpy()-numerical))),flush=True)
                twist=torch.cat((error,torch.zeros_like(error)),dim=-1)
                eye=torch.eye(6,device=e.device).expand(e.num_envs,-1,-1)
                dq=(J.transpose(1,2)@torch.linalg.solve(J@J.transpose(1,2)+.0004*eye,twist[:,:,None])).squeeze(-1)
                correction+=(dq*e.dt).clamp(-.005,.005)
                e.target[:,e.arm_ids]+=correction
            if args.record_demonstrations:
                arm_actions=(e.target[:,e.arm_ids]-previous_target[:,e.arm_ids])/(.5*e.dt)
                if args.absolute:arm_actions=(e.target[:,e.arm_ids]-e.home[:,e.arm_ids])/e.arm_window
                hand_ids=e.motor_ids[6:]
                hand_actions=2*(e.target[:,hand_ids]-e.lower[hand_ids])/(e.upper[hand_ids]-e.lower[hand_ids])-1
                expert_action=torch.cat((arm_actions,hand_actions),-1).clamp(-1,1)
                # Exactly reproduce the learned controller's target-rate limits.
                e.target[:]=previous_target
                if args.absolute:
                    arm_desired=e.home[:,e.arm_ids]+expert_action[:,:6]*e.arm_window
                    e.target[:,e.arm_ids]+=(arm_desired-e.target[:,e.arm_ids]).clamp(-.5*e.dt,.5*e.dt)
                else:e.target[:,e.arm_ids]+=expert_action[:,:6]*.5*e.dt
                desired=e.lower[hand_ids]+(expert_action[:,6:]+1)*.5*(e.upper[hand_ids]-e.lower[hand_ids])
                e.target[:,hand_ids]+=(desired-e.target[:,hand_ids]).clamp(-1.5*e.dt,1.5*e.dt)
                e.target[:,e.arm_ids]=e.home[:,e.arm_ids]+(e.target[:,e.arm_ids]-e.home[:,e.arm_ids]).clamp(-e.arm_window,e.arm_window)
                expert_actions.append(expert_action.cpu().numpy());e.last_actions[:]=expert_action
            e.advance()
            if args.record_demonstrations:e.episode_length_buf+=1
            po,wr,th,fi,h,stable=e.measurements();held=torch.where(stable,held+1,0);peak=torch.maximum(peak,held);rise=torch.maximum(rise,h)
            if step%6==0:
                b=e.robot.data.body_link_pose_w.torch.clone();b[:,:,:3]-=e.scene.env_origins[:,None,:]
                o=po.clone();o[:,:3]-=e.scene.env_origins
                poses.append(b.cpu().numpy());objects.append(o.cpu().numpy());joints.append(e.robot.data.joint_pos.torch.cpu().numpy().copy());targets.append(e.target.cpu().numpy().copy())
                goals.append((e.goal-e.scene.env_origins).cpu().numpy());forces.append(torch.stack([th,fi],-1).cpu().numpy())
            if step%120==0:print('step',step,'max rise',float(rise.max()),'opposing',int(((th>.05)&(fi>.05)).sum()),'longest hold',float(peak.max())/60,flush=True)
        success=(peak>=60).cpu().numpy()&np.array(valid);best=int(peak.argmax())
        result={'parameters':params[best].tolist(),'grip_preload':preload[best].tolist(),'all_preloads':preload.tolist(),'best_candidate':best,'successes':int(success.sum()),'candidates':e.num_envs,
            'success_ids':np.flatnonzero(success).tolist(),'retention_s':(peak.float()/60).cpu().tolist(),'rise_m':rise.cpu().tolist(),
            'valid_ik':valid,'all_parameters':params.tolist(),'diagnostic_only':True,'tool_attachment':False,'tabletop':True}
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        if args.record_demonstrations and success.any():
            np.savez_compressed(args.output/'demonstrations.npz',observations=np.array(observations)[:,success].reshape(-1,68),actions=np.array(expert_actions)[:,success].reshape(-1,12),successful_trajectories=int(success.sum()),arm_control='absolute' if args.absolute else 'increment')
        np.savez_compressed(args.output/'replay.npz',body_poses=poses,object_poses=objects,joint_positions=joints,targets=targets,goals=goals,forces=forces,
            heights=np.array(objects)[:,:,2]-initial[:,2].cpu().numpy(),body_names=e.robot.body_names,joint_names=e.names,fps=10)
        print('RESULT',result['successes'],'best',best,'params',result['parameters'],flush=True)
        sys.stdout.flush();os._exit(0)
if __name__=='__main__':main()
