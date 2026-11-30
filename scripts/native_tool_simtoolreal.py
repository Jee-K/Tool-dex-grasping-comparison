"""Native KUKA/Sharpa policy on the airborne benchmark, using the authors' Isaac Sim port."""
import argparse
import json
import os
import re
from pathlib import Path
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--tool',required=True)
p.add_argument('--seed',type=int,default=81)
p.add_argument('--limit',type=int,default=32)
p.add_argument('--phase',choices=['hold','load'],default='hold')
p.add_argument('--source-trial',type=int)
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
args.headless=True
app=AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pxr import PhysxSchema, Usd, UsdPhysics
import isaacsimenvs
from isaacsimenvs.tasks.simtoolreal import simtoolreal_env
from isaacsimenvs.tasks.simtoolreal.simtoolreal_env_cfg import SimToolRealEnvCfg
from isaacsimenvs.tasks.simtoolreal.utils.obs_utils import compute_intermediate_values
from deployment.rl_player import RlPlayer
from grasp_robustness_protocol import conditions,wrench
from native_tool_metrics import score,load_settle

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'vendor/simtoolreal'
os.chdir(REPO)
OUT=ROOT/'artifacts/native-tool-baselines-v1/physics/simtoolreal'/str(args.seed)/args.tool
asset=next(a for a in json.loads((ROOT/'artifacts/tool-assets-v3/manifest.json').read_text()) if a['name']==args.tool)
TABLE=.53
height=TABLE-asset['bounds_m'][0][2]
n=args.limit if args.phase=='hold' else len(conditions())
def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(path)

def with_contact_reports(e):
    original(e)
    for i in range(e.num_envs):
        root=e.sim.stage.GetPrimAtPath(f'/World/envs/env_{i}/Object')
        bodies=[x for x in Usd.PrimRange(root) if x.HasAPI(UsdPhysics.RigidBodyAPI)]
        assert len(bodies)==1
        PhysxSchema.PhysxContactReportAPI.Apply(bodies[0]).CreateThresholdAttr().Set(0.)
original=simtoolreal_env.setup_scene
simtoolreal_env.setup_scene=with_contact_reports

class Screen:
    def __init__(self):
        cfg=SimToolRealEnvCfg()
        cfg.scene.num_envs=n;cfg.seed=args.seed
        cfg.assets.object_urdf=asset['urdf']
        # The release annotates the grasp box for these two. For novel tools
        # use the entire object's extents as an explicit zero-shot convention.
        published={'hammer':(.10,.0225,.015),'screwdriver':(.1,.03,.03)}
        cfg.assets.object_scale=tuple(25*x for x in published.get(args.tool,asset['extents_m']))
        for key in ['robot_friction','finger_tip_friction','object_friction']:setattr(cfg.assets,key,.8)
        rs=cfg.reset
        for key in ['reset_position_noise_x','reset_position_noise_y','reset_position_noise_z',
                    'reset_dof_pos_random_interval_arm','reset_dof_pos_random_interval_fingers','reset_dof_vel_random_interval','table_reset_z_range']:setattr(rs,key,0.)
        rs.table_reset_z=.38;rs.start_arm_higher=True
        rs.fixed_start_pose=(.09,.08,height+.25,1.,0.,0.,0.);rs.fixed_goal_pose=(.09,.08,height+.30,1.,0.,0.,0.)
        dr=cfg.domain_randomization
        dr.use_obs_delay=False;dr.use_action_delay=False;dr.use_object_state_delay_noise=False
        dr.object_scale_noise_multiplier_range=(1.,1.);dr.joint_velocity_obs_noise_std=0.;dr.force_scale=dr.torque_scale=0.
        self.wrap=gym.make('Isaacsimenvs-SimToolReal-Direct-v0',cfg=cfg)
        self.e=e=self.wrap.unwrapped
        self.n=n;self.floor_centers=height-(TABLE-.4)
        self.wrap.reset();self.dev=e.device
        self.player=RlPlayer(e.cfg.observation_space,29,str(REPO/'pretrained_policy/config.yaml'),str(REPO/'pretrained_policy/model.pth'),'cuda',num_envs=n)
        if self.player.player.is_rnn:
            self.player.player.states=[v[:,:1].repeat(1,n,1) for v in self.player.player.states]
        obj=e.object.root_physx_view
        self.mass=obj.get_masses().flatten().cpu().numpy()
        assert np.allclose(self.mass,asset['mass_kg'],rtol=.002),self.mass
        self.parts=obj.max_shapes
        assert self.parts==len(asset['collision_parts']),(self.parts,asset['collision_parts'])
        # Physical support is moved out of reach for all scored intervals.
        table=e.table.data.root_state_w[:,:7].clone();table[:,2]-=3
        e.table.write_root_pose_to_sim(table)
        def glob(s):return re.sub(r'/env_\d+/', '/env_*/', s)
        filters=[glob(x) for x in e.robot.root_physx_view.link_paths[0] if x.split('/')[-1].startswith('left_')]
        self.view=e.object._physics_sim_view.create_rigid_contact_view(glob(obj.prim_paths[0]),filter_patterns=filters,max_contact_data_count=256*n)
        assert self.view.sensor_count==n and filters,(self.view.sensor_count,filters)
        self.verts=np.asarray([[float(x) for x in line.split()[1:4]] for part in asset['collision_parts'] for line in Path(part).read_text().splitlines() if line.startswith('v ')])
        if args.tool in published:
            e._keypoint_offsets-=self.tensor(asset['mesh_origin_offset'])[None,None,:]
        rng=np.random.default_rng(args.seed)
        xy=rng.uniform(-.015,.015,(n,2));yaw=rng.uniform(-15,15,n)
        self.start=self.tensor(np.column_stack([xy[:,0]+.09,xy[:,1]+.08,np.full(n,height+.25),Rotation.from_euler('z',yaw,degrees=True).as_quat()[:,[3,0,1,2]]]))
        self.start[:,:3]+=e.scene.env_origins
        self.zero=torch.zeros(n,6,device=self.dev)
        self.pin()
        goal=self.start.clone();goal[:,2]+=.05;e.goal_viz.write_root_pose_to_sim(goal)
        assert abs(e.step_dt-1/60)<1e-6
    def tensor(self,x):return torch.as_tensor(x,device=self.dev,dtype=torch.float32)
    def pin(self):
        self.e.object.write_root_pose_to_sim(self.start);self.e.object.write_root_velocity_to_sim(self.zero)
    def step(self,ft=None,pin=False):
        e=self.e
        obs=e._get_observations()['policy']
        assert torch.isfinite(obs).all()
        with torch.inference_mode():action=self.player.get_normalized_action(obs)
        assert torch.isfinite(action).all()
        e._pre_physics_step(action)
        if ft is not None:
            v=self.tensor(ft)
            e.object.set_external_force_and_torque(v[:,:3].reshape(n,1,3),v[:,3:].reshape(n,1,3),is_global=True)
        for _ in range(e.cfg.decimation):
            if pin:self.pin()
            e._apply_action();e.scene.write_data_to_sim();e.sim.step(render=False);e.scene.update(e.physics_dt)
        if pin:self.pin()
        e.episode_length_buf+=1
        compute_intermediate_values(e)
    def touching(self):
        forces=self.view.get_contact_force_matrix(dt=self.e.physics_dt)
        return (forces.reshape(n,-1,3).norm(dim=-1).sum(-1)>.1).cpu().numpy()
    def observe(self):
        e=self.e;o=e.object.data.root_state_w[:,:7].cpu().numpy()
        h=e.robot.data.body_state_w[:,e._palm_body_id,:7].cpu().numpy()
        r=Rotation.from_quat(o[:,[4,5,6,3]]);palm=Rotation.from_quat(h[:,[4,5,6,3]]).inv()
        z=o[:,2]-e.scene.env_origins[:,2].cpu().numpy()-(TABLE-.4)
        return palm.apply(o[:,:3]-h[:,:3]),(palm*r).as_quat(),z+(r.as_matrix()[:,2,:]@self.verts.T).min(axis=1),z
    def snapshot(self,i):
        e=self.e
        def local(x):
            y=x[i,:7].clone();y[:3]-=e.scene.env_origins[i];return y.cpu()
        return dict(q=e.robot.data.joint_pos[i].cpu(),obj=local(e.object.data.root_state_w),goal=local(e.goal_viz.data.root_state_w),target=e._prev_targets[i].cpu(),rnn=[s[:,i:i+1].cpu() for s in (self.player.player.states or [])])
    def restore(self,s):
        e=self.e
        def world(x):
            y=self.tensor(x).repeat(n,1);y[:,:3]+=e.scene.env_origins;return y
        q=self.tensor(s['q']).repeat(n,1);e.robot.write_joint_state_to_sim(q,torch.zeros_like(q))
        e.object.write_root_pose_to_sim(world(s['obj']));e.object.write_root_velocity_to_sim(self.zero)
        e.goal_viz.write_root_pose_to_sim(world(s['goal']))
        e._prev_targets=self.tensor(s['target']).repeat(n,1);e._cur_targets=e._prev_targets.clone()
        if s['rnn']:self.player.player.states=[self.tensor(v).repeat(1,n,1) for v in s['rnn']]
        e.episode_length_buf.fill_(900)
        # Update articulated link poses before reading the restored palm.
        e.sim.forward()
        compute_intermediate_values(e)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sim=Screen()
    if args.phase=='hold':
        seen=np.zeros(n,bool)
        for _ in range(180):
            sim.step(pin=True);seen|=sim.touching()
        for _ in range(120):sim.step()
        rows=score(sim,600,None)
        for i,r in enumerate(rows):
            r.update(trial=i,touched_during_closure=bool(seen[i]))
            if r['success']:torch.save(sim.snapshot(i),OUT/f'held-{i:03d}.pt')
        k=sum(x['success'] for x in rows)
        save(OUT/'retention.json',dict(method='simtoolreal',tool=args.tool,seed=args.seed,attempts=n,retained=k,trials=rows,
             engine='authors Isaac Sim 5.1 / Isaac Lab release',hand='left Sharpa',arm='KUKA iiwa14',mass_kg=float(sim.mass[0]),collision_parts=sim.parts,
             support='free after 3 s pinned policy closure; 2 s settling; 10 s palm-relative hold',goal_delta_z_m=.05))
        print('POLICY HOLD',args.tool,k,n,'contacted during closure',int(seen.sum()),flush=True)
    else:
        i=args.source_trial;sim.restore(torch.load(OUT/f'held-{i:03d}.pt',map_location='cpu'))
        stable=load_settle(sim);cs=conditions()
        results=score(sim,660,np.stack([np.concatenate(wrench(c,asset['mass_kg'])) for c in cs]),True)
        for k,row in enumerate(results):row.update(trial=i,condition=cs[k]['name'],settled=bool(stable[k]),success=bool(stable[k] and row['success']))
        save(OUT/f'branch-{i:03d}.json',results)
    sim.wrap.close()
if __name__=='__main__':
    try:main()
    except BaseException:
        import traceback,sys
        traceback.print_exc()
        sys.stdout.flush();sys.stderr.flush()
        os._exit(1)
    app.close()
