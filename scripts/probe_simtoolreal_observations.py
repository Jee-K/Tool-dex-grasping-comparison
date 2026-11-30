"""Compare the deployment observation helper with the working native Isaac env."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'vendor/simtoolreal';sys.path.insert(0,str(SOURCE))
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser();AppLauncher.add_app_launcher_args(parser);args=parser.parse_args();app=AppLauncher(args).app
import json,os
os.chdir(SOURCE)
import gymnasium as gym
import numpy as np
import torch
import yourdfpy
import isaacsimenvs
from isaacsimenvs.tasks.simtoolreal.simtoolreal_env_cfg import SimToolRealEnvCfg
from isaacsimenvs.tasks.simtoolreal.utils.obs_utils import OBS_FIELD_SIZES
from isaacgymenvs.utils.observation_action_utils_sharpa import compute_observation
from dextoolbench.objects import NAME_TO_OBJECT
from simtoolreal_hand_retarget import SOURCE_URDF

cfg=SimToolRealEnvCfg();cfg.scene.num_envs=1
obj=NAME_TO_OBJECT['claw_hammer'];cfg.assets.object_urdf=str(obj.decomposed_urdf_path);cfg.assets.object_scale=tuple(obj.scale);cfg.assets.table_urdf='assets/urdf/table_narrow.urdf'
rs=cfg.reset
for key in ('reset_position_noise_x','reset_position_noise_y','reset_position_noise_z','reset_dof_pos_random_interval_arm','reset_dof_pos_random_interval_fingers','reset_dof_vel_random_interval','table_reset_z_range'):setattr(rs,key,0.)
rs.table_reset_z=.38;rs.start_arm_higher=True
traj=json.loads((SOURCE/'dextoolbench/trajectories/hammer/claw_hammer/swing_down.json').read_text());sp=traj['start_pose'];sp[2]+=.03;rs.fixed_start_pose=tuple(sp[:3]+[sp[6]]+sp[3:6])
out=ROOT/'artifacts/simtoolreal-psyonic';out.mkdir(parents=True,exist_ok=True)
tp=out/'probe-goals.json';tp.write_text(json.dumps({'pos':[[p[:3] for p in traj['goals']]],'quat_wxyz':[[[p[6],*p[3:6]] for p in traj['goals']]]}));rs.fixed_trajectory_file=str(tp)
dr=cfg.domain_randomization
dr.use_obs_delay=False;dr.use_action_delay=False;dr.use_object_state_delay_noise=False;dr.object_scale_noise_multiplier_range=(1.,1.);dr.joint_velocity_obs_noise_std=0.;dr.force_scale=0.;dr.torque_scale=0.
env=gym.make('Isaacsimenvs-SimToolReal-Direct-v0',cfg=cfg);inner=env.unwrapped
obs,_=env.reset();obs,*_=env.step(torch.zeros((1,29),device=inner.device))
perm=inner._perm_lab_to_canon
q=inner.robot.data.joint_pos[:,perm].cpu().numpy();qd=inner.robot.data.joint_vel[:,perm].cpu().numpy();prev=inner._prev_targets[:,perm].cpu().numpy()
op=inner.object.data.root_state_w[0].cpu().numpy()[[0,1,2,4,5,6,3]][None];gp=inner.goal_viz.data.root_state_w[0].cpu().numpy()[[0,1,2,4,5,6,3]][None]
urdf=yourdfpy.URDF.load(str(SOURCE_URDF),load_meshes=False,load_collision_meshes=False)
scales=inner._object_scale_per_env.cpu().numpy()
ours=compute_observation(q,qd,prev,op,gp,scales,urdf,cfg.obs.obs_list)
native=obs['policy'].cpu().numpy()
fields={};offset=0
for name in cfg.obs.obs_list:
 size=OBS_FIELD_SIZES[name];a=ours[0,offset:offset+size];b=native[0,offset:offset+size]
 fields[name]={'max_abs_difference':float(np.max(np.abs(a-b))),'deployment':a.tolist(),'native':b.tolist()};offset+=size
report={'native_fingertip_body_order':[inner.robot.body_names[i] for i in inner._fingertip_body_ids],
        'joint_lower_canonical':inner._joint_lower_canon.cpu().numpy().tolist(),
        'joint_upper_canonical':inner._joint_upper_canon.cpu().numpy().tolist(),
        'fields':fields,'max_observation_difference':float(np.max(np.abs(ours-native)))}
(out/'observation-parity.json').write_text(json.dumps(report,indent=2)+'\n')
print('PARITY',json.dumps({k:v['max_abs_difference'] for k,v in fields.items()}),flush=True)
print('FINGERTIP ORDER',report['native_fingertip_body_order'],flush=True)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
