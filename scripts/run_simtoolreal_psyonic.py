"""Frozen SimToolReal hand-retargeting experiment: KUKA iiwa14 + right Ability.

The actor still receives a virtual SHARPA joint state, fitted from actual Ability
fingertips. Arm joints are unchanged; six motor targets are geometric projections
of the actor's source hand targets. This is not a native Ability checkpoint.
"""
import argparse
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'vendor/simtoolreal'
sys.path.insert(0,str(SOURCE))
from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--steps',type=int,default=600)
parser.add_argument('--hold',action='store_true',help='Hold the retargeted starting pose without policy inference.')
parser.add_argument('--stay-open',action='store_true',help='Hold the final pose in the desktop after the bounded rollout.')
parser.add_argument('--output',type=Path,default=ROOT/'artifacts/simtoolreal-psyonic/live-test')
parser.add_argument('--screenshot',action='store_true')
parser.add_argument('--feedback',choices=('measured','virtual'),default='measured',help='Use measured Ability fingertips or fitted source-hand FK in the geometry observation field.')
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
if args.steps<1:parser.error('--steps must be positive')
if args.screenshot:args.enable_cameras=True
app=AppLauncher(args).app

import hashlib
import json
import os
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import yaml
import yourdfpy
import xml.etree.ElementTree as ET
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation,ArticulationCfg,RigidObject,RigidObjectCfg
from isaaclab.sim.converters import UrdfConverter,UrdfConverterCfg
from isaaclab.sensors import Camera,CameraCfg
from isaacsimenvs.tasks.simtoolreal.utils.scene_utils import (
    _convert_urdf_to_usd,_robot_joint_drive_cfg,_apply_self_collision_filters,
    ARM_DEFAULT_JOINT_POS,ARM_JOINT_STIFFNESS,ARM_JOINT_DAMPING,
)
from isaacgymenvs.utils.observation_action_utils_sharpa import (
    JOINT_NAMES_ISAACGYM,Q_LOWER_LIMITS_np,Q_UPPER_LIMITS_np,
    compute_observation,compute_joint_pos_targets,_compute_keypoint_positions,
)
from deployment.rl_player import RlPlayer
from dextoolbench.objects import NAME_TO_OBJECT
from simtoolreal_hand_retarget import HandRetargeter,UrdfFK,ARM,FINGERS,SOURCE_PALM,ABILITY_PALM,SOURCE_URDF
from pxr import Usd,UsdGeom,UsdPhysics,Gf


def filter_replacement_hand_adjacency(usd_path,asset):
    """Retain self-collision except for links sharing a mechanical joint.

    The source project's adjacency list names SHARPA links, so it cannot cover
    the replacement hand. Resolve fixed-link merges before adding its pairs.
    """
    path=Path(usd_path)
    physics=path.parent/'configuration'/f'{path.stem}_physics.usd'
    edit=physics if physics.exists() else path
    stage=Usd.Stage.Open(str(edit));stage.Load()
    bodies={p.GetName():p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    fk=UrdfFK(asset);owners={fk.root:fk.root};pairs=[]
    for name in fk.order:
        joint=fk.joints[name]
        parent=owners[joint['parent']]
        owners[joint['child']]=parent if joint['type']=='fixed' else joint['child']
        child=owners[joint['child']]
        if parent!=child:pairs.append((parent,child))
    for left,right in pairs:
        if left not in bodies or right not in bodies:
            raise RuntimeError(f'Missing adjacent physical bodies: {left}, {right}')
        for a,b in ((left,right),(right,left)):
            relation=UsdPhysics.FilteredPairsAPI.Apply(bodies[a]).CreateFilteredPairsRel()
            if bodies[b].GetPath() not in relation.GetTargets():relation.AddTarget(bodies[b].GetPath())
    stage.GetRootLayer().Save()
    print(f'Applied {len(pairs)} adjacent-link exclusions, including replacement-hand joints; all other self-collision remains enabled.',flush=True)


def main():
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    mapper=HandRetargeter()
    assert mapper.source.fk.names==JOINT_NAMES_ISAACGYM
    asset=mapper.build_robot(ROOT/'artifacts/simtoolreal-psyonic/kuka_psyonic_right_large.urdf')
    sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1/120,render_interval=2,device=args.device))
    sim.set_camera_view(eye=(1.25,1.25,1.2),target=(0.,.25,.65))
    ground=sim_utils.GroundPlaneCfg();ground.func('/World/Ground',ground)
    light=sim_utils.DomeLightCfg(intensity=3000.);light.func('/World/Light',light)
    table=sim_utils.CuboidCfg(size=(.475,.4,.3),collision_props=sim_utils.CollisionPropertiesCfg(),
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.6,.38,.2)))
    table.func('/World/Table',table,translation=(0.,0.,.38))
    work=ROOT/'artifacts/usd/simtoolreal-psyonic'
    # Keep the manufacturer's mimic definition in the kinematic asset, but do
    # not import a second coupling constraint when using explicit follower drives.
    physics_asset=asset.with_name('kuka_psyonic_software_coupling.urdf')
    physics_tree=ET.parse(asset)
    for joint in physics_tree.getroot().findall('joint'):
        mimic=joint.find('mimic')
        if mimic is not None:joint.remove(mimic)
    physics_tree.write(physics_asset)
    robot_usd=UrdfConverter(UrdfConverterCfg(asset_path=str(physics_asset),usd_dir=str(work/'robot_software_coupling'),
        force_usd_conversion=True,fix_base=True,merge_fixed_joints=True,make_instanceable=False,
        self_collision=True,convert_mimic_joints_to_normal_joints=True,joint_drive=_robot_joint_drive_cfg())).usd_path
    _apply_self_collision_filters(robot_usd)
    filter_replacement_hand_adjacency(robot_usd,asset)
    arm_home=dict(ARM_DEFAULT_JOINT_POS)
    arm_home['iiwa14_joint_2']-=np.deg2rad(10.)
    arm_home['iiwa14_joint_4']+=np.deg2rad(10.)
    arm_home={name:float(value) for name,value in arm_home.items()}
    source_rest=np.zeros(22)
    initial_motor,initial_error=mapper.to_ability(source_rest)
    hand_home={'ability_'+name:float(value) for name,value in zip(mapper.target.names,initial_motor)}
    robot=Articulation(ArticulationCfg(
        prim_path='/World/Robot',spawn=sim_utils.UsdFileCfg(usd_path=robot_usd,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True,solver_position_iteration_count=16)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.,.8,0.),joint_pos={**arm_home,**hand_home,
            **{'ability_'+f+'_q2':float(1.05851325*initial_motor[mapper.target.names.index(f+'_q1')]) for f in ('index','middle','ring','pinky')}}),
        actuators={
            'arm':ImplicitActuatorCfg(joint_names_expr=list(ARM),stiffness=ARM_JOINT_STIFFNESS,damping=ARM_JOINT_DAMPING),
            'hand':ImplicitActuatorCfg(joint_names_expr=list(hand_home),stiffness=5.,damping=.15,effort_limit_sim=1.2),
            'followers':ImplicitActuatorCfg(joint_names_expr=['ability_(index|middle|ring|pinky)_q2'],stiffness=5.,damping=.15,effort_limit_sim=1.2),
        },
    ))
    trajectory=json.loads((SOURCE/'dextoolbench/trajectories/hammer/claw_hammer/swing_down.json').read_text())
    start=np.array(trajectory['start_pose']);start[2]+=.03
    goals=np.array(trajectory['goals'])
    obj_spec=NAME_TO_OBJECT['claw_hammer']
    object_usd=_convert_urdf_to_usd(str(obj_spec.decomposed_urdf_path),work,fix_base=False,joint_drive=None)
    tool=RigidObject(RigidObjectCfg(prim_path='/World/Hammer',spawn=sim_utils.UsdFileCfg(usd_path=object_usd,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=2.)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(start[:3]),rot=tuple(start[[6,3,4,5]]))))
    for i in range(4):
        marker=sim_utils.SphereCfg(radius=.008,visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.1,.9,.1)))
        marker.func(f'/World/Goal_{i}',marker)
    camera=None
    if args.screenshot:
        camera=Camera(CameraCfg(prim_path='/World/DebugCamera',width=960,height=720,data_types=['rgb'],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.,horizontal_aperture=32.,clipping_range=(.05,8.))))
    sim.reset()
    if camera is not None:
        camera.set_world_poses_from_view(torch.tensor([[1.25,1.25,1.2]],device=sim.device),torch.tensor([[0.,.25,.65]],device=sim.device))
    arm_ids=[robot.joint_names.index(n) for n in ARM]
    motor_ids=[robot.joint_names.index('ability_'+n) for n in mapper.target.names]
    tip_ids=[robot.body_names.index('ability_'+f+'_L2') for f in FINGERS]
    anchor_xml=ET.parse(str(ROOT/'vendor/ability-hand-api/URDF/ability_hand_right_large_no_fsr.urdf')).getroot()
    offsets=np.array([np.fromstring(next(j for j in anchor_xml.findall('joint') if j.find('child').get('link')=={'index':'index_anchor','middle':'middle_anchor','ring':'ring_anchor','thumb':'thumb_anchor','pinky':'pinky_anchor'}[f]).find('origin').get('xyz'),sep=' ') for f in FINGERS])
    flange_id=robot.body_names.index('iiwa14_link_7')
    target=robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(target,torch.zeros_like(target))
    robot.set_joint_position_target(target)
    robot.reset()
    tool.write_root_state_to_sim(tool.data.default_root_state.clone())
    tool.reset()
    for _ in range(60):
        robot.set_joint_position_target(target);robot.write_data_to_sim();sim.step();robot.update(1/120);tool.update(1/120)
        if camera is not None:camera.update(1/120)
    initial_coupling_errors=[float(abs(robot.data.joint_pos[0,robot.joint_names.index('ability_'+f+'_q2')]-1.05851325*robot.data.joint_pos[0,robot.joint_names.index('ability_'+f+'_q1')])) for f in ('index','middle','ring','pinky')]
    diagnostic={name:{'target_rad':float(target[0,i]),'position_rad':float(robot.data.joint_pos[0,i]),'velocity_rad_s':float(robot.data.joint_vel[0,i]),
                      'limits_rad':robot.data.joint_pos_limits[0,i].tolist(),'stiffness':float(robot.data.joint_stiffness[0,i]),'damping':float(robot.data.joint_damping[0,i])}
                for i,name in enumerate(robot.joint_names)}
    (args.output/'startup-joint-check.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
    if max(initial_coupling_errors)>.05:
        raise RuntimeError(f'Unloaded hand failed its coupling check: {initial_coupling_errors}')
    # Meshless FK matches the production policy observation function but avoids
    # loading a second physical SHARPA robot into the simulator.
    source_urdf=yourdfpy.URDF.load(str(SOURCE_URDF),load_meshes=False,load_collision_meshes=False)
    assert source_urdf.actuated_joint_names==JOINT_NAMES_ISAACGYM
    player=None if args.hold else RlPlayer(140,29,str(SOURCE/'pretrained_policy/config.yaml'),str(SOURCE/'pretrained_policy/model.pth'),args.device,num_envs=1)
    config=yaml.safe_load((SOURCE/'pretrained_policy/config.yaml').read_text())['task']['env']
    obs_list=config['obsList']
    scales=np.array(obj_spec.scale,dtype=np.float32)[None]
    source_previous=np.concatenate(([arm_home[n] for n in ARM],source_rest))
    virtual_previous=None
    goal_index=0;goals_reached=0;records=[];initial_tool_height=float(tool.data.root_pos_w[0,2])
    physical_fk=UrdfFK(asset,names=robot.joint_names)
    max_fk_error=0.
    mount=mapper.source.frame @ mapper.target.frame.T
    print('READY: KUKA iiwa14 + RIGHT PSYONIC Ability; frozen SimToolReal, virtual SHARPA feedback, no cameras in policy.',flush=True)
    try:
        for step in range(args.steps):
            if not app.is_running():break
            started=time.monotonic()
            q=robot.data.joint_pos[0].cpu().numpy()
            qd=robot.data.joint_vel[0].cpu().numpy()
            hand_measured=q[motor_ids]
            body=robot.data.body_state_w[0].cpu().numpy()
            r_flange=Rotation.from_quat(body[flange_id,3:7][[1,2,3,0]]).as_matrix()
            palm=body[flange_id,:3]+r_flange @ SOURCE_PALM
            tip_rot=Rotation.from_quat(body[tip_ids,3:7][:,[1,2,3,0]]).as_matrix()
            tips=body[tip_ids,:3]+np.einsum('nij,nj->ni',tip_rot,offsets)
            hand_points=(tips-palm) @ (r_flange @ mount)
            if step%60==0:
                transforms=physical_fk.forward(q)
                expected=np.stack([transforms['ability_'+f+'_L2'][:3,:3] @ off+transforms['ability_'+f+'_L2'][:3,3]+np.array([0.,.8,0.]) for f,off in zip(FINGERS,offsets)])
                fk_error=float(np.linalg.norm(tips-expected,axis=1).max())
                max_fk_error=max(max_fk_error,fk_error)
                if fk_error>.005:raise RuntimeError(f'Physical fingertip/FK disagreement: {fk_error} m')
            virtual_hand,inverse_error=mapper.to_virtual_sharpa(hand_measured,measured_points=hand_points)
            virtual_q=np.concatenate((q[arm_ids],virtual_hand))
            virtual_qd=np.zeros(29) if virtual_previous is None else (virtual_q-virtual_previous)*60
            virtual_qd[:7]=qd[arm_ids]
            virtual_previous=virtual_q.copy()
            obj_state=tool.data.root_state_w[0].cpu().numpy()
            obj_pose=obj_state[[0,1,2,4,5,6,3]]
            goal=goals[goal_index]
            fixed=np.array([[1,1,1],[1,1,-1],[-1,-1,1],[-1,-1,-1]]) * (.141*1.5/2)
            error=float(np.linalg.norm((fixed @ Rotation.from_quat(obj_pose[3:]).as_matrix().T+obj_pose[:3])-(fixed @ Rotation.from_quat(goal[3:]).as_matrix().T+goal[:3]),axis=1).max())
            if error<=.015 and goals_reached<len(goals):
                goals_reached+=1
                goal_index=min(goals_reached,len(goals)-1)
                goal=goals[goal_index]
            observation=compute_observation(virtual_q[None],virtual_qd[None],source_previous[None],obj_pose[None],goal[None],scales,source_urdf,obs_list)
            if args.feedback=='measured':
                offset=sum({'joint_pos':29,'joint_vel':29,'prev_action_targets':29,'palm_pos':3,'palm_rot':4,'object_rot':4}[n] for n in obs_list[:obs_list.index('fingertip_pos_rel_palm')])
                observation[0,offset:offset+15]=(tips-palm).reshape(-1)
            observation=np.clip(observation,-10,10).astype(np.float32)
            if not np.isfinite(observation).all():raise RuntimeError('Non-finite retargeted observation')
            forward_error=0.;normalized=np.zeros(29)
            if player is not None:
                normalized=player.get_normalized_action(torch.tensor(observation,device=args.device),True)[0].cpu().numpy()
                if not np.isfinite(normalized).all():raise RuntimeError('Non-finite policy action')
                source_target=compute_joint_pos_targets(normalized[None],source_previous[None],config['handMovingAverage'],config['armMovingAverage'],config['dofSpeedScale'],1/60)[0]
                source_target[:7]=np.clip(source_target[:7],mapper.source.fk.lower[:7]+.001,mapper.source.fk.upper[:7]-.001)
                mapper.target_q=hand_measured.copy()
                motor_target,forward_error=mapper.to_ability(source_target[7:])
                # Keep the applied motor change bounded without altering arm outputs.
                motor_target=np.clip(motor_target,hand_measured-2./60,hand_measured+2./60)
                target[0,arm_ids]=torch.tensor(source_target[:7],device=sim.device,dtype=target.dtype)
                target[0,motor_ids]=torch.tensor(motor_target,device=sim.device,dtype=target.dtype)
                projected,_=mapper.target.features(motor_target,mapper.reflection)
                command_virtual,_=mapper.fit(mapper.source,projected,source_previous[7:])
                source_previous=np.concatenate((source_target[:7],command_virtual))
            for f in ('index','middle','ring','pinky'):
                target[0,robot.joint_names.index('ability_'+f+'_q2')]=1.05851325*target[0,robot.joint_names.index('ability_'+f+'_q1')]
            for i,point in enumerate(_compute_keypoint_positions(goal[None],scales)[0]):
                prim=sim.stage.GetPrimAtPath(f'/World/Goal_{i}')
                translate=prim.GetAttribute('xformOp:translate')
                if translate.IsValid():translate.Set(Gf.Vec3d(*map(float,point)))
            for _ in range(2):
                robot.set_joint_position_target(target);robot.write_data_to_sim();sim.step();robot.update(1/120);tool.update(1/120)
                if camera is not None:camera.update(1/120)
            if not torch.isfinite(robot.data.joint_pos).all() or not torch.isfinite(tool.data.root_state_w).all():raise RuntimeError('Non-finite target physics state')
            records.append({'step':step,'object_pose_world_xyzw':obj_pose.tolist(),'goal_pose_world_xyzw':goal.tolist(),
                'goal_index':goal_index,'goals_reached':goals_reached,'keypoint_goal_error_m':error,'source_policy_action':normalized.tolist(),
                'physical_joint_position_rad':q.tolist(),'applied_joint_targets_rad':target[0].tolist(),
                'virtual_source_joint_position_rad':virtual_q.tolist(),'observation':observation[0].tolist(),
                'forward_tip_rms_m':forward_error,'inverse_tip_rms_m':inverse_error,
                'physical_fingertips_world_m':tips.tolist()})
            if step%60==0:print(f'step {step}: goal {goal_index}/{len(goals)}, forward tip RMS {forward_error:.4f}m, tool z={obj_pose[2]:.3f}',flush=True)
            if not args.headless:time.sleep(max(0.,1/60-(time.monotonic()-started)))
        if camera is not None:
            import imageio.v2 as imageio
            for _ in range(8):sim.render();camera.update(1/120,force_recompute=True)
            imageio.imwrite(args.output/'scene.png',camera.data.output['rgb'][0,:,:,:3].cpu().numpy())
        report={'robot':'KUKA iiwa14 + right-large PSYONIC Ability','source_policy':'SimToolReal, frozen KUKA/left-SHARPA checkpoint',
            'training_run':False,'policy_executed':player is not None,'camera_used_by_policy':False,'experimental_retargeting':True,'feedback_mode':args.feedback,
            'source_policy_observations':140,'source_policy_actions':29,'physical_arm_motors':7,'physical_hand_motors':6,
            'physical_joint_names':robot.joint_names,'virtual_hand_feedback':'22 fitted SHARPA coordinates from measured Ability fingertips',
            'source_policy_joint_names':JOINT_NAMES_ISAACGYM,'handedness_reflection':mapper.reflection,
            'initial_forward_tip_rms_m':initial_error,'steps':len(records),'goals_reached':goals_reached,'total_goals':len(goals),
            'maximum_physical_tip_fk_error_m':max_fk_error,
            'initial_coupling_errors_rad':initial_coupling_errors,
            'coupling_model':'software follower targets with PD actuation; not a physical four-bar linkage',
            'maximum_tool_rise_m':max((x['object_pose_world_xyzw'][2]-initial_tool_height for x in records),default=0.),
            'final_tool_pose':tool.data.root_state_w[0,:7].tolist(),'physical_self_collision_enabled':True,
            'mean_forward_tip_rms_m':float(np.mean([x['forward_tip_rms_m'] for x in records])) if records else None,
            'mean_inverse_tip_rms_m':float(np.mean([x['inverse_tip_rms_m'] for x in records])) if records else None,
            'grasp_success_validated':False,'rollout':records,
            'limitations':['virtual-hand joint observations are an approximation','6 motor hand cannot reproduce all 22 source hand coordinates','left-to-right hand mapping changes contact geometry','no generalization or hardware-readiness claim']}
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        np.savez_compressed(args.output/'rollout.npz',joint_positions=np.array([r['physical_joint_position_rad'] for r in records]),object_poses=np.array([r['object_pose_world_xyzw'] for r in records]))
        print(json.dumps({k:v for k,v in report.items() if k not in ('rollout','physical_joint_names','source_policy_joint_names')},indent=2),flush=True)
        while args.stay_open and app.is_running():
            robot.set_joint_position_target(target);robot.write_data_to_sim();sim.step();robot.update(1/120);tool.update(1/120)
            time.sleep(1/120)
    finally:
        # The pinned Isaac Sim 5.1 teardown can hang; flush all artifacts first.
        sys.stdout.flush();sys.stderr.flush()


if __name__=='__main__':
    main()
    os._exit(0)
