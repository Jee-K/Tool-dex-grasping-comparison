"""UR5e/right Ability grasp task shared by physics validation and PPO.

The first curriculum uses a supported, accessible hammer handle. No attachment,
object actuation, scripted lift, camera input, or virtual-hand coordinates are
used by the learned policy. Finger coupling is a software approximation.
"""
from pathlib import Path
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.env import VecEnv
from scipy.spatial.transform import Rotation

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils import configclass, instantiate
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from robot_interface import ARM_JOINTS, HAND_MOTORS, COUPLINGS
from ur5_kinematics import UR5Kinematics

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/native-grasp'
WRIST=np.array([.53,-.03,.58])
HAND_R=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
TOOL_QUAT=Rotation.from_matrix(HAND_R @ Rotation.from_euler('x',np.pi).as_matrix()).as_quat()
TOOL_POS=WRIST+HAND_R@np.array([-.025,.03,.105])
TABLE_OUT=ROOT/'artifacts/tabletop-grasp'
TABLE_CENTER=(.55,-.03,.38)
TABLE_SIZE=(.70,.85,.04)
TABLE_TOP=.40
TABLE_BOUNDS=(.40,.65,-.18,.12)


def prepare_assets(scene='supported'):
    out=TABLE_OUT if scene=='tabletop' else OUT
    out.mkdir(parents=True,exist_ok=True)
    wrist=WRIST.copy()
    tool_pos=TOOL_POS.copy()
    if scene=='tabletop':
        wrist[2]=.70
        tool_pos[2]=TABLE_TOP+.01443837+.002
    source=ROOT/'vendor/ability-hand-api/python/ah_simulators/mujoco_xml/universal_robots_ur5e/ur5e.xml'
    tree=ET.parse(source);root=tree.getroot()
    root.find('compiler').set('meshdir',str(source.parent/'assets'))
    for node in list(root.findall('keyframe')):root.remove(node)
    for body in root.iter('body'):
        for joint in list(body.findall('joint')):
            if joint.get('type')=='free':body.remove(joint)
    dest=out/'ur5e_ability.xml';content=ET.tostring(root,encoding='unicode')
    if not dest.exists() or dest.read_text()!=content:dest.write_text(content)
    kin=UR5Kinematics()
    seeds=([0.,-1.7,-1.7,-2.8,-1.57,-3.1],[0.,-1.2,1.6,-1.8,-1.57,0.],[0.,-1.2,-1.6,-1.8,1.57,0.])
    from robot_collision import RobotCollisionChecker
    checker=RobotCollisionChecker(conservative_visual=True,
        **({'table_center':TABLE_CENTER,'table_size':TABLE_SIZE} if scene=='tabletop' else {}))
    names=list(ARM_JOINTS)+list(HAND_MOTORS)+list(COUPLINGS)
    for seed in seeds:
        try:
            arm=kin.inverse(wrist,HAND_R,np.array(seed))
            q=np.array(list(arm)+[.04]*5+[-1.5]+[.767]*4)
            if not checker.check(names,q):break
        except RuntimeError:continue
    else:raise RuntimeError('No collision-free native training initializer')
    lift=kin.inverse(wrist+np.array([0,0,.05 if scene=='tabletop' else .10]),HAND_R,arm)
    metadata={'robot':'UR5e + right-large PSYONIC Ability','arm_home':dict(zip(ARM_JOINTS,map(float,arm))),
        'arm_lift':dict(zip(ARM_JOINTS,map(float,lift))), 'wrist_start_m':wrist.tolist(),
        'tool_position_m':tool_pos.tolist(),'tool_quaternion_xyzw':TOOL_QUAT.tolist(),
        'hand_motors':list(HAND_MOTORS),'coupling':'PIP = clip(0.72349796 + 1.05851325 * MCP)',
        'hand_motor_effort_limit_nm':1.,'hand_stiffness_nm_per_rad':2.,'hand_damping':.1,
        'hammer_mass_kg':.2,'friction':.8,'gravity_m_s2':9.81,
        'scene':scene,'artifact_root':str(out),
        'curriculum':('flat tabletop pickup, fixed raised arm reset, randomized hammer XY and yaw' if scene=='tabletop' else 'supported accessible handle, near-grasp reset; not flat-table pickup'),
        'hardware_calibrated':False}
    if scene=='tabletop':metadata.update(table_center_m=TABLE_CENTER,table_size_m=TABLE_SIZE,table_top_m=TABLE_TOP,hammer_xy_bounds_m=TABLE_BOUNDS,support_fixtures=False)
    (out/'task-spec.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return dest,metadata


def scene_config(num_envs,variant='supported'):
    model,spec=prepare_assets(variant)
    out=Path(spec['artifact_root'])
    @configclass
    class Scene(InteractiveSceneCfg):
        ground=AssetBaseCfg(prim_path='/World/Ground',spawn=sim_utils.GroundPlaneCfg(),collision_group=-1)
        light=AssetBaseCfg(prim_path='/World/Light',spawn=sim_utils.DomeLightCfg(intensity=2000.))
        robot=ArticulationCfg(
            prim_path='{ENV_REGEX_NS}/Robot',
            spawn=sim_utils.MjcfFileCfg(asset_path=str(model),usd_dir=str(out/'usd/robot'),
                fix_base=True,activate_contact_sensors=True,self_collision=True,
                articulation_props=PhysxArticulationCfg(enabled_self_collisions=True),
                rigid_props=PhysxRigidBodyCfg(disable_gravity=False,solver_position_iteration_count=16,solver_velocity_iteration_count=4)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0,0,.12),
                joint_pos={**spec['arm_home'],'.*_mcp':.04,'.*_pip':.767,'thumb_cmc':-1.5}),
            actuators={
                'arm':ImplicitActuatorCfg(joint_names_expr=['.*_joint'],stiffness=5000.,damping=150.,armature=.1,joint_effort_limit=150.,joint_velocity_limit=1.),
                'hand':ImplicitActuatorCfg(joint_names_expr=['.*_mcp|.*_pip|thumb_cmc'],stiffness=2.,damping=.1,armature=.001,joint_effort_limit=1.,joint_velocity_limit=3.),
            })
        hammer=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Hammer',
            spawn=sim_utils.UrdfFileCfg(asset_path=str(ROOT/'vendor/simtoolreal/assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer_decomposed.urdf'),
                usd_dir=str(out/'usd/hammer'),fix_base=False,joint_drive=None,activate_contact_sensors=True,
                articulation_props=PhysxArticulationCfg(articulation_enabled=False),
                rigid_props=PhysxRigidBodyCfg(disable_gravity=False,solver_position_iteration_count=16,solver_velocity_iteration_count=4),
                mass_props=sim_utils.MassCfg(mass=.2)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(spec['tool_position_m']),rot=tuple(map(float,TOOL_QUAT))))
        # Support only the head, outside the grasp region. No constraint attaches
        # the tool to the hand or fixture; it must leave support under contacts.
        support=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/HeadSupport',
            spawn=sim_utils.CuboidCfg(size=(.07,.035,.20),collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=.8,dynamic_friction=.8),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.3,.23,.15))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(float(TOOL_POS[0]),float(TOOL_POS[1]+.12),float(TOOL_POS[2]-.0145-.1))))
        tail_support=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/TailSupport',
            spawn=sim_utils.CuboidCfg(size=(.025,.014,.20),collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.3,.23,.15))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(float(TOOL_POS[0]),float(TOOL_POS[1]-.045),float(TOOL_POS[2]-.0095-.1))))
        table:AssetBaseCfg|None=None
        table_leg_0:AssetBaseCfg|None=None
        table_leg_1:AssetBaseCfg|None=None
        table_leg_2:AssetBaseCfg|None=None
        table_leg_3:AssetBaseCfg|None=None
    cfg=Scene(num_envs=num_envs,env_spacing=2.,replicate_physics=False,clone_in_fabric=False)
    if variant=='tabletop':
        cfg.support=None;cfg.tail_support=None
        cfg.table=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Table',
            spawn=sim_utils.CuboidCfg(size=TABLE_SIZE,collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=.8,dynamic_friction=.8,restitution=0.),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.42,.28,.16))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_CENTER))
        for i,(dx,dy) in enumerate(((-.31,-.385),(-.31,.385),(.31,-.385),(.31,.385))):
            setattr(cfg,f'table_leg_{i}',AssetBaseCfg(prim_path='{ENV_REGEX_NS}/TableLeg_'+str(i),
                spawn=sim_utils.CuboidCfg(size=(.04,.04,.36),collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.18,.20,.22))),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_CENTER[0]+dx,TABLE_CENTER[1]+dy,.18))))
    profile=os.environ.get('GRASP_CONTROL_PROFILE','legacy')
    if profile not in ('legacy','firm','firm-full','calibrated'):raise ValueError(f'Unknown grasp control profile: {profile}')
    if profile!='legacy':
        cfg.robot.actuators['hand'].stiffness=20.
        cfg.robot.actuators['hand'].damping=.2
    if profile=='calibrated':
        # v3 (COMPARISON_V3.txt): torque caps matched to PSYONIC manual v2.1 grip/key force
        # in artifacts/hand-strength-calibration-v1; velocity caps = 375/550 deg/s spec.
        fingers='(index|middle|ring|pinky)_(mcp|pip)'
        cfg.robot.actuators['hand'].joint_effort_limit={fingers:.75,'thumb_mcp':.70,'thumb_cmc':.70}
        cfg.robot.actuators['hand'].joint_velocity_limit={fingers:6.544984694978735,'thumb_mcp':6.544984694978735,'thumb_cmc':9.599310885968812}
        spec.update(hand_motor_effort_limit_nm=dict(fingers=.75,thumb_mcp=.70,thumb_cmc=.70),
                    hand_velocity_limit_rad_s=dict(fingers=6.544984694978735,thumb_mcp=6.544984694978735,thumb_cmc=9.599310885968812),
                    hardware_strength_calibration='artifacts/hand-strength-calibration-v1/recommended-configs.json#recommended_fingers0.75_thumb0.70_kp20')
    spec.update(control_profile=profile,hand_stiffness_nm_per_rad=2. if profile=='legacy' else 20.,
                hand_damping=.1 if profile=='legacy' else .2,
                flexion_limit_profile='manufacturer' if profile=='firm-full' else 'legacy1.4rad')
    return cfg,spec


class NativeGraspEnv(VecEnv):
    """GPU vector task on Isaac Lab InteractiveScene, consumed by RSL-RL PPO."""
    num_actions=12
    max_episode_length=360
    def __init__(self,sim,num_envs=128,seed=42,hammer_xy_range=.002,goal_xy_range=0.,goal_height_range=(.10,.10),scene='supported',hammer_xy_bounds=None,hammer_yaw_range=0.,improved=False,arm_control='increment',full_hand_contacts=False):
        torch.manual_seed(seed);np.random.seed(seed)
        self.sim=sim;self.device=sim.device;self.num_envs=num_envs;self.dt=1/60
        self.cfg={'task':'UR5eAbilityHammerLift-v1','seed':seed,'num_envs':num_envs,'physics_dt':1/240,'control_dt':self.dt,
            'actions':'6 arm target increments + 6 absolute hand motor targets, rate limited','gravity_compensation':False,
            'camera_input':False,'tool_forces_or_attachments':False,'success':'hammer rise >= 8cm, within 2.5cm of goal, thumb + finger contact, >= 1s sustained',
            'hammer_xy_range_m':hammer_xy_range,'goal_xy_range_m':goal_xy_range,'goal_height_range_m':list(goal_height_range)}
        self.hammer_xy_range=hammer_xy_range;self.goal_xy_range=goal_xy_range;self.goal_height_range=goal_height_range
        self.variant=scene
        self.improved=improved
        self.arm_control=arm_control
        self.arm_velocity_limit=.5
        self.cfg['arm_control']=arm_control
        if arm_control=='absolute':self.cfg['actions']='12 normalized absolute motor targets with per-joint rate limits'
        self.hammer_xy_bounds=tuple(hammer_xy_bounds or TABLE_BOUNDS)
        self.hammer_yaw_range=hammer_yaw_range
        self.arm_window=torch.tensor([1.25]*5+[np.pi] if scene=='tabletop' else [.45]*6,device=self.device)
        if scene=='tabletop':
            self.max_episode_length=600
            self.cfg.update(task='UR5eAbilityTabletopHammerLift-v1',scene='tabletop',hammer_xy_bounds_m=self.hammer_xy_bounds,
                hammer_yaw_range_deg=hammer_yaw_range,episode_length_s=10.,arm_target_window_rad=self.arm_window.cpu().tolist(),
                support_fixtures=False,fixed_robot_reset=True)
        if improved:
            self.max_episode_length=900
            self.cfg.update(task='UR5eAbilityTabletopHammerLift-v3',reward_version='lift-and-opposing-contact-v3',
                observation_clock=True,episode_length_s=15.)
        cfg,self.spec=scene_config(num_envs,scene);self.scene=instantiate(cfg)
        self.artifact_root=Path(self.spec['artifact_root'])
        self.robot=self.scene['robot'];self.hammer=self.scene['hammer']
        # Collision materials are explicit for both tool and hand. Imported CAD
        # materials otherwise inherit importer-dependent defaults.
        from pxr import Gf,Usd,UsdGeom,UsdPhysics,UsdShade
        stage=sim.stage
        # MJCF attaches the fixed base to the asset's non-rigid root Xform.
        # Independent physics parsing preserves this per-clone static frame;
        # replicated parsing had reused env_0's anchor. Keep its anchor local.
        xforms=UsdGeom.XformCache()
        root_poses=[]
        for i in range(num_envs):
            for prim in Usd.PrimRange(stage.GetPrimAtPath(f'/World/envs/env_{i}/Robot')):
                if prim.IsA(UsdPhysics.FixedJoint):
                    joint=UsdPhysics.FixedJoint(prim)
                    ends=[joint.GetBody0Rel().GetTargets(),joint.GetBody1Rel().GetTargets()]
                    rigid=[bool(end) and stage.GetPrimAtPath(end[0]).HasAPI(UsdPhysics.RigidBodyAPI) for end in ends]
                    if rigid[0]!=rigid[1]:
                        attached=0 if rigid[0] else 1
                        [joint.GetBody0Rel(),joint.GetBody1Rel()][1-attached].SetTargets(
                            [stage.GetPrimAtPath(f'/World/envs/env_{i}/Robot').GetPath()])
                        body=stage.GetPrimAtPath(ends[attached][0])
                        local_pos=[joint.GetLocalPos0Attr(),joint.GetLocalPos1Attr()]
                        local_rot=[joint.GetLocalRot0Attr(),joint.GetLocalRot1Attr()]
                        point=local_pos[attached].Get() or Gf.Vec3f(0)
                        world=xforms.GetLocalToWorldTransform(body).Transform(Gf.Vec3d(*point))
                        # The fixed-base parser composes the asset-root Xform
                        # into this anchor. Keep the translation asset-local.
                        local_pos[1-attached].Set(Gf.Vec3f(0.))
                        transform=xforms.GetLocalToWorldTransform(body)
                        rotation=transform.ExtractRotationQuat()
                        local_rot[1-attached].Set(Gf.Quatf(rotation)*local_rot[attached].Get())
                        xyz=transform.ExtractTranslation();v=rotation.GetImaginary()
                        root_poses.append([*xyz,*v,rotation.GetReal()])
        if len(root_poses)!=num_envs:raise RuntimeError(f'Expected {num_envs} fixed robot roots, got {len(root_poses)}')
        self.root_initial=torch.tensor(root_poses,dtype=torch.float32,device=self.device)
        material_path='/World/GraspContactMaterial'
        material=UsdShade.Material.Define(stage,material_path)
        api=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(.8);api.CreateDynamicFrictionAttr(.8);api.CreateRestitutionAttr(0.)
        for env_index in range(num_envs):
            for base in (f'/World/envs/env_{env_index}/Robot',f'/World/envs/env_{env_index}/Hammer'):
                # Instance-proxy mesh colliders are skipped by ordinary PrimRange.
                # An ancestor binding with stronger strength reaches those shapes
                # and overrides importer-created descendant materials as well.
                if os.environ.get('GRASP_LEGACY_MATERIAL_BINDING')!='1':
                    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(base)).Bind(
                        material,bindingStrength=UsdShade.Tokens.strongerThanDescendants,materialPurpose='physics')
                for prim in Usd.PrimRange(stage.GetPrimAtPath(base)):
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,materialPurpose='physics')
        bodies=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/envs/env_0/Hammer')) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(bodies)!=1:raise RuntimeError(f'Expected one hammer rigid body: {bodies}')
        hammer_filter=bodies[0].replace('/env_0/','/env_.*/')
        self.hammer_contact=ContactSensor(ContactSensorCfg(prim_path=hammer_filter,update_period=0.)) if scene=='tabletop' else None
        self.contact_sensors={}
        wanted={'thumb_mcp','index_int_dist','middle_int_dist','ring_int_dist','pinky_int_dist'}
        if full_hand_contacts:wanted|={'ability_hand','index_prox','middle_prox','ring_prox','pinky_prox'}
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/envs/env_0/Robot')):
            if prim.GetName() in wanted and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                self.contact_sensors[prim.GetName()]=ContactSensor(ContactSensorCfg(
                    prim_path=str(prim.GetPath()).replace('/env_0/','/env_.*/'),
                    filter_prim_paths_expr=[hammer_filter],update_period=0.))
        if set(self.contact_sensors)!=wanted:raise RuntimeError(f'Contact mapping: {self.contact_sensors.keys()}, expected {wanted}')
        sim.reset()
        self.names=self.robot.joint_names
        self.arm_ids=[self.names.index(n) for n in ARM_JOINTS]
        self.motor_ids=[self.names.index(n) for n in (*ARM_JOINTS,*HAND_MOTORS)]
        self.pip_ids=[self.names.index(n) for n in COUPLINGS]
        self.mcp_ids=[self.names.index(n) for n in COUPLINGS.values()]
        self.wrist_id=self.robot.body_names.index('ability_hand')
        self.home=self.robot.data.default_joint_pos.torch.clone()
        self.target=self.home.clone()
        self.lower=self.robot.data.joint_pos_limits.torch[0,:,0].clone()
        self.upper=self.robot.data.joint_pos_limits.torch[0,:,1].clone()
        if self.spec['control_profile']!='firm-full':
            for f in ('index','middle','ring','pinky'):self.upper[self.names.index(f+'_mcp')]=1.40
            self.upper[self.names.index('thumb_mcp')]=1.4
        self.episode_length_buf=torch.zeros(num_envs,dtype=torch.long,device=self.device)
        self.hold=torch.zeros_like(self.episode_length_buf)
        self.ever_success=torch.zeros(num_envs,dtype=torch.bool,device=self.device)
        self.grasp_seen=torch.zeros_like(self.ever_success)
        self.previous_height=torch.zeros(num_envs,device=self.device)
        self.last_actions=torch.zeros((num_envs,12),device=self.device)
        self.start_height=torch.full((num_envs,),float(self.spec['tool_position_m'][2]),device=self.device)
        self.goal=torch.zeros((num_envs,3),device=self.device)
        self.completed=[]
        self.reset(torch.arange(num_envs,device=self.device),randomize=False)
        self.advance()
        wrist_local=self.robot.data.body_link_pose_w.torch[:,self.wrist_id,:3]-self.scene.env_origins
        error=(wrist_local-torch.tensor(self.spec['wrist_start_m'],device=self.device)).norm(dim=-1)
        if float(error.max())>.015:
            (self.artifact_root/'clone-placement-diagnostic.json').write_text(json.dumps({'wrist_local':wrist_local.cpu().tolist(),
                'origins':self.scene.env_origins.cpu().tolist(),'root_pose':self.robot.data.root_link_pose_w.torch.cpu().tolist(),
                'default_root_pose':self.robot.data.default_root_pose.torch.cpu().tolist()},indent=2))
            raise RuntimeError(f'Cloned robot root/initializer mismatch: {float(error.max()):.3f}m')
        print(f'Clone wrist placement maximum error: {float(error.max()):.6f}m',flush=True)
        self.maximum_initial_placement_error_m=float(error.max())

    @torch.inference_mode()
    def reset(self,ids,randomize=True):
        if len(ids)==0:return
        # Fixed roots are authored once in USD, including the MJCF base rotation.
        # Do not teleport this nested fixed articulation through set_root_transforms.
        self.target[ids]=self.home[ids]
        self.robot.write_joint_state_to_sim_index(position=self.target[ids],velocity=torch.zeros_like(self.target[ids]),env_ids=ids)
        self.robot.set_joint_position_target_index(target=self.target[ids],env_ids=ids)
        pose=self.hammer.data.default_root_pose.torch[ids].clone()
        pose[:,:3]+=self.scene.env_origins[ids]
        if randomize and self.variant=='tabletop':
            xmin,xmax,ymin,ymax=self.hammer_xy_bounds
            pose[:,0]=self.scene.env_origins[ids,0]+xmin+(xmax-xmin)*torch.rand(len(ids),device=self.device)
            pose[:,1]=self.scene.env_origins[ids,1]+ymin+(ymax-ymin)*torch.rand(len(ids),device=self.device)
            yaw=torch.pi/2+(torch.rand(len(ids),device=self.device)*2-1)*np.deg2rad(self.hammer_yaw_range)
            pose[:,3:5]=0;pose[:,5]=torch.sin(yaw/2);pose[:,6]=torch.cos(yaw/2)
        elif randomize:pose[:,:2]+=(torch.rand((len(ids),2),device=self.device)-.5)*2*self.hammer_xy_range
        self.goal[ids]=pose[:,:3]
        self.goal[ids,:2]+=(torch.rand((len(ids),2),device=self.device)-.5)*2*self.goal_xy_range
        lo,hi=self.goal_height_range
        self.goal[ids,2]+=lo+(hi-lo)*torch.rand(len(ids),device=self.device)
        self.hammer.write_root_pose_to_sim_index(root_pose=pose,env_ids=ids)
        self.hammer.write_root_velocity_to_sim_index(root_velocity=torch.zeros((len(ids),6),device=self.device),env_ids=ids)
        self.scene.reset(ids)
        for sensor in self.contact_sensors.values():sensor.reset(ids)
        if self.hammer_contact is not None:self.hammer_contact.reset(ids)
        self.episode_length_buf[ids]=0;self.hold[ids]=0;self.ever_success[ids]=False;self.last_actions[ids]=0
        self.grasp_seen[ids]=False;self.previous_height[ids]=0

    def coupling(self):
        self.target[:,self.pip_ids]=torch.clamp(.72349796+1.05851325*self.target[:,self.mcp_ids],min=.767,max=2.609)

    def advance(self):
        self.coupling()
        for substep in range(4):
            self.robot.set_joint_position_target_index(target=self.target)
            self.scene.write_data_to_sim();self.sim.step(render=self.sim.has_active_visualizers() and substep==3);self.scene.update(1/240)
            for sensor in self.contact_sensors.values():sensor.update(1/240)
            if self.hammer_contact is not None:self.hammer_contact.update(1/240)
        if not torch.isfinite(self.robot.data.joint_pos.torch).all() or not torch.isfinite(self.hammer.data.root_link_pose_w.torch).all():
            raise RuntimeError('Nonfinite physics state; validation/training rejected')

    def contacts(self):
        def forces(name):
            data=self.contact_sensors[name].data.force_matrix_w.torch
            return torch.linalg.vector_norm(data,dim=-1).reshape(self.num_envs,-1).sum(-1)
        return forces('thumb_mcp'),sum(forces(f+'_int_dist') for f in ('index','middle','ring','pinky'))

    def measurements(self):
        pose=self.hammer.data.root_link_pose_w.torch
        wrist=self.robot.data.body_link_pose_w.torch[:,self.wrist_id]
        thumb,fingers=self.contacts()
        height=pose[:,2]-self.start_height
        stable=(height>=.08)&((pose[:,:3]-self.goal).norm(dim=-1)<.025)&(thumb>.05)&(fingers>.05)&(self.hammer.data.root_vel_w.torch[:,:3].norm(dim=-1)<.3)
        return pose,wrist,thumb,fingers,height,stable

    def get_observations(self):
        pose,wrist,thumb,fingers,height,_=self.measurements()
        q=self.robot.data.joint_pos.torch[:,self.motor_ids]
        qd=self.robot.data.joint_vel.torch[:,self.motor_ids]
        obs=torch.cat((q-self.home[:,self.motor_ids],qd*.1,self.target[:,self.motor_ids]-q,
            pose[:,:3]-wrist[:,:3],self.goal-pose[:,:3],pose[:,3:],self.hammer.data.root_vel_w.torch*.1,
            torch.stack((height,thumb.clamp(0,10)*.1,fingers.clamp(0,10)*.1),-1),self.last_actions),-1)
        if self.improved:obs=torch.cat((obs,(self.episode_length_buf.float()/self.max_episode_length)[:,None]),-1)
        if self.arm_control=='absolute':obs[:,24:30]=0;obs[:,55:61]=0
        if not torch.isfinite(obs).all():
            diagnostic={'episode_steps':self.episode_length_buf.cpu().tolist(),
                'bad_observation_entries':(~torch.isfinite(obs)).nonzero().cpu().tolist(),
                'joint_positions':self.robot.data.joint_pos.torch.cpu().tolist(),
                'joint_velocities':self.robot.data.joint_vel.torch.cpu().tolist(),
                'targets':self.target.cpu().tolist(),'tool_pose':pose.cpu().tolist(),
                'thumb_forces':thumb.cpu().tolist(),'finger_forces':fingers.cpu().tolist()}
            (self.artifact_root/'nonfinite-diagnostic.json').write_text(json.dumps(diagnostic,indent=2))
            raise RuntimeError('Nonfinite native observation; see artifacts/native-grasp/nonfinite-diagnostic.json')
        return TensorDict({'policy':obs.clamp(-10,10)},batch_size=[self.num_envs])

    def step(self,actions):
        if not torch.isfinite(actions).all():raise RuntimeError('Nonfinite policy action')
        actions=actions.clamp(-1,1)
        if self.arm_control=='absolute':
            arm_desired=self.home[:,self.arm_ids]+actions[:,:6]*self.arm_window
            self.target[:,self.arm_ids]+=(arm_desired-self.target[:,self.arm_ids]).clamp(-self.arm_velocity_limit*self.dt,self.arm_velocity_limit*self.dt)
        else:self.target[:,self.arm_ids]+=actions[:,:6]*self.arm_velocity_limit*self.dt
        hand_ids=self.motor_ids[6:]
        desired=self.lower[hand_ids]+(actions[:,6:]+1.)*.5*(self.upper[hand_ids]-self.lower[hand_ids])
        self.target[:,hand_ids]+=(desired-self.target[:,hand_ids]).clamp(-1.5*self.dt,1.5*self.dt)
        # Local arm workspace prevents early exploration from folding into the
        # base. Physics handles hand/object contact; no object state is guided.
        arm_delta=(self.target[:,self.arm_ids]-self.home[:,self.arm_ids]).clamp(-self.arm_window,self.arm_window)
        self.target[:,self.arm_ids]=self.home[:,self.arm_ids]+arm_delta
        self.target.clamp_(min=self.lower+.001,max=self.upper-.001)
        self.advance();self.episode_length_buf+=1
        pose,wrist,thumb,fingers,height,stable=self.measurements()
        self.hold=torch.where(stable,self.hold+1,0)
        self.ever_success|=self.hold>=60
        grasp=(thumb>.05)&(fingers>.05)
        # Reach reward uses actual handle position (tool origin), not its heavy
        # head. Lift reward is gated by opposing contacts; pushing/flinging is
        # not rewarded as a grasp.
        from isaaclab.utils.math import quat_apply
        grasp_offset=getattr(self,'grasp_offset',torch.tensor([-.025,.03,.105],device=self.device)).expand(self.num_envs,-1)
        center=wrist[:,:3]+quat_apply(wrist[:,3:],grasp_offset)
        dist=(pose[:,:3]-center).norm(dim=-1)
        lift=(height/.10).clamp(0,1)
        goal_reward=1.-torch.tanh(20*(pose[:,:3]-self.goal).norm(dim=-1))
        reach_scale=8. if self.variant=='tabletop' else 20.
        rewards=(1.-torch.tanh(reach_scale*dist))+grasp.float()+4*lift*grasp.float()+3*goal_reward*grasp.float()+2*stable.float()+5*(self.hold>=60).float()
        rewards-=.01*actions.square().mean(-1)+.005*(actions-self.last_actions).square().mean(-1)
        if self.improved:
            def contact_vector(name):return self.contact_sensors[name].data.force_matrix_w.torch.reshape(self.num_envs,-1,3).sum(1)
            tv=contact_vector('thumb_mcp');fv=sum(contact_vector(f+'_int_dist') for f in ('index','middle','ring','pinky'))
            opposition=-(tv*fv).sum(-1)/(tv.norm(dim=-1)*fv.norm(dim=-1)+1e-6)
            opposed=grasp&(opposition>.3)
            first_grasp=opposed&~self.grasp_seen;self.grasp_seen|=opposed
            grip_weight=.2+.8*opposed.float()
            press=(tv[:,2]+fv[:,2]-8.).clamp(0,80)
            rewards=.25*(1.-torch.tanh(8*dist))+2*first_grasp.float()+12*lift*grip_weight
            rewards+=4*goal_reward*opposed.float()*(height>.03)+6*stable.float()+12*(self.hold>=60).float()
            rewards+=30*(height-self.previous_height).clamp(-.02,.02)-.003*press
            rewards-=.01*actions.square().mean(-1)+.005*(actions-self.last_actions).square().mean(-1)
            self.previous_height[:]=height
        bad=(pose[:,2]<.12)|((pose[:,:3]-self.scene.env_origins).norm(dim=-1)>1.5)
        if self.variant=='tabletop':
            local=pose[:,:3]-self.scene.env_origins
            bad|=(local[:,2]<TABLE_TOP-.025)|(local[:,0]<.20)|(local[:,0]>.92)|(local[:,1]<-.45)|(local[:,1]>.39)
        if self.improved:rewards-=5*bad.float()
        timeout=self.episode_length_buf>=self.max_episode_length
        done=bad|timeout
        self.last_actions=actions.clone()
        extra={'time_outs':timeout,'log':{'Task/height_m':height.mean(),'Task/opposing_contact':grasp.float().mean(),'Task/retained_success':self.ever_success.float().mean()}}
        if hasattr(self,'_augment_step'):
            rewards,done,extra=self._augment_step(actions,rewards,done,extra)
        ids=done.nonzero(as_tuple=False).flatten()
        if len(ids):
            self.completed.extend(self.ever_success[ids].cpu().tolist())
            extra['log']['Episode/success_rate']=self.ever_success[ids].float().mean()
            self.reset(ids)
        return self.get_observations(),rewards,done.long(),extra
