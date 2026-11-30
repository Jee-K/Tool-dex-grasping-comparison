"""Shared scene and imported-FK definitions copied from the preserved benchmark driver."""
from pathlib import Path
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
import isaaclab.sim as su
import native_grasp_task as ng
ROOT=Path(__file__).resolve().parents[1]
def check_imported_fk(e):
    model=mujoco.MjModel.from_xml_path(str(ROOT/'artifacts/tabletop-grasp/ur5e_ability.xml'));data=mujoco.MjData(model)
    q=e.robot.data.joint_pos.torch[0].cpu().numpy()
    for name,value in zip(e.names,q):
        j=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name);data.qpos[model.jnt_qposadr[j]]=value
    mujoco.mj_forward(model,data)
    hand=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'ability_hand')
    sim_pose=e.robot.data.body_link_pose_w.torch[0].cpu().numpy();wrist=sim_pose[e.wrist_id]
    sim_R=Rotation.from_quat(wrist[3:]).as_matrix();muj_R=data.xmat[hand].reshape(3,3)
    position_errors=[];angle_errors=[]
    for name in ['ability_hand','index_prox','index_int_dist','middle_int_dist','ring_int_dist','pinky_int_dist','thumb_mcp']:
        b=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name);pose=sim_pose[e.robot.body_names.index(name)]
        sim_position=sim_R.T@(pose[:3]-wrist[:3]);expected=muj_R.T@(data.xpos[b]-data.xpos[hand])
        sim_orientation=sim_R.T@Rotation.from_quat(pose[3:]).as_matrix();expected_R=muj_R.T@data.xmat[b].reshape(3,3)
        position_errors.append(np.linalg.norm(sim_position-expected));angle_errors.append(Rotation.from_matrix(sim_orientation@expected_R.T).magnitude())
    report=dict(max_link_position_error_m=float(max(position_errors)),max_link_orientation_error_rad=float(max(angle_errors)))
    print('Imported PhysX vs manufacturer FK',report,flush=True)
    if max(position_errors)>.005 or max(angle_errors)>.05:raise RuntimeError('Imported hand frames differ from optimizer geometry')
    return report

def custom_scene(asset,original,method,protocol='pickup'):
    def factory(n,variant):
        cfg,spec=original(n,'tabletop');spec=spec.copy()
        pos=(.55,0.,.4-asset['bounds_m'][0][2]+.004)
        cfg.hammer.spawn=su.UrdfFileCfg(asset_path=asset['urdf'],usd_dir=str(ROOT/'artifacts/dexgraspnet/usd'/asset['name']),
            fix_base=False,joint_drive=None,activate_contact_sensors=True,
            articulation_props=ng.PhysxArticulationCfg(articulation_enabled=False),
            rigid_props=ng.PhysxRigidBodyCfg(disable_gravity=False,solver_position_iteration_count=16,solver_velocity_iteration_count=4),
            mass_props=su.MassCfg(mass=asset['mass_kg']))
        cfg.hammer.init_state.pos=pos;cfg.hammer.init_state.rot=(0.,0.,0.,1.)
        spec.update(tool_position_m=list(pos),tool_quaternion_xyzw=[0,0,0,1],hammer_mass_kg=asset['mass_kg'],
                    object_name=asset['name'],object_visual_mesh=asset['visual'],object_asset=asset,
                    controller=method+' transfer controller',end_to_end_pickup=protocol=='pickup')
        return cfg,spec
    return factory

