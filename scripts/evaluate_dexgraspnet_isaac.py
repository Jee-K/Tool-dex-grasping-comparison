"""Physical evaluation of synthesized PSYONIC grasps on UR5e in Isaac Lab/PhysX.

Static diagnostic starts in a grasp in the air. Pickup starts on the table and
executes planned joint motion, closure, lift and 10s hold. No object attachments
or teleports are used within a trial. Both protocols report all selected grasps,
including planning failures; physics-only conditional rates are also explicit.
"""
import argparse,json,os,sys,time,shutil
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--object',required=True);p.add_argument('--grasps',type=Path,required=True)
p.add_argument('--method',choices=('DexGraspNet','GenDexGrasp','DRO-Grasp','GraspIt','DexGrasp-Zero','GeometryControl','DexFuncGrasp'),default='DexGraspNet')
p.add_argument('--asset-manifest',type=Path,default=Path(os.environ.get('TOOL_MANIFEST',Path(__file__).resolve().parents[1]/'artifacts/dexgraspnet/assets/manifest.json')))
p.add_argument('--protocol',choices=('static','pickup'),default='static')
p.add_argument('--trials',type=int,default=32);p.add_argument('--seed',type=int,default=81)
p.add_argument('--preload',type=float,default=.12);p.add_argument('--output',type=Path,required=True)
add_launcher_args(p);a=p.parse_args()
import numpy as np,torch,trimesh
import mujoco
from scipy.spatial.transform import Rotation
import isaaclab.sim as su
import native_grasp_task as ng
from dexgraspnet_planning import SceneCollision,plan_grasp
from robot_interface import HAND_MOTORS,ARM_JOINTS,COUPLINGS
from secure_grasp_metrics import contact_forces
from grasp_stability_window import RelativePoseSpeed,STABILITY_ESTIMATOR,CRITERION_VERSION
from cartesian_tabletop_task import qconj,qmul,qrot
from pose_reaching_math import rotation_error,relative_grasp_velocity
ROOT=Path(__file__).resolve().parents[1]

def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value))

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

def custom_scene(asset,original):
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
                    controller=a.method+' synthesis + collision-checked generic execution',end_to_end_pickup=a.protocol=='pickup')
        return cfg,spec
    return factory

def execute(sim,asset):
    torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=True)
    g=np.load(a.grasps,allow_pickle=False);order=np.argsort(g['energy'])[:a.trials];n=len(order)
    original=ng.scene_config;ng.scene_config=custom_scene(asset,original)
    try:e=ng.NativeGraspEnv(sim,n,a.seed,scene='tabletop',full_hand_contacts=True)
    finally:ng.scene_config=original
    e.spec['table_admission']='Full finite table collision geometry at actual settled object pose; nominal synthesis-plane clearance is diagnostic only'
    e.spec['ik_search']=dict(legacy_seeds=3,additional_fixed_seeds=int(os.environ.get('GRASP_IK_EXTRA_SEEDS','12')),fallback_only=True)
    (a.output/'task-spec.json').write_text(json.dumps(e.spec,indent=2)+'\n')
    shutil.copy2(ROOT/'artifacts/tabletop-grasp/ur5e_ability.xml',a.output/'ur5e_ability.xml')
    source=a.output/'sources';source.mkdir(exist_ok=True)
    for name in ('evaluate_dexgraspnet_isaac.py','dexgraspnet_planning.py','native_grasp_task.py','ur5_kinematics.py'):
        shutil.copy2(ROOT/'scripts'/name,source/name)
    ids=torch.arange(n,device=e.device);rng=np.random.default_rng(a.seed)
    po=e.hammer.data.root_link_pose_w.torch.clone()
    po[:,:2]+=torch.tensor(rng.uniform(-.015,.015,(n,2)),device=e.device,dtype=torch.float32)
    po[:,3:]=torch.tensor(Rotation.from_euler('z',rng.uniform(-15,15,(n,1)),degrees=True).as_quat(),device=e.device,dtype=torch.float32)
    e.hammer.write_root_pose_to_sim_index(root_pose=po,env_ids=ids)
    e.hammer.write_root_velocity_to_sim_index(root_velocity=torch.zeros((n,6),device=e.device),env_ids=ids)
    e.scene.reset(ids)
    for _ in range(60):e.advance()
    fk_validation=check_imported_fk(e)
    table_pose=e.hammer.data.root_link_pose_w.torch.clone();table_pose[:,:3]-=e.scene.env_origins
    table_np=table_pose.cpu().numpy();initial_height=table_pose[:,2].clone()
    checker=SceneCollision(asset);plans=[];metadata=[]
    home=e.home[0,e.arm_ids].cpu().numpy()
    for i,index in enumerate(order):
        grasp={k:g[k][index] for k in ('translation','rotation','motors')}
        tool=table_np[i].copy()
        if a.protocol=='static':tool[2]+=.15
        checker.set_tool(tool)
        if 'synthesis_valid' in g and not bool(g['synthesis_valid'][index]):
            plan=dict(valid=False,reason='generation_failed')
        elif float(g['maximum_penetration'][index])>.002:
            plan=dict(valid=False,reason='optimized_grasp_penetration')
        else:plan=plan_grasp(checker,grasp,table_np[i],home,a.protocol,a.seed+i)
        plans.append(plan);metadata.append(dict(trial=i,grasp_index=int(index),energy=float(g['energy'][index]),
            strict_geometric_valid=bool(g['strict_geometric_valid'][index]),planned=plan['valid'],planning_failure=plan.get('reason')))
        if 'retarget_match' in g:
            metadata[-1].update(retarget_match=bool(g['retarget_match'][index]),
                                pad_distances_m=g['retarget_pad_distances_m'][index].tolist())
        if 'contact_map_mae' in g:
            for key in ('map_index','particle_index','contact_map_mae','contact_map_f1','contact_map_precision','contact_map_recall',
                        'contact_map_match_passed','contact_map_match_feasible','target_has_high_contacts','hand_geometry_feasible'):
                metadata[-1][key]=g[key][index].item()
        print('Planning',a.object,a.protocol,i+1,'/',n,'valid',plan['valid'],plan.get('reason',''),flush=True)
    (a.output/'plans.json').write_text(json.dumps(plans,default=serial,indent=2)+'\n')
    valid=torch.tensor([x['valid'] for x in plans],device=e.device);valid_ids=valid.nonzero(as_tuple=False).flatten()
    q=e.home.clone();targets=e.home.clone();schedules=[];hold_starts=[];lift_starts=[]
    handcols=e.motor_ids[6:]
    for i,plan in enumerate(plans):
        if not plan['valid']:schedules.append([(0.,q[i].cpu().numpy(),5)]);hold_starts.append(1e6);lift_starts.append(1e6);continue
        closed=plan['closed'].copy();preloaded=closed.copy();preloaded[:5]+=a.preload
        preloaded=np.clip(preloaded,e.lower[handcols].cpu().numpy()+.001,e.upper[handcols].cpu().numpy()-.001)
        def full(arm,hand):
            out=e.home[i].cpu().numpy().copy();out[e.arm_ids]=arm;out[handcols]=hand
            for pip,mcp in zip(e.pip_ids,e.mcp_ids):out[pip]=np.clip(.72349796+1.05851325*out[mcp],.767,2.609)
            return out
        if a.protocol=='static':
            q[i]=torch.tensor(full(plan['final_arm'],closed),device=e.device)
            targets[i]=torch.tensor(full(plan['final_arm'],preloaded),device=e.device)
            schedules.append([(0.,targets[i].cpu().numpy(),2),(2.,targets[i].cpu().numpy(),4),(12.,targets[i].cpu().numpy(),4)])
            hold_starts.append(2.);lift_starts.append(2.)
        else:
            opened=plan['opened'];schedule=[(0.,full(home,opened),0),(1.,full(home,opened),0)];t=1.;previous=home
            for arm in plan['path'][1:]:
                t+=max(.2,float(np.abs(arm-previous).max())/.6+.1);schedule.append((t,full(arm,opened),0));previous=arm
            for arm,grip in plan['approach']:
                t+=.2;schedule.append((t,full(arm,grip),1))
            t+=2.;schedule.append((t,full(plan['close_arm'],preloaded),2));lift_starts.append(t)
            for arm in plan['lift_path']:
                t+=4/len(plan['lift_path']);schedule.append((t,full(arm,preloaded),3))
            hold_starts.append(t);schedule.append((t,full(plan['lift_arm'],preloaded),4));schedule.append((t+10.,full(plan['lift_arm'],preloaded),4))
            schedules.append(schedule)
    q[:,e.pip_ids]=(.72349796+1.05851325*q[:,e.mcp_ids]).clamp(.767,2.609)
    e.robot.write_joint_state_to_sim_index(position=q,velocity=torch.zeros_like(q),env_ids=ids)
    e.target[:]=targets if a.protocol=='static' else e.home
    if a.protocol=='static':
        physical=table_pose.clone();physical[valid,2]+=.15;physical[:,:3]+=e.scene.env_origins
        e.hammer.write_root_pose_to_sim_index(root_pose=physical,env_ids=ids)
        e.hammer.write_root_velocity_to_sim_index(root_velocity=torch.zeros((n,6),device=e.device),env_ids=ids)
    e.robot.set_joint_position_target_index(target=e.target)
    e.scene.reset(ids);sim.forward();e.scene.update(0.)
    hold_start=torch.tensor(hold_starts,device=e.device);lift_start=torch.tensor(lift_starts,device=e.device)
    duration=max((schedule[-1][0] for schedule,plan in zip(schedules,plans) if plan['valid']),default=0.)
    # Independent arrays distinguish final-pose diagnostics from actual pickup.
    ref_p=torch.zeros((n,3),device=e.device);ref_q=torch.zeros((n,4),device=e.device);ref_q[:,3]=1
    captured=torch.zeros(n,dtype=torch.bool,device=e.device)
    maximum_slip=torch.zeros(n,device=e.device);maximum_angle=torch.zeros(n,device=e.device)
    hold_good=torch.zeros(n,dtype=torch.long,device=e.device);hold_contact=hold_good.clone();hold_count=hold_good.clone();lift_good=hold_good.clone();lift_peak=hold_good.clone()
    regional_contact=torch.zeros((n,6),device=e.device);regional_force=torch.zeros_like(regional_contact)
    clear_all=torch.ones(n,dtype=torch.bool,device=e.device)
    vertices=torch.tensor(np.asarray(trimesh.load(asset['collision'],force='mesh').vertices).copy(),device=e.device,dtype=torch.float32)
    recording={key:[] for key in ('body_poses','object_poses','joint_positions','goals','heights','forces','stage','episode_id')}
    phases=np.full(n,5,dtype=np.int64);cursors=np.zeros(n,dtype=int)
    started=time.monotonic();pose_speed=RelativePoseSpeed(e.dt)
    with torch.inference_mode():
        for step in range(int(np.ceil(duration/e.dt))+1):
            elapsed=step*e.dt;desired=e.home.cpu().numpy().copy()
            for i,plan in enumerate(plans):
                if not plan['valid']:continue
                schedule=schedules[i]
                while cursors[i]+1<len(schedule) and elapsed>=schedule[cursors[i]+1][0]:cursors[i]+=1
                j=int(cursors[i]);phases[i]=schedule[j][2]
                if j+1==len(schedule):desired[i]=schedule[j][1]
                else:
                    t0,q0,_=schedule[j];t1,q1,phase=schedule[j+1]
                    fraction=np.clip((elapsed-t0)/max(t1-t0,1e-8),0,1)
                    desired[i]=(1-fraction)*q0+fraction*q1;phases[i]=phase
            desired=torch.tensor(desired,device=e.device,dtype=torch.float32)
            e.target[:,e.arm_ids]+=(desired[:,e.arm_ids]-e.target[:,e.arm_ids]).clamp(-.8*e.dt,.8*e.dt)
            e.target[:,handcols]+=(desired[:,handcols]-e.target[:,handcols]).clamp(-1.5*e.dt,1.5*e.dt)
            e.advance()
            tool=e.hammer.data.root_link_pose_w.torch;wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id]
            relative=qrot(qconj(wrist[:,3:]),tool[:,:3]-wrist[:,:3]);relative_q=qmul(qconj(wrist[:,3:]),tool[:,3:])
            ready=valid&~captured&(elapsed>=lift_start)
            ref_p[ready]=relative[ready];ref_q[ready]=relative_q[ready];captured|=ready
            slip=(relative-ref_p).norm(dim=-1);angle=rotation_error(ref_q,relative_q).norm(dim=-1)
            active=valid&captured&(elapsed<=hold_start+10.)
            maximum_slip=torch.where(active,torch.maximum(maximum_slip,slip),maximum_slip)
            maximum_angle=torch.where(active,torch.maximum(maximum_angle,angle),maximum_angle)
            forces=contact_forces(e);supported=forces.sum(-1)>.1
            world_vertices=qrot(tool[:,None,3:],vertices[None].expand(n,-1,-1))+tool[:,None,:3]
            clearance=world_vertices[:,:,2].min(-1).values-e.scene.env_origins[:,2]-.4
            height=tool[:,2]-e.scene.env_origins[:,2]-initial_height
            lifted=(height>=.08)&(clearance>.02)&supported
            lift_good=torch.where(lifted,lift_good+1,0);lift_peak=torch.maximum(lift_peak,lift_good)
            holding=valid&(elapsed>=hold_start)&(elapsed<hold_start+10.)
            linear,angular=relative_grasp_velocity(wrist,e.robot.data.body_link_vel_w.torch[:,e.wrist_id],tool,e.hammer.data.root_link_vel_w.torch)
            window_linear,window_angular=pose_speed.update(relative,relative_q)
            stable=lifted&(slip<=.01)&(angle<=np.deg2rad(15))&(window_linear<.05)&(window_angular<.5)
            hold_count+=holding.long();hold_contact+=(holding&supported).long()
            regional_contact+=(holding[:,None]&(forces>.1)).float();regional_force+=holding[:,None]*forces
            hold_good=torch.where(holding&stable,hold_good+1,torch.where(holding,0,hold_good))
            # Clearance and contact fraction are distinct criteria. Requiring
            # `lifted` here silently required contact in100% of frames despite
            # the separately declared90% contact threshold.
            clear_all&=~holding|((height>=.08)&(clearance>.02))
            if step%6==0:
                body=e.robot.data.body_link_pose_w.torch.clone();body[:,:,:3]-=e.scene.env_origins[:,None]
                obj=tool.clone();obj[:,:3]-=e.scene.env_origins
                values=dict(body_poses=body,object_poses=obj,joint_positions=e.robot.data.joint_pos.torch,goals=table_pose[:,:3]+torch.tensor([0.,0.,.12],device=e.device),
                            heights=height,forces=forces,stage=torch.tensor(phases,device=e.device),episode_id=torch.zeros(n,dtype=torch.long,device=e.device))
                for k,v in values.items():recording[k].append(v.cpu().numpy().copy())
            if step%120==0:print(a.method+' physics',a.object,a.protocol,dict(step=step,seconds=round(elapsed,2),supported=int(supported[valid].sum()),lifted=int(lifted[valid].sum())),flush=True)
    success=valid&clear_all&(hold_count>=599)&(hold_contact>=540)&(hold_good>=60)&(maximum_slip<=.01)&(maximum_angle<=np.deg2rad(15))
    for i,row in enumerate(metadata):
        row.update(lifted_one_second=bool(lift_peak[i]>=60),success=bool(success[i]),max_slip_m=float(maximum_slip[i]),max_rotation_slip_degrees=float(torch.rad2deg(maximum_angle[i])),
                   hold_frames=int(hold_count[i]),contact_frames=int(hold_contact[i]),final_stable_frames=int(hold_good[i]),
                   hold_contact_fraction_by_region=(regional_contact[i]/hold_count[i].clamp_min(1)).cpu().tolist(),
                   mean_hold_force_n_by_region=(regional_force[i]/hold_count[i].clamp_min(1)).cpu().tolist(),clearance_passed=bool(clear_all[i]))
    report=dict(task=a.method+' PSYONIC construction-tool benchmark',method=a.method,object=a.object,protocol=a.protocol,
                initially_airborne=a.protocol=='static',end_to_end_pickup=a.protocol=='pickup',neural_training=a.method=='DRO-Grasp',ground_truth_object_pose=True,
                selected_grasps=n,planned_trials=int(valid.sum()),lift_successes=int(((lift_peak>=60)&valid).sum()) if a.protocol=='pickup' else 0,
                airborne_supported_one_second=int(((lift_peak>=60)&valid).sum()),successes=int(success.sum()),
                success_rate_all_selected=float(success.sum())/n,success_rate_planned=float(success.sum())/max(1,int(valid.sum())),
                assumed_mass_kg=asset['mass_kg'],friction=.8,closure_preload_rad=a.preload,hold_seconds=10.,
                lift_distance_m=.12 if a.protocol=='pickup' else 0.,initial_airborne_offset_m=.15 if a.protocol=='static' else 0.,
                contact_regions=['thumb','index','middle','ring','pinky','palm'],
                imported_fk_validation=fk_validation,execution_parameters=e.spec,retention_criterion_version=CRITERION_VERSION,stability_velocity_estimator=STABILITY_ESTIMATOR,
                seed=a.seed,asset=asset,records=metadata,seconds=time.monotonic()-started)
    if a.method=='GenDexGrasp':
        report.update(pretrained_contact_map_inference=True,selected_contact_matches=sum(r['contact_map_match_passed'] for r in metadata),
                      selected_feasible_contact_matches=sum(r['contact_map_match_feasible'] for r in metadata),
                      matched_physical_successes=sum(r['success'] and r['contact_map_match_passed'] for r in metadata),
                      feasible_matched_physical_successes=sum(r['success'] and r['contact_map_match_feasible'] for r in metadata),
                      match_note='Physical retention and contact-map matching are separate outcomes; no failed match is relabelled as a successful match.')
    (a.output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(a.output/'evaluation-replay.npz',**{k:np.asarray(v) for k,v in recording.items()},body_names=e.robot.body_names,joint_names=e.names,
                        fps=10,stage_names=np.array(['preshape/transit','approach','closure','lift','hold','planning failed']))
    print('EVALUATION RESULT',{k:v for k,v in report.items() if k not in ('asset','records')},flush=True)

def main():
    asset=next(x for x in json.loads(a.asset_manifest.read_text()) if x['name']==a.object)
    cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=4)
    with launch_simulation(cfg,a):execute(su.SimulationContext(cfg),asset);sys.stdout.flush();os._exit(0)
if __name__=='__main__':main()
