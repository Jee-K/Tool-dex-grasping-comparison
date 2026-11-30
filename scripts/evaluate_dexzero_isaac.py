"""Native frozen actor transfer on the shared table/tools; separate comparison group."""
import argparse,hashlib,importlib.util,json,os,sys,time,shutil
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
p=argparse.ArgumentParser();p.add_argument('--object',required=True);p.add_argument('--trials',type=int,default=32)
p.add_argument('--seed',type=int,default=81);p.add_argument('--output',type=Path,required=True)
p.add_argument('--steps',type=int,default=1500)
p.add_argument('--synthesize-grasps',action='store_true',help='Separate transfer diagnostic: fixed airborne object during actor proposal generation; export poses for independent common-controller evaluation')
p.add_argument('--airborne-grasp-test',action='store_true',help='Native active-policy group:10s fixed airborne object for closure,2s released settling,10s released retention; no pickup/lift guidance')
add_launcher_args(p);a=p.parse_args()
import mujoco,numpy as np,torch,trimesh
from scipy.spatial.transform import Rotation
import isaaclab.sim as su
import native_grasp_task as ng
from isaaclab.sensors import ContactSensor,ContactSensorCfg
from dexzero_native_controller import NativeDexZero
from dexgraspnet_planning import SceneCollision
from ur5_kinematics import UR5Kinematics
from grasp_benchmark_shared import custom_scene,check_imported_fk
from secure_grasp_metrics import contact_forces
from grasp_stability_window import RelativePoseSpeed,STABILITY_ESTIMATOR,CRITERION_VERSION
from pose_reaching_math import qconj,qmul,qrot,rotation_error,relative_grasp_velocity
ROOT=Path(__file__).resolve().parents[1]

def execute(sim,asset):
    from pxr import Usd,UsdPhysics
    torch.set_num_threads(2);torch.manual_seed(a.seed);np.random.seed(a.seed);n=a.trials;a.output.mkdir(parents=True,exist_ok=True)
    original=ng.scene_config;ng.scene_config=custom_scene(asset,original,'DexGrasp-Zero','static' if a.synthesize_grasps or a.airborne_grasp_test else 'pickup')
    try:e=ng.NativeGraspEnv(sim,n,a.seed,scene='tabletop',full_hand_contacts=True)
    finally:ng.scene_config=original
    # The native policy has eleven body-contact channels, including thumb metacarpal.
    stage=sim.stage
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/envs/env_0/Robot')):
        if prim.GetName()=='thumb_metacarp' and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            e.contact_sensors['thumb_metacarp']=ContactSensor(ContactSensorCfg(prim_path=str(prim.GetPath()).replace('/env_0/','/env_.*/'),
                filter_prim_paths_expr=[e.hammer_contact.cfg.prim_path],update_period=0.))
            # This extra native-policy channel is created after the shared
            # scene's PHYSICS_READY event; initialize its backend handle now.
            e.contact_sensors['thumb_metacarp']._initialize_callback(None)
    assert 'thumb_metacarp' in e.contact_sensors
    ids=torch.arange(n,device=e.device);rng=np.random.default_rng(a.seed);po=e.hammer.data.root_link_pose_w.torch.clone()
    po[:,:2]+=torch.tensor(rng.uniform(-.015,.015,(n,2)),device=e.device,dtype=torch.float32)
    po[:,3:]=torch.tensor(Rotation.from_euler('z',rng.uniform(-15,15,(n,1)),degrees=True).as_quat(),device=e.device,dtype=torch.float32)
    e.hammer.write_root_pose_to_sim_index(root_pose=po,env_ids=ids);e.hammer.write_root_velocity_to_sim_index(root_velocity=torch.zeros((n,6),device=e.device),env_ids=ids);e.scene.reset(ids)
    for _ in range(60):e.advance()
    fk=check_imported_fk(e);table=e.hammer.data.root_link_pose_w.torch.clone();table[:,:3]-=e.scene.env_origins;initial_height=table[:,2].clone()
    if a.synthesize_grasps or a.airborne_grasp_test:
        table[:,2]+=.25
        floating=table.clone();floating[:,:3]+=e.scene.env_origins
        e.hammer.write_root_pose_to_sim_index(root_pose=floating,env_ids=ids)
        e.hammer.write_root_velocity_to_sim_index(root_velocity=torch.zeros((n,6),device=e.device),env_ids=ids)
    mesh=trimesh.load(asset['visual'],force='mesh');center=np.asarray(mesh.centroid).copy();center[2]=mesh.bounds[1,2]-.01
    source=ROOT/'vendor/DexGrasp-Zero/helper/initial_pose_final.py';spec=importlib.util.spec_from_file_location('released_dexzero_initial',source);helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    kin=UR5Kinematics();checker=SceneCollision(asset);cols=[e.names.index(x) for x in ('index_mcp','middle_mcp','ring_mcp','pinky_mcp','thumb_mcp','thumb_cmc')]
    records=[];initial=e.home.clone();home=e.home[0,e.arm_ids].cpu().numpy()
    for i,tool in enumerate(table.cpu().numpy()):
        checker.set_tool(tool);objR=Rotation.from_quat(tool[3:]).as_matrix();reason='no_reachable_initial_pose';found=False
        for twist in (np.pi/2,-np.pi/2,0.,-np.pi/10):
            np.random.seed(a.seed+i)
            rot,pos,_=helper.get_initial_pose_faive_label(mesh,None,hand_type='ability',load_dir=np.array([[0.,0.,1.]]),load_offset=np.array([twist]),load_center=center[None])
            for seed in (home,np.array([0.,-1.2,-1.6,-1.8,1.57,0.]),np.array([0.,-1.2,1.6,-1.8,-1.57,0.])):
                try:
                    arm=kin.inverse(tool[:3]+objR@pos[0],objR@Rotation.from_rotvec(rot[0]).as_matrix(),seed)
                    grip=initial[i,cols].cpu().numpy();grip[-1]=-1.9
                    if checker.check(arm,grip):reason='initial_pose_collision';continue
                    initial[i,e.arm_ids]=torch.tensor(arm,device=e.device,dtype=torch.float32);initial[i,cols]=torch.tensor(grip,device=e.device,dtype=torch.float32);found=True;reason=None;break
                except RuntimeError:continue
            if found:break
        records.append(dict(trial=i,grasp_index=i,energy=0.,strict_geometric_valid=False,planned=found,planning_failure=reason))
        print('Native policy initializer',asset['name'],i+1,'/',n,found,reason,flush=True)
    e.target[:]=initial;e.coupling();e.robot.write_joint_state_to_sim_index(position=e.target,velocity=torch.zeros_like(e.target),env_ids=ids)
    e.robot.set_joint_position_target_index(target=e.target);e.scene.reset(ids);sim.forward();e.scene.update(0.)
    valid=torch.tensor([r['planned'] for r in records],device=e.device);controller=NativeDexZero(e,asset,valid.cpu().numpy(),lift_after=1e9 if a.synthesize_grasps or a.airborne_grasp_test else 12.)
    (a.output/'task-spec.json').write_text(json.dumps(e.spec,indent=2)+'\n');(a.output/'controller.json').write_text(json.dumps(controller.report,indent=2)+'\n')
    shutil.copy2(ROOT/'artifacts/tabletop-grasp/ur5e_ability.xml',a.output/'ur5e_ability.xml')
    sources=a.output/'sources';sources.mkdir(exist_ok=True)
    for name in ('evaluate_dexzero_isaac.py','dexzero_native_controller.py','dexgrasp_model.py','grasp_benchmark_shared.py','native_grasp_task.py','ur5_kinematics.py'):shutil.copy2(ROOT/'scripts'/name,sources/name)
    ref_p=torch.zeros((n,3),device=e.device);ref_q=torch.zeros((n,4),device=e.device);ref_q[:,3]=1;captured=False
    maximum_slip=torch.zeros(n,device=e.device);maximum_angle=maximum_slip.clone();hold_count=torch.zeros(n,device=e.device,dtype=torch.long);hold_contact=hold_count.clone();hold_good=hold_count.clone();lift_good=hold_count.clone();lift_peak=hold_count.clone()
    clear_all=torch.ones(n,device=e.device,dtype=torch.bool);regional_contact=torch.zeros((n,6),device=e.device);regional_force=regional_contact.clone()
    speed_sum=torch.zeros((n,2),device=e.device);speed_peak=speed_sum.clone();speed_good=speed_sum.clone()
    vertices=torch.tensor(np.asarray(trimesh.load(asset['collision'],force='mesh').vertices).copy(),device=e.device,dtype=torch.float32)
    recording={k:[] for k in ('body_poses','object_poses','joint_positions','joint_targets','goals','heights','forces','stage','episode_id','observations','actions')};started=time.monotonic();pose_speed=RelativePoseSpeed(e.dt)
    with torch.inference_mode():
        for step in range(a.steps+1):
            elapsed=step*e.dt
            wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id];tool=e.hammer.data.root_link_pose_w.torch
            if not captured and elapsed>=12:
                ref_p=qrot(qconj(wrist[:,3:]),tool[:,:3]-wrist[:,:3]).clone();ref_q=qmul(qconj(wrist[:,3:]),tool[:,3:]).clone();captured=True
            observation,action=controller.act(elapsed);e.advance()
            if a.synthesize_grasps or (a.airborne_grasp_test and elapsed<10.):
                # Proposal generation only. A separate process releases the
                # candidate under gravity and performs all physical scoring.
                e.hammer.write_root_pose_to_sim_index(root_pose=floating,env_ids=ids)
                e.hammer.write_root_velocity_to_sim_index(root_velocity=torch.zeros((n,6),device=e.device),env_ids=ids)
                sim.forward();e.scene.update(0.)
            wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id];tool=e.hammer.data.root_link_pose_w.torch
            relative=qrot(qconj(wrist[:,3:]),tool[:,:3]-wrist[:,:3]);relative_q=qmul(qconj(wrist[:,3:]),tool[:,3:]);slip=(relative-ref_p).norm(dim=-1);angle=rotation_error(ref_q,relative_q).norm(dim=-1)
            if captured:
                maximum_slip=torch.where(valid,torch.maximum(maximum_slip,slip),maximum_slip);maximum_angle=torch.where(valid,torch.maximum(maximum_angle,angle),maximum_angle)
            forces=contact_forces(e);supported=forces.sum(-1)>.1
            world=qrot(tool[:,None,3:],vertices[None].expand(n,-1,-1))+tool[:,None,:3];clearance=world[:,:,2].min(-1).values-e.scene.env_origins[:,2]-.4
            height=tool[:,2]-e.scene.env_origins[:,2]-initial_height;lifted=(height>=.08)&(clearance>.02)&supported
            lift_good=torch.where(lifted,lift_good+1,0);lift_peak=torch.maximum(lift_peak,lift_good);holding=valid&(elapsed>=(12 if a.airborne_grasp_test else 15))&(elapsed<(22 if a.airborne_grasp_test else 25))
            linear,angular=relative_grasp_velocity(wrist,e.robot.data.body_link_vel_w.torch[:,e.wrist_id],tool,e.hammer.data.root_link_vel_w.torch)
            window_linear,window_angular=pose_speed.update(relative,relative_q)
            stable=lifted&(slip<=.01)&(angle<=np.deg2rad(15))&(window_linear<.05)&(window_angular<.5)
            hold_count+=holding.long();hold_contact+=(holding&supported).long();hold_good=torch.where(holding&stable,hold_good+1,torch.where(holding,0,hold_good));clear_all&=~holding|((height>=.08)&(clearance>.02))
            speeds=torch.stack((linear.norm(dim=-1),angular.norm(dim=-1)),-1)
            speed_sum+=holding[:,None]*speeds;speed_peak=torch.where(holding[:,None],torch.maximum(speed_peak,speeds),speed_peak)
            speed_good+=holding[:,None]*(speeds<torch.tensor([.05,.5],device=e.device)).float()
            regional_contact+=(holding[:,None]&(forces>.1)).float();regional_force+=holding[:,None]*forces
            if step%6==0:
                body=e.robot.data.body_link_pose_w.torch.clone();body[:,:,:3]-=e.scene.env_origins[:,None];obj=tool.clone();obj[:,:3]-=e.scene.env_origins
                phase=(0 if elapsed<10 else 1 if elapsed<12 else 2) if a.airborne_grasp_test else (0 if elapsed<12 else 1 if elapsed<15 else 2)
                values=dict(body_poses=body,object_poses=obj,joint_positions=e.robot.data.joint_pos.torch,joint_targets=e.target,goals=table[:,:3]+torch.tensor([0,0,0 if a.airborne_grasp_test else .12],device=e.device),heights=height,forces=forces,stage=torch.where(valid,phase,3),episode_id=torch.zeros(n,device=e.device,dtype=torch.long))
                for k,v in values.items():recording[k].append(v.cpu().numpy().copy())
                recording['observations'].append(observation.copy());recording['actions'].append(action.copy())
            if step%120==0:print('DexGrasp-Zero physics',asset['name'],step,round(elapsed,2),'supported',int((supported&valid).sum()),'lifted',int((lifted&valid).sum()),flush=True)
    if a.synthesize_grasps:
        from dexgraspnet_psyonic import PsyonicHand,ToolObject,MOTORS
        tool=e.hammer.data.root_link_pose_w.torch.cpu().numpy();wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id].cpu().numpy()
        ro=Rotation.from_quat(tool[:,3:]).as_matrix();rw=Rotation.from_quat(wrist[:,3:]).as_matrix()
        translation=np.einsum('nji,nj->ni',ro,wrist[:,:3]-tool[:,:3]);rotation=ro.transpose(0,2,1)@rw
        measured=e.robot.data.joint_pos.torch.cpu().numpy();motors=measured[:,cols].copy()
        for j,finger in enumerate(('index','middle','ring','pinky')):
            pip=measured[:,e.names.index(finger+'_pip')]
            motors[:,j]=(motors[:,j]+1.05851325*(pip-.72349796))/(1+1.05851325**2)
        hand=PsyonicHand('cpu',a.seed);motors=np.clip(motors,hand.joints_lower.numpy(),hand.joints_upper.numpy())
        hand.set_parameters(torch.tensor(np.c_[translation,rotation[:,:,0],rotation[:,:,1],motors],dtype=torch.float32))
        obj=ToolObject(asset,n,'cpu',2000,71+next(i for i,x in enumerate(json.loads(Path(os.environ.get('TOOL_MANIFEST',ROOT/'artifacts/dexgraspnet/assets/manifest.json')).read_text())) if x['name']==asset['name']))
        with torch.no_grad():
            penetration=hand.cal_distance(obj.surface_points_tensor).max(-1).values.clamp_min(0).numpy()
            clearance=hand.cal_dis_plane(obj.plane_parameters).min(-1).values.numpy()
        # One output per episode, no selection using later physics outcomes.
        np.savez_compressed(a.output/'grasps.npz',translation=translation,rotation=rotation,motors=motors,energy=np.arange(n,dtype=float),synthesis_valid=valid.cpu().numpy(),maximum_penetration=penetration,table_clearance=clearance,strict_geometric_valid=valid.cpu().numpy()&(penetration<=.002),motor_names=np.array(MOTORS))
        report=dict(method='DexGrasp-Zero',object=asset['name'],candidates=n,seed=a.seed,seconds=time.monotonic()-started,neural_training=False,controller=controller.report,steps=a.steps,initialization_valid=int(valid.sum()),ranking='Episode index; all outputs retained',protocol='Adapted frozen actor as grasp proposal generator, not native RaiSim rollout',object_fixed_during_proposals=True,gravity_retention_tested_here=False,physical_scoring='Independent common-PD retention and load processes; no object constraint there',limitations=['Different dynamics/control/coupling from original release','Fixed-object proposal stage is an added adaptation; exclude from native policy performance ranking','Native reproduction requires licensed RaiSim runtime'])
        (a.output/'generation.json').write_text(json.dumps(report,indent=2)+'\n')
        np.savez_compressed(a.output/'proposal-replay.npz',**{k:np.asarray(v) for k,v in recording.items()},body_names=e.robot.body_names,joint_names=e.names,fps=10)
        print('NATIVE PROPOSALS',asset['name'],int(valid.sum()),'/',n,flush=True)
        return
    success=valid&clear_all&(hold_count>=599)&(hold_contact>=540)&(hold_good>=60)&(maximum_slip<=.01)&(maximum_angle<=np.deg2rad(15))
    for i,row in enumerate(records):
        row.update(success=bool(success[i]),lifted_one_second=bool(lift_peak[i]>=60),hold_frames=int(hold_count[i]),contact_frames=int(hold_contact[i]),final_stable_frames=int(hold_good[i]),max_slip_m=float(maximum_slip[i]),max_rotation_slip_degrees=float(torch.rad2deg(maximum_angle[i])),
                   hold_contact_fraction_by_region=(regional_contact[i]/hold_count[i].clamp_min(1)).cpu().tolist(),mean_hold_force_n_by_region=(regional_force[i]/hold_count[i].clamp_min(1)).cpu().tolist(),guard_blocked_steps=int(controller.blocked[i]),clearance_passed=bool(clear_all[i]),mean_relative_speeds=(speed_sum[i]/hold_count[i].clamp_min(1)).cpu().tolist(),peak_relative_speeds=speed_peak[i].cpu().tolist(),relative_speed_threshold_fraction=(speed_good[i]/hold_count[i].clamp_min(1)).cpu().tolist())
    if a.airborne_grasp_test:
        np.savez_compressed(a.output/'controller-state.npz',initial_wrist=controller.initial_wrist,initial_R=controller.initial_R,initial_object_R=controller.initial_object_R,hand_center=controller.hand_center,last_target=controller.last_target,env_origins=e.scene.env_origins.cpu().numpy())
        (a.output/'plans.json').write_text(json.dumps([dict(final_arm=e.target[i,e.arm_ids].cpu().tolist(),closed=e.target[i,cols].cpu().tolist()) for i in range(n)],indent=2))
    report=dict(method='DexGrasp-Zero',group='native_policy_transfer',task='Frozen native policy + UR5e wrist/coupling adapters',object=asset['name'],protocol='native_airborne_retention' if a.airborne_grasp_test else 'pickup',
                initially_airborne=a.airborne_grasp_test,end_to_end_pickup=not a.airborne_grasp_test,neural_training=False,ground_truth_object_pose=True,selected_grasps=n,planned_trials=int(valid.sum()),successes=int(success.sum()),
                lift_successes=0 if a.airborne_grasp_test else int(((lift_peak>=60)&valid).sum()),success_rate_all_selected=float(success.sum())/n,records=records,asset=asset,assumed_mass_kg=asset['mass_kg'],friction=.8,
                hold_seconds=10.,lift_distance_m=0. if a.airborne_grasp_test else .12,grasp_seconds=10. if a.airborne_grasp_test else 12.,control_hz=60,source_control_hz=100,seed=a.seed,imported_fk_validation=fk,control_steps=a.steps,
                controller=controller.report,execution_parameters=e.spec,retention_criterion_version=CRITERION_VERSION,stability_velocity_estimator=STABILITY_ESTIMATOR,closure_preload_rad=0.,object_fixed_proposal_seconds=10. if a.airborne_grasp_test else 0.,release_settle_seconds=2. if a.airborne_grasp_test else None,policy_active_during_retention=True,contact_regions=['thumb','index','middle','ring','pinky','palm'],seconds=time.monotonic()-started,
                limitations=['UR5e/coupled-hand PhysX transfer, not original RaiSim reproduction','Near-object initialized wrist; no learned UR5e path from home','Operational motor limits and control frequency differ from released free hand']+(['Added fixed-object closure stage; object unconstrained during scored retention; active wrist/fingers require separate comparison group'] if a.airborne_grasp_test else ['Fixed lift guidance differs from released free hand']))
    (a.output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(a.output/'evaluation-replay.npz',**{k:np.asarray(v) for k,v in recording.items()},
        body_names=e.robot.body_names,joint_names=e.names,fps=10,stage_names=np.array(['fixed-object proposal' if a.airborne_grasp_test else 'native grasp','released settling' if a.airborne_grasp_test else 'lift guidance','active retention' if a.airborne_grasp_test else 'hold','initialization failed']))
    print('NATIVE POLICY RESULT',asset['name'],report['successes'],'/',n,flush=True)

def main():
    assets=json.loads(Path(os.environ.get('TOOL_MANIFEST',ROOT/'artifacts/dexgraspnet/assets/manifest.json')).read_text());asset=next(x for x in assets if x['name']==a.object)
    cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=4)
    with launch_simulation(cfg,a):execute(su.SimulationContext(cfg),asset);sys.stdout.flush();os._exit(0)
if __name__=='__main__':main()
