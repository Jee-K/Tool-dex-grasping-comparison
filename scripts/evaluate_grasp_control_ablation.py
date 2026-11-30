"""Independent fresh-state directional and wrench tests in unchanged PhysX scene."""
import argparse,json,os,sys,time,hashlib,shutil
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
from grasp_robustness_protocol import METHODS,PROTOCOL,conditions,wrench
p=argparse.ArgumentParser();p.add_argument('--method',choices=list(METHODS)+['GeometryControl','DexGrasp-Zero','DexFuncGrasp'],required=True)
p.add_argument('--object',required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--smoke',action='store_true')
p.add_argument('--profile',choices=['legacy','firm','firm-full','calibrated'],default='legacy')
p.add_argument('--legacy-materials',action='store_true')
p.add_argument('--groups',choices=['all','gravity'],default='all')
p.add_argument('--baseline',type=Path)
p.add_argument('--active-policy',action='store_true',help='Separate DexGrasp-Zero group: replay frozen actor state and keep actor/wrist active under loads')
p.add_argument('--reset-policy-reference',action='store_true',help='Diagnostic smoke only: construct actor reference at a known restored grasp, not an original native-policy outcome')
p.add_argument('--asset-manifest',type=Path,default=Path(os.environ.get('TOOL_MANIFEST',Path(__file__).resolve().parents[1]/'artifacts/dexgraspnet/assets/manifest.json')))
add_launcher_args(p);a=p.parse_args()
os.environ['GRASP_CONTROL_PROFILE']=a.profile
os.environ['GRASP_LEGACY_MATERIAL_BINDING']='1' if a.legacy_materials else '0' 
import numpy as np,torch,trimesh
import isaaclab.sim as su
import native_grasp_task as ng
from grasp_benchmark_shared import custom_scene,check_imported_fk
from pose_reaching_math import qconj,qmul,qrot,rotation_error,relative_grasp_velocity
from secure_grasp_metrics import contact_forces
from grasp_stability_window import RelativePoseSpeed,STABILITY_ESTIMATOR,CRITERION_VERSION
ROOT=Path(__file__).resolve().parents[1]

def execute(sim):
    torch.set_num_threads(2);torch.manual_seed(81);np.random.seed(81)
    asset=next(x for x in json.loads(a.asset_manifest.read_text()) if x['name']==a.object)
    family,run=METHODS.get(a.method,('manual-controls','unused'));source=a.baseline if a.baseline else ROOT/'artifacts'/family/run/a.object/'static'
    baseline=json.loads((source/'evaluation.json').read_text());eligible=[r for r in baseline['records'] if r['success']]
    if a.reset_policy_reference:assert a.active_policy and a.smoke,'Reference-reset tests are diagnostic smoke only'
    if a.active_policy and not a.reset_policy_reference:assert baseline['protocol']=='native_airborne_retention'
    if a.smoke:eligible=eligible[:1]
    assert eligible
    tests=[c for c in conditions() if a.groups=='all' or c['group']=='gravity'];rows=[dict(source_trial=r['trial'],grasp_index=r['grasp_index'],condition=c['name'],group=c['group']) for r in eligible for c in tests]
    n=len(rows);a.output.mkdir(parents=True,exist_ok=True)
    original=ng.scene_config;ng.scene_config=custom_scene(asset,original,a.method+' robustness','static')
    try:e=ng.NativeGraspEnv(sim,n,81,scene='tabletop',full_hand_contacts=True)
    finally:ng.scene_config=original
    fk=check_imported_fk(e)
    if a.active_policy:
        assert a.method=='DexGrasp-Zero'
        from dexzero_native_controller import NativeDexZero,install_native_sensor
        install_native_sensor(e,sim)
    # Independently verify the actual simulator wrench path on free objects
    # before restoring any grasp. This catches wrong mass/frame/COM semantics.
    ids=torch.arange(n,device=e.device)
    free=e.hammer.data.root_link_pose_w.torch.clone();free[:,:3]=e.scene.env_origins+torch.tensor([.55,0.,3.],device=e.device)
    free[:,3:]=torch.tensor([0.,0.,0.,1.],device=e.device)
    e.hammer.write_root_pose_to_sim_index(root_pose=free,env_ids=ids)
    e.hammer.write_root_velocity_to_sim_index(root_velocity=torch.zeros((n,6),device=e.device),env_ids=ids)
    e.scene.reset(ids);sim.forward();e.scene.update(0.)
    cf=torch.zeros((n,3),device=e.device);ct=cf.clone()
    for i,c in enumerate(tests[:6]):cf[i]=torch.tensor(wrench(c,asset['mass_kg'])[0],device=e.device)
    if n>6:cf[6,0]=5.
    if n>7:ct[7,2]=.1
    composer=e.hammer.permanent_wrench_composer;composer.reset();composer.add_forces_and_torques_index(cf[:,None],ct[:,None],is_global=True)
    for _ in range(6):e.advance()
    actual=e.hammer.data.root_com_vel_w.torch.clone()
    expected=(cf/asset['mass_kg']+torch.tensor([0.,0.,-9.81],device=e.device))*(6*e.dt)
    limit=min(n,7);linear_error=float((actual[:limit,:3]-expected[:limit]).abs().max());angular_response=float(actual[7,3:].norm()) if n>7 else None
    calibration=dict(passed=linear_error<.05 and (n<=7 or angular_response>.001),linear_velocity_error_m_s=linear_error,
        applied_torque_angular_response_rad_s=angular_response,expected_linear_velocity=expected[:limit].cpu().tolist(),actual_linear_velocity=actual[:limit,:3].cpu().tolist())
    (a.output/'wrench-calibration.json').write_text(json.dumps(calibration,indent=2)+'\n')
    assert calibration['passed'],calibration
    composer.reset()
    saved=np.load(source/'evaluation-replay.npz');plans=json.loads((source/'plans.json').read_text())
    assert list(saved['joint_names'])==e.names
    q=e.home.clone();target=q.clone();obj=e.hammer.data.root_link_pose_w.torch.clone();cols=e.motor_ids[6:]
    for i,row in enumerate(rows):
        trial=row['source_trial'];q[i]=torch.tensor(saved['joint_positions'][-1,trial],device=e.device)
        target[i]=q[i];target[i,e.arm_ids]=torch.tensor(plans[trial]['final_arm'],device=e.device,dtype=torch.float32)
        if a.active_policy and not a.reset_policy_reference:
            target[i]=torch.tensor(saved['joint_targets'][-1,trial],device=e.device)
        else:
            motors=np.asarray(plans[trial]['closed']).copy();motors[:5]+=baseline['closure_preload_rad']
            target[i,cols]=torch.tensor(motors,device=e.device,dtype=torch.float32).clamp(e.lower[cols]+.001,e.upper[cols]-.001)
        obj[i]=torch.tensor(saved['object_poses'][-1,trial],device=e.device)
    obj[:,:3]+=e.scene.env_origins
    ids=torch.arange(n,device=e.device);e.target[:]=target;e.coupling()
    e.robot.write_joint_state_to_sim_index(position=q,velocity=torch.zeros_like(q),env_ids=ids)
    e.hammer.write_root_pose_to_sim_index(root_pose=obj,env_ids=ids)
    e.hammer.write_root_velocity_to_sim_index(root_velocity=torch.zeros((n,6),device=e.device),env_ids=ids)
    e.robot.set_joint_position_target_index(target=e.target);e.scene.reset(ids);sim.forward();e.scene.update(0.)
    controller=None
    if a.active_policy:
        controller=NativeDexZero(e,asset,np.ones(n,dtype=bool),lift_after=1e9)
        if not a.reset_policy_reference:
            state=np.load(source/'controller-state.npz');indices=np.array([x['source_trial'] for x in rows])
            for key in ('initial_wrist','initial_R','initial_object_R','hand_center','last_target'):
                values=state[key][indices].copy()
                if key=='initial_wrist':values[:,:3]+=e.scene.env_origins.cpu().numpy()-state['env_origins'][indices]
                setattr(controller,key,values)
    np.savez_compressed(a.output/'initialization.npz',joint_targets=e.target.cpu().numpy(),joint_positions=q.cpu().numpy(),object_poses=obj.cpu().numpy(),lower=e.lower.cpu().numpy(),upper=e.upper.cpu().numpy(),joint_names=e.names)
    initial_tool=e.hammer.data.root_link_pose_w.torch.clone();initial_wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id].clone()
    relative=lambda w,t:(qrot(qconj(w[:,3:]),t[:,:3]-w[:,:3]),qmul(qconj(w[:,3:]),t[:,3:]))
    initial_p,initial_r=relative(initial_wrist,initial_tool);ref_p=initial_p.clone();ref_r=initial_r.clone()
    expected_f=[];expected_t=[]
    for r in eligible:
        for c in tests:
            f,t=wrench(c,asset['mass_kg']);expected_f.append(f);expected_t.append(t)
    force=torch.tensor(expected_f,device=e.device);torque=torch.tensor(expected_t,device=e.device)
    vertices=torch.tensor(np.asarray(trimesh.load(asset['collision'],force='mesh').vertices).copy(),device=e.device,dtype=torch.float32)
    failed=torch.zeros(n,device=e.device,dtype=torch.bool);settled=failed.clone();settle_good=torch.zeros(n,device=e.device,dtype=torch.long)
    hold_count=settle_good.clone();contact_count=settle_good.clone();stable_count=settle_good.clone()
    maximum_slip=torch.zeros(n,device=e.device);maximum_angle=maximum_slip.clone();first_failure=torch.full((n,),-1.,device=e.device)
    regional_contact=torch.zeros((n,6),device=e.device);recording={k:[] for k in ('body_poses','object_poses','joint_positions','forces','external_force','external_torque','stage','relative_slip_m','rotation_slip_degrees')}
    if controller is not None:recording.update(observations=[],actions=[])
    started=time.monotonic();pose_speed=RelativePoseSpeed(e.dt);captured=False;duration=13.;count_steps=round(duration/e.dt)
    for step in range(count_steps):
        elapsed=step*e.dt
        if not captured and elapsed>=2.:
            w=e.robot.data.body_link_pose_w.torch[:,e.wrist_id];t=e.hammer.data.root_link_pose_w.torch
            ref_p,ref_r=relative(w,t);ref_p=ref_p.clone();ref_r=ref_r.clone();settled=settle_good>=60
            failed|=~settled;first_failure[~settled]=2.;captured=True
        ramp=min(1.,max(0.,elapsed-2.));active=ramp*(~failed).float()
        applied_f=force*active[:,None];applied_t=torque*active[:,None]
        composer=e.hammer.permanent_wrench_composer;composer.reset()
        composer.add_forces_and_torques_index(applied_f[:,None],applied_t[:,None],is_global=True)
        if controller is not None:observation,action=controller.act(elapsed)
        e.advance()
        tool=e.hammer.data.root_link_pose_w.torch;wrist=e.robot.data.body_link_pose_w.torch[:,e.wrist_id]
        rp,rq=relative(wrist,tool);slip=(rp-ref_p).norm(dim=-1);angle=rotation_error(ref_r,rq).norm(dim=-1)
        f=contact_forces(e);contact=f.sum(-1)>.1
        world=qrot(tool[:,None,3:],vertices[None].expand(n,-1,-1))+tool[:,None,:3]
        clear=world[:,:,2].min(-1).values-e.scene.env_origins[:,2]-.4>.02
        lv,av=relative_grasp_velocity(wrist,e.robot.data.body_link_vel_w.torch[:,e.wrist_id],tool,e.hammer.data.root_link_vel_w.torch)
        finite=torch.isfinite(tool).all(-1)&torch.isfinite(slip)&torch.isfinite(angle)
        good=finite&clear&(slip<=.01)&(angle<=np.deg2rad(15))
        window_linear,window_angular=pose_speed.update(rp,rq)
        stable=good&contact&(window_linear<.05)&(window_angular<.5)
        if elapsed<2.:settle_good=torch.where(stable,settle_good+1,0)
        else:
            newly=~failed&~good;first_failure[newly]=elapsed;failed|=~good
            maximum_slip=torch.maximum(maximum_slip,torch.nan_to_num(slip,nan=1e6));maximum_angle=torch.maximum(maximum_angle,torch.nan_to_num(angle,nan=np.pi))
        if elapsed>=3.:
            hold_count+=1;contact_count+=contact.long();stable_count=torch.where(stable,stable_count+1,0)
            regional_contact+=(f>.1).float()
        if step%6==0:
            body=e.robot.data.body_link_pose_w.torch.clone();body[:,:,:3]-=e.scene.env_origins[:,None]
            t=tool.clone();t[:,:3]-=e.scene.env_origins
            values=dict(body_poses=body,object_poses=t,joint_positions=e.robot.data.joint_pos.torch,forces=f,
                external_force=applied_f,external_torque=applied_t,stage=torch.full((n,),0 if elapsed<2 else 1 if elapsed<3 else 2,device=e.device),
                relative_slip_m=slip,rotation_slip_degrees=torch.rad2deg(angle))
            for k,v in values.items():recording[k].append(v.detach().cpu().numpy().copy())
            if controller is not None:
                recording['observations'].append(observation.copy());recording['actions'].append(action.copy())
        if step%120==0:print('ROBUSTNESS',a.method,a.object,step,round(elapsed,2),'not_failed',int((~failed).sum()),'of',n,flush=True)
    success=settled&~failed&(hold_count==600)&(contact_count>=540)&(stable_count>=60)
    for i,row in enumerate(rows):
        row.update(success=bool(success[i]),settled=bool(settled[i]),hold_frames=int(hold_count[i]),contact_frames=int(contact_count[i]),
            final_stable_frames=int(stable_count[i]),maximum_slip_m=float(maximum_slip[i]),maximum_rotation_slip_degrees=float(torch.rad2deg(maximum_angle[i])),
            first_failure_seconds=float(first_failure[i]),peak_force_n=expected_f[i],peak_torque_nm=expected_t[i],
            hold_contact_fraction_by_region=(regional_contact[i]/hold_count[i].clamp_min(1)).cpu().tolist())
    report=dict(method=a.method,object=a.object,smoke=a.smoke,baseline_selected=baseline['selected_grasps'],baseline_retained=baseline['successes'],
        tested_grasps=len(eligible),conditions=len(tests),records=rows,asset=asset,seed=81,protocol=dict(PROTOCOL,conditions=tests,control_profile=a.profile,legacy_material_binding=a.legacy_materials,stability_velocity_estimator=STABILITY_ESTIMATOR,criterion_version=CRITERION_VERSION),execution_parameters=e.spec,
        baseline_report=str(source/'evaluation.json'),baseline_report_sha256=hashlib.sha256((source/'evaluation.json').read_bytes()).hexdigest(),
        imported_fk_validation=fk,wrench_calibration=calibration,contact_regions=baseline['contact_regions'],seconds=time.monotonic()-started,
        strict_feasible_target_matches=baseline.get('selected_feasible_contact_matches'),active_policy=a.active_policy,diagnostic_reference_reset=a.reset_policy_reference,controller=controller.report if controller else None)
    if a.active_policy:
        report['protocol']=dict(report['protocol'],control='Frozen released actor remains active through UR5e wrist and six-motor adapters; same firm PD gains/effort/coupling. Separate active-policy group, not fixed-wrist mechanical comparison.',native_policy='Initialized airborne active-policy retention; no tabletop pickup',gravity_test='Tool-only directional loads; native actor may move wrist; separate from fixed-wrist generator tests')
    (a.output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(a.output/'evaluation-replay.npz',**{k:np.asarray(v) for k,v in recording.items()},body_names=e.robot.body_names,joint_names=e.names,
        fps=10,stage_names=np.array(['restore/settle','load ramp','peak-load hold']),conditions=np.array([r['condition'] for r in rows]),source_trials=np.array([r['source_trial'] for r in rows]))
    shutil.copy2(ROOT/'artifacts/tabletop-grasp/ur5e_ability.xml',a.output/'ur5e_ability.xml')
    print('ROBUSTNESS COMPLETE',a.method,a.object,int(success.sum()),'/',n,flush=True)

def main():
    cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=4)
    with launch_simulation(cfg,a):execute(su.SimulationContext(cfg));sys.stdout.flush();os._exit(0)
if __name__=='__main__':main()
