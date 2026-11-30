"""Run released GraspIt SimAnnPlanner on the verified Ability model, 32 starts/tool."""
import argparse,json,os,subprocess,time,hashlib
from pathlib import Path
import numpy as np,torch,trimesh
from scipy.spatial.transform import Rotation
from dexgraspnet_psyonic import PsyonicHand,ToolObject,MOTORS,ROOT
p=argparse.ArgumentParser();p.add_argument('--starts',type=int,default=32);p.add_argument('--steps',type=int,default=6000)
p.add_argument('--object',default='all');p.add_argument('--output',type=Path,default=ROOT/'artifacts/graspit/generation-v1')
p.add_argument('--manifest',type=Path,default=Path(os.environ.get('TOOL_MANIFEST',ROOT/'artifacts/dexgraspnet/assets/manifest.json')))
p.add_argument('--energy-type',choices=['CONTACT_ENERGY','GUIDED_AUTO_GRASP_QUALITY_ENERGY','AUTO_GRASP_QUALITY_ENERGY'],default='CONTACT_ENERGY')
p.add_argument('--binary',type=Path,default=ROOT/'artifacts/graspit/batch-build/ability_graspit_batch')
p.add_argument('--model',type=Path,default=ROOT/'artifacts/graspit/model/Ability.xml')
p.add_argument('--initialize-from',type=Path)
p.add_argument('--require-positive-epsilon',action='store_true');p.add_argument('--cpu-seconds',type=float,default=0.,help='Per-restart native search CPU budget; zero is unlimited')
p.add_argument('--friction',type=float,help='Isolated native rubber/rubber coefficient; default uses upstream 2.0');a=p.parse_args()
torch.set_num_threads(2);assets=json.loads(a.manifest.read_text());hand=PsyonicHand('cpu',71)
env=os.environ.copy();env.update(GRASPIT=str(ROOT/'vendor/graspit'),QT_QPA_PLATFORM='offscreen')
if a.friction is not None:env['GRASPIT_CONTACT_FRICTION']=str(a.friction)
if a.cpu_seconds:env['GRASPIT_CPU_SECONDS']=str(a.cpu_seconds)
for asset_index,asset in enumerate(assets):
    name=asset['name']
    if a.object!='all' and name!=a.object:continue
    out=a.output/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'generation.json').exists():continue
    rng=np.random.default_rng(71+asset_index*1000);mesh=trimesh.load(asset['collision'],force='mesh')
    vertices=mesh.vertices*1000;faces=mesh.faces
    (out/'object.iv').write_text('#Inventor V2.1 ascii\nSeparator { Coordinate3 { point [\n'+',\n'.join(' '.join(map(str,v)) for v in vertices)+
        '\n] } IndexedFaceSet { coordIndex [\n'+',\n'.join(', '.join(map(str,(*f,-1))) for f in faces)+'\n] } }\n')
    (out/'object.xml').write_text('<root><material>rubber</material><mass>'+str(asset['mass_kg']*1000)+'</mass><geometryFile>object.iv</geometryFile></root>')
    points,face_ids=trimesh.sample.sample_surface(mesh,a.starts,seed=rng);normals=mesh.face_normals[face_ids]
    rotations=[]
    for normal in normals:
        y=-normal;z=np.cross(y,[1,0,0] if abs(y[0])<.9 else [0,0,1]);z/=np.linalg.norm(z);x=np.cross(y,z)
        base=np.stack([x,y,z],1);rotations.append(base@Rotation.from_euler('y',rng.uniform(-np.pi,np.pi)).as_matrix())
    R=np.asarray(rotations);motors=rng.uniform([.05]*5+[-2.09],[.65]*5+[-.5],(a.starts,6))
    q=np.c_[np.zeros((a.starts,3)),R[:,:,0],R[:,:,1],motors];hand.set_parameters(torch.tensor(q,dtype=torch.float32))
    center=hand.get_surface_points().mean(1).numpy();translation=points+normals*.065-center
    starts=[dict(pose=np.r_[translation[i]*1000,Rotation.from_matrix(R[i]).as_quat()[[3,0,1,2]]].tolist(),motors=motors[i].tolist()) for i in range(a.starts)]
    if a.initialize_from:
        prior=np.load(a.initialize_from/name/'grasps.npz');starts=[]
        for i in range(a.starts):
            j=i%len(prior['motors']);t=prior['translation'][j].copy();rr=prior['rotation'][j].copy();mm=prior['motors'][j].copy()
            if i>=len(prior['motors']):
                t+=rng.uniform(-.005,.005,3);rr=Rotation.from_rotvec(rng.uniform(-np.pi/18,np.pi/18,3)).as_matrix()@rr
                mm=np.clip(mm+rng.uniform(-.05,.05,6),[.05]*5+[-2.09],[1.4]*5+[0])
            starts.append(dict(pose=np.r_[t*1000,Rotation.from_matrix(rr).as_quat()[[3,0,1,2]]].tolist(),motors=mm.tolist()))
    (out/'starts.json').write_text(json.dumps(starts,indent=2)+'\n')
    started=time.monotonic()
    # Isolate each seeded restart: legacy GraspIt/Qhull state can corrupt after
    # repeated planner construction/destruction in one process.
    results=[]
    for index,start in enumerate(starts):
        directory=out/f'restart-{index:02d}';directory.mkdir(exist_ok=True)
        input_file=directory/'start.json';output_file=directory/'result.json';input_file.write_text(json.dumps([start]))
        if not output_file.exists():
            command=[a.binary,a.model,out/'object.xml',input_file,output_file,str(a.steps),str(71+asset_index*1000+index)]
            if a.energy_type!='CONTACT_ENERGY':command.append(a.energy_type)
            with (directory/'planner.log').open('w') as log:
                try:code=subprocess.run(list(map(str,command)),env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240).returncode
                except subprocess.TimeoutExpired:code=124
            if code or not output_file.exists():
                candidate=Path(str(output_file)+'.candidate')
                if candidate.exists():row=json.loads(candidate.read_text())[0];row['quality_exit_code']=code
                else:row=dict(pose=start['pose'],motors=start['motors'],synthesis_valid=False,energy=1e8,epsilon=-1,planner_exit_code=code)
                output_file.write_text(json.dumps([row],indent=2)+'\n')
        results.extend(json.loads(output_file.read_text()))
        print('GraspIt',name,index+1,'/',a.starts,results[-1]['energy'],flush=True)
    (out/'raw-results.json').write_text(json.dumps(results,indent=2)+'\n');assert len(results)==a.starts
    pose=np.array([row['pose'] for row in results]);t=pose[:,:3]/1000;R=Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix();motors=np.array([r['motors'] for r in results])
    q=np.c_[t,R[:,:,0],R[:,:,1],motors];hand.set_parameters(torch.tensor(q,dtype=torch.float32));obj=ToolObject(asset,a.starts,'cpu',2000,71+asset_index)
    with torch.no_grad():
        penetration=hand.cal_distance(obj.surface_points_tensor).max(-1).values.clamp_min(0).numpy();clearance=hand.cal_dis_plane(obj.plane_parameters).min(-1).values.numpy()
    valid=np.array([r['synthesis_valid'] for r in results]);positive_epsilon=np.array([r['epsilon']>1e-6 for r in results])
    if a.require_positive_epsilon:valid&=positive_epsilon
    strict=valid&(penetration<=.002)&(clearance>=-.0005)
    np.savez_compressed(out/'grasps.npz',translation=t,rotation=R,motors=motors,energy=np.array([r['energy'] for r in results]),
                        epsilon=np.array([r['epsilon'] for r in results]),synthesis_valid=valid,maximum_penetration=penetration,
                        table_clearance=clearance,strict_geometric_valid=strict,motor_names=np.array(MOTORS))
    report=dict(method='GraspIt',object=name,candidates=a.starts,iterations=a.steps,starts=a.starts,
                planner='Released SimAnnPlanner',energy=a.energy_type,cpu_budget_seconds_per_start=a.cpu_seconds,actual_search_steps=[r.get('steps',0) for r in results],search_cpu_seconds=[r.get('search_cpu_seconds') for r in results],
                
                native_rubber_static_friction=2.0 if a.friction is None else a.friction,native_rubber_dynamic_friction=1.9 if a.friction is None else a.friction,
                quality='Ferrari-Canny epsilon on L1 Norm actual-contact wrench space',require_positive_epsilon=a.require_positive_epsilon,
                positive_epsilon_candidates=int(positive_epsilon.sum()),initialize_from=str(a.initialize_from) if a.initialize_from else None,
                model=str(a.model),model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),binary=str(a.binary),
                ranking='Best legal search energy per independently seeded restart; ascending energy; failed restarts retained',
                seeds=[71+asset_index*1000+i for i in range(a.starts)],neural_training=False,
                upstream_commit=subprocess.check_output(['git','-C',str(ROOT/'vendor/graspit'),'rev-parse','HEAD'],text=True).strip(),
                fk_check='artifacts/graspit/fk-check/report.json',posture='Six physical motor coordinates (identity eigengrasp); coupled PIPs',
                additional_limit='Four finger MCPs >=0.05rad to stay in exact linear PIP-coupling regime',
                planner_valid_candidates=int(valid.sum()),strict_geometric_candidates=int(strict.sum()),table_clear_candidates=int((clearance>=-.0005).sum()),
                seconds=time.monotonic()-started,asset=asset)
    (out/'generation.json').write_text(json.dumps(report,indent=2)+'\n');print('GRASPIT COMPLETE',name,report['seconds'],flush=True)
