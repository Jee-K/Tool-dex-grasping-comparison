"""Run the official tabletop DexGraspNet energy/annealing on the PSYONIC adapter."""
import argparse,os,hashlib,json,subprocess,time
from pathlib import Path
import numpy as np,torch,trimesh
from scipy.spatial.transform import Rotation
from dexgraspnet_psyonic import PsyonicHand,ToolBatch,upstream,ROOT,MOTORS
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--object',required=True);p.add_argument('--batch-size',type=int,default=64)
p.add_argument('--iterations',type=int,default=6000);p.add_argument('--samples',type=int,default=2000)
p.add_argument('--seed',type=int,default=71);p.add_argument('--output',type=Path,required=True)
p.add_argument('--manifest',type=Path,default=Path(os.environ.get('TOOL_MANIFEST',ROOT/'artifacts/dexgraspnet/assets/manifest.json')))
p.add_argument('--penetration-weight',type=float,default=100.)
p.add_argument('--table-weight',type=float,default=40.)
p.add_argument('--free-space',action='store_true',help='Disable table energy and table-biased initialization for grasp-only synthesis')
p.add_argument('--initialize-from',type=Path)
p.add_argument('--tactile-contacts-only',action='store_true',help='Sample contact candidates from manufacturer tactile pads, excluding back-of-hand surfaces')
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
if a.free_space:a.table_weight=0.
torch.set_num_threads(2);torch.manual_seed(a.seed);np.random.seed(a.seed);device='cuda:0'
assets=[x for x in json.loads(a.manifest.read_text()) if a.object=='all' or x['name']==a.object]
if not assets:raise ValueError(a.object)
hand=PsyonicHand(device,seed=a.seed);obj=ToolBatch(assets,a.batch_size,device,a.samples,a.seed)
contact_remap=None
if a.tactile_contacts_only:
    candidates={};old_ids=[];offset=0
    for body,points in hand.candidates.items():
        sites=hand.model.site_pos[hand.model.site_bodyid==body]
        if len(sites):
            local=np.linalg.norm(points.cpu().numpy()[:,None]-sites[None],axis=-1).argmin(0)
            candidates[body]=points[torch.tensor(local,device=device)];old_ids.extend((offset+local).tolist())
        offset+=len(points)
    contact_remap={old:new for new,old in enumerate(old_ids)};hand.candidates=candidates
    hand.contact_body=torch.cat([torch.full((len(points),),body,dtype=torch.long,device=device) for body,points in candidates.items()])
    hand.n_contact_candidates=len(hand.contact_body);hand.global_index_to_link_index=hand.contact_body
from functools import partial
energy_fn=partial(upstream('energy').cal_energy,w_pen=a.penetration_weight,w_tpen=a.table_weight);Annealing=upstream('optimizer').Annealing
rng=np.random.default_rng(a.seed);n=a.batch_size*len(assets)
rotations=Rotation.random(n,random_state=rng).as_matrix()
# Mix general SO(3) starts with downward approaches. There is no functional
# handle label or required finger/palm contact in this generic-stability baseline.
for block in range(len(assets)):
    for i in range(block*a.batch_size,block*a.batch_size+a.batch_size//2):
        rotations[i]=Rotation.from_euler('z',rng.uniform(-np.pi,np.pi)).as_matrix()@np.diag([1.,-1.,-1.])@Rotation.from_euler('xy',rng.uniform(-.4,.4,2)).as_matrix()
q=rng.uniform(hand.joints_lower.cpu().numpy()+.05,hand.joints_upper.cpu().numpy()-.05,(n,6))
pose=np.c_[np.zeros((n,3)),rotations[:,:,0],rotations[:,:,1],q]
indices=torch.randint(hand.n_contact_candidates,(n,4),device=device)
hand.set_parameters(torch.tensor(pose,dtype=torch.float32,device=device),indices)
center=hand.get_surface_points().mean(1).cpu().numpy()
points=np.concatenate([trimesh.sample.sample_surface(model.mesh,a.batch_size,seed=rng)[0] for model in obj.models])
pose[:,:3]=points-center
hand.set_parameters(torch.tensor(pose,dtype=torch.float32,device=device),indices)
bottom=hand.cal_dis_plane(obj.plane_parameters).min(-1).values.cpu().numpy()
if not a.free_space:pose[:,2]+=np.maximum(0,-bottom+.005)
if a.initialize_from is not None:
    for object_index,asset in enumerate(assets):
        saved=np.load(a.initialize_from/asset['name']/'grasps.npz');sl=slice(object_index*a.batch_size,(object_index+1)*a.batch_size)
        pose[sl]=np.c_[saved['translation'],saved['rotation'][:,:,0],saved['rotation'][:,:,1],saved['motors']]
        saved_indices=saved['contact_indices']
        if contact_remap is not None:saved_indices=np.vectorize(contact_remap.__getitem__)(saved_indices)
        indices[sl]=torch.tensor(saved_indices,device=device)
hand.set_parameters(torch.tensor(pose,dtype=torch.float32,device=device,requires_grad=True),indices)
optimizer=Annealing(hand,device=device)  # upstream table defaults, unchanged
statistics=energy_fn(hand,obj,verbose=True);energy=statistics[0]
energy.sum().backward()
best_energy=energy.detach().clone();best_pose=hand.hand_pose.detach().clone();best_contacts=indices.clone()
started=time.monotonic();trace=[]
for step in range(a.iterations):
    optimizer.try_step();optimizer.zero_grad()
    proposed=energy_fn(hand,obj,verbose=True)
    proposed[0].sum().backward()
    with torch.no_grad():
        accepted,_=optimizer.accept_step(energy,proposed[0])
        energy=torch.where(accepted,proposed[0],energy).detach()
        improved=energy<best_energy
        best_energy[improved]=energy[improved];best_pose[improved]=hand.hand_pose[improved];best_contacts[improved]=hand.contact_point_indices[improved]
    # Truncate iteration history without changing proposals, values or stored
    # gradients; legacy code retained an unnecessary chain of autograd graphs.
    gradient=hand.hand_pose.grad.detach().clone()
    hand.set_parameters(hand.hand_pose.detach().requires_grad_(),hand.contact_point_indices.detach().clone())
    hand.hand_pose.grad=gradient
    if step%100==0 or step+1==a.iterations:
        row=dict(iteration=step+1,minimum_energy=float(best_energy.min()),median_energy=float(best_energy.median()),seconds=time.monotonic()-started)
        trace.append(row);print(a.object,row,flush=True)
        (a.output/'progress.json').write_text(json.dumps(row,indent=2)+'\n')
hand.set_parameters(best_pose,best_contacts)
with torch.no_grad():
    stats=energy_fn(hand,obj,verbose=True)
    table_clearance=hand.cal_dis_plane(obj.plane_parameters).min(-1).values
    penetration=hand.cal_distance(obj.surface_points_tensor).max(-1).values.clamp_min(0)
    R=hand.global_rotation.cpu().numpy();translation=hand.global_translation.cpu().numpy();motors=best_pose[:,9:].clamp(hand.joints_lower,hand.joints_upper).cpu().numpy()
    terms={name:value.cpu().numpy() for name,value in zip(('energy','force_closure','contact_distance','penetration_sum','self_penetration','joint_limit','table_penetration'),stats)}
    strict=(stats[1]<.3)&(stats[2]<.005)&(stats[3]<.001)&(table_clearance>=-.0005)&(stats[4]<.001)
repository=ROOT/'vendor/DexGraspNet-table'
for object_index,asset in enumerate(assets):
    sl=slice(object_index*a.batch_size,(object_index+1)*a.batch_size)
    directory=a.output/asset['name'] if len(assets)>1 else a.output;directory.mkdir(exist_ok=True)
    np.savez_compressed(directory/'grasps.npz',translation=translation[sl],rotation=R[sl],motors=motors[sl],contact_indices=best_contacts.cpu().numpy()[sl],
                        contact_points=hand.contact_points.detach().cpu().numpy()[sl],table_clearance=table_clearance.cpu().numpy()[sl],
                        maximum_penetration=penetration.cpu().numpy()[sl],strict_geometric_valid=strict.cpu().numpy()[sl],motor_names=np.array(MOTORS),**{k:v[sl] for k,v in terms.items()})
    report=dict(object=asset['name'],candidates=a.batch_size,iterations=a.iterations,surface_samples=a.samples,seed=a.seed,neural_training=False,
            optimizer='Official DexGraspNet table-branch Annealing',energy='Official DexGraspNet table-branch cal_energy',
            penetration_weight=a.penetration_weight,table_weight=a.table_weight,other_energy_weights='upstream defaults',initialize_from=str(a.initialize_from) if a.initialize_from else None,
            tactile_contacts_only=a.tactile_contacts_only,free_space=a.free_space,
            upstream_commit=subprocess.check_output(['git','-C',str(repository),'rev-parse','HEAD'],text=True).strip(),
            unchanged_upstream_sha256={name:hashlib.sha256((repository/'grasp_generation/utils'/name).read_bytes()).hexdigest() for name in ('energy.py','optimizer.py')},
            hand='Manufacturer right-large PSYONIC; six controls, coupled PIPs, native training limits',
            geometry_backend='Warp per-convex-component queries plus differentiable projections; union-positive solid sign; replaces legacy TorchSDF',
            strict_geometric_candidates=int(strict[sl].sum()),table_clear_candidates=int((table_clearance[sl]>=-.0005).sum()),
            seconds=time.monotonic()-started,asset=asset,trace=trace,
            limitations=['Geometry score is not a physics success','UR5e reachability and path feasibility are evaluated separately','No functional region or grasp-style guidance'])
    (directory/'generation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('GENERATION RESULT',asset['name'],'strict',report['strict_geometric_candidates'],'table clear',report['table_clear_candidates'],'seconds',report['seconds'],flush=True)
