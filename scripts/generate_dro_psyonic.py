"""Released distance prediction/multilateration with constrained coupled Ability fitting."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,torch,trimesh
from scipy.spatial.transform import Rotation
from dro_psyonic import AbilityDRO,network,multilateration,compute_link_pose,ROOT
from dro_reconstruction import reconstruct
from dexgraspnet_psyonic import ToolObject,MOTORS
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,default=ROOT/'artifacts/dro-grasp/training-v1/best.pt')
p.add_argument('--output',type=Path,default=ROOT/'artifacts/dro-grasp/generation-v1');p.add_argument('--iterations',type=int,default=64)
p.add_argument('--seed',type=int,default=71)
p.add_argument('--root-initialization',choices=['predicted-palm','legacy'],default='predicted-palm');a=p.parse_args()
torch.set_num_threads(2);torch.manual_seed(a.seed);np.random.seed(a.seed);device='cuda:0';hand=AbilityDRO(device)
checkpoint=torch.load(a.checkpoint,map_location=device,weights_only=True);assert not checkpoint['dataset'].get('smoke',False),'Never benchmark smoke weights'
net=network('validate',None,device);net.load_state_dict(checkpoint['model'],strict=True);net.cfg.pretrain='frozen Ability encoder';net.eval().requires_grad_(False)
assets=json.loads((ROOT/'artifacts/dexgraspnet/assets/manifest.json').read_text());rng=np.random.default_rng(a.seed)
def to_pose(parameters):
    v=parameters[:,3:6];angle=v.norm(dim=-1,keepdim=True);axis=v/angle.clamp_min(1e-8)
    x,y,z=axis.unbind(-1);zero=torch.zeros_like(x)
    K=torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),-1).reshape(-1,3,3)
    R=torch.eye(3,device=device)+torch.sin(angle)[:,:,None]*K+(1-torch.cos(angle))[:,:,None]*(K@K)
    return torch.cat((parameters[:,:3],R[:,:,0],R[:,:,1],parameters[:,6:]),-1)
for asset_index,asset in enumerate(assets):
    name=asset['name'];out=a.output/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'generation.json').exists():continue
    started=time.monotonic();mesh=trimesh.load(asset['visual'],force='mesh');points,_=trimesh.sample.sample_surface(mesh,512,seed=rng)
    obj=torch.tensor(points,dtype=torch.float32,device=device)[None].expand(32,-1,-1)
    with torch.no_grad():
        initial=hand.initial(n=32);cloud=hand.cloud(initial);distance=net(cloud,obj)['dro'];target=multilateration(distance,obj)
        transforms,rigid=compute_link_pose(hand.links_pc,target,is_train=False)
    # Start the coupled fit at the released SE3 projection's predicted palm.
    # The separate exact-distance oracle verified this path independently.
    root=transforms['ability_hand'] if a.root_initialization=='predicted-palm' else None
    pose,best_energy,trace=reconstruct(hand,initial,rigid,root,iterations=a.iterations)
    with torch.no_grad():
        actual=hand.cloud(pose);distance_mae=(torch.cdist(actual,obj)-distance).abs().mean((1,2))
        obj_geometry=ToolObject(asset,32,device,2000,71+asset_index)
        penetration=hand.cal_distance(obj_geometry.surface_points_tensor).max(-1).values.clamp_min(0);clearance=hand.cal_dis_plane(obj_geometry.plane_parameters).min(-1).values
        valid=torch.isfinite(pose).all(-1)&torch.isfinite(best_energy);strict=valid&(penetration<=.002)&(clearance>=-.0005)
        rotations=hand.global_rotation.detach().cpu().numpy();translations=pose[:,:3].cpu().numpy();motors=pose[:,9:].cpu().numpy()
    np.savez_compressed(out/'grasps.npz',translation=translations,rotation=rotations,motors=motors,energy=best_energy.cpu().numpy(),
        predicted_distance_mae=distance_mae.cpu().numpy(),synthesis_valid=valid.cpu().numpy(),maximum_penetration=penetration.cpu().numpy(),
        table_clearance=clearance.cpu().numpy(),strict_geometric_valid=strict.cpu().numpy(),motor_names=np.array(MOTORS))
    np.savez_compressed(out/'distance-predictions.npz',object_points=points,predicted_distances=distance.cpu().numpy(),multilaterated_points=target.cpu().numpy(),rigid_link_points=rigid.cpu().numpy())
    report=dict(method='DRO-Grasp',object=name,candidates=32,latent_samples=32,iterations=a.iterations,points=512,neural_training=True,
                architecture='Released D(R,O) Network, emb512 latent64; Ability-specific pretrain and grasp training',
                inference='Released distance prediction -> released multilateration -> released per-link SE3 projection',
                hand_optimizer=f'{a.iterations} damped Gauss-Newton steps on actual coupled Ability point anchors; hard motor bounds',root_initialization=a.root_initialization,seed=a.seed,
                ranking='One output per latent sample; ascending anchor MSE, before all physics outcomes',
                checkpoint=str(a.checkpoint),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),training_epoch=checkpoint['epoch'],dataset=checkpoint['dataset'],
                strict_geometric_candidates=int(strict.sum()),table_clear_candidates=int((clearance>=-.0005).sum()),trace=trace,seconds=time.monotonic()-started,asset=asset,
                limitations=['Coupled-hand reconstruction is an adapted solver, not stock unconstrained hand IK','Dataset scale/quality and adaptation cost reported separately'])
    (out/'generation.json').write_text(json.dumps(report,indent=2)+'\n');print('DRO GENERATION',name,report['seconds'],flush=True)
