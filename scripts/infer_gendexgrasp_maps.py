"""Frozen released GenDexGrasp CMap-CVAE inference on the shared five assets."""
import argparse,os,ast,hashlib,importlib.util,json,subprocess,time
from pathlib import Path
import numpy as np,torch,trimesh
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT/'vendor/GenDexGrasp'
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',default='SqrtFullRobots')
p.add_argument('--maps',type=int,default=32);p.add_argument('--seed',type=int,default=71)
p.add_argument('--preprocessing',choices=['sharp_lift','identity'],default='sharp_lift')
p.add_argument('--output',type=Path,default=ROOT/'artifacts/gendexgrasp/maps-v1');a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
checkpoint=REPO/'ckpts'/a.checkpoint;file=checkpoint/'src/utils_model/PointNetCVAE.py'
spec=importlib.util.spec_from_file_location('released_gendex_cvae',file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
model=module.PointNetCVAE(latent_size=128,encoder_layers_size=[4,64,128,512],decoder_global_feat_size=512,
                        decoder_pointwise_layers_size=[3,64,64],decoder_global_layers_size=[64,128,512],decoder_decoder_layers_size=[704,512,64,64,1])
weights=checkpoint/'weights/pointnet_cvae_model.pth'
model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
model=model.to('cuda:0').eval().requires_grad_(False)
# Execute only the official preprocessing definition, avoiding side effects and
# dataset/plotting imports in its old inference entry point.
tree=ast.parse((REPO/'inf_cvae.py').read_text());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='pre_process_sharp_clamp')
namespace={'torch':torch};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(REPO/'inf_cvae.py'),'exec'),namespace)
preprocess=namespace['pre_process_sharp_clamp']
split=json.loads((checkpoint/'split_train_validate_objects.json').read_text());assets=json.loads(Path(os.environ.get('TOOL_MANIFEST',ROOT/'artifacts/dexgraspnet/assets/manifest.json')).read_text())
metadata=[];started=time.monotonic()
for asset in assets:
    mesh=trimesh.load(asset['visual'],force='mesh',process=True)
    points,faces=trimesh.sample.sample_surface(mesh,2048,seed=rng);normals=np.asarray(mesh.face_normals)[faces]
    x=torch.tensor(points,dtype=torch.float32,device='cuda:0');latent=torch.randn(a.maps,128,device='cuda:0')
    with torch.inference_mode():
        raw=model.inference(x[None].expand(a.maps,-1,-1),latent)
        if raw.ndim==3:raw=raw.squeeze(-1)
        maps=torch.stack([preprocess(row[:,None].clone()).squeeze(-1) for row in raw]) if a.preprocessing=='sharp_lift' else raw.clone()
    if maps.shape!=(a.maps,2048) or not torch.isfinite(maps).all():raise RuntimeError(f'Invalid CMap output: {maps.shape}')
    out=a.output/asset['name'];out.mkdir(exist_ok=True)
    np.savez_compressed(out/'contact_maps.npz',points=points.astype(np.float32),normals=normals.astype(np.float32),
                        raw_values=raw.cpu().numpy(),values=maps.cpu().numpy(),latent=latent.cpu().numpy())
    # Disclose training overlap conservatively: the local YCB mesh is not proved
    # byte-identical to the training mesh, but object-family overlap is known.
    overlap={'drill':['ycb+power_drill'],'hammer':['ycb+hammer','contactdb+hammer']}.get(asset['name'],[])
    known_overlap=[name for name in overlap if name in split['train']]
    row=dict(object=asset['name'],maps=a.maps,points_per_map=2048,physical_scale_preserved=True,
             shared_point_cloud_across_latents=True,training_object_family_overlap=known_overlap,
             exact_training_mesh_identity_verified=False,ability_hand_seen_in_training=False,
             raw_range=[float(raw.min()),float(raw.max())],processed_range=[float(maps.min()),float(maps.max())],
             target_high_contact_counts=(maps>.5).sum(-1).cpu().tolist())
    metadata.append(row);(out/'inference.json').write_text(json.dumps(row,indent=2)+'\n');print('CONTACT MAPS',row,flush=True)
report=dict(method='GenDexGrasp',checkpoint=a.checkpoint,weights=str(weights),weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
            architecture_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            upstream_commit=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
            pretrained_inference=True,neural_training=False,preprocessing=a.preprocessing,seed=a.seed,objects=metadata,seconds=time.monotonic()-started)
(a.output/'inference.json').write_text(json.dumps(report,indent=2)+'\n')
print('FROZEN INFERENCE COMPLETE',report['seconds'],'seconds',flush=True)
