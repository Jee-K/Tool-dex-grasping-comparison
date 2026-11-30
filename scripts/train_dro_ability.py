"""Train released DRO architecture on physically retained non-tool Ability grasps."""
import argparse,hashlib,json,math,os,time
from pathlib import Path
import numpy as np,torch,trimesh
from scipy.spatial.transform import Rotation
from dro_psyonic import AbilityDRO,network,Encoder,dist2weight,infonce_loss,mean_order,multilateration,compute_link_pose,ROOT,REPO

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'artifacts/dro-grasp/training-v1')
p.add_argument('--pretrain-epochs',type=int,default=100);p.add_argument('--epochs',type=int,default=200)
p.add_argument('--pretrain-steps',type=int,default=32);p.add_argument('--batch-size',type=int,default=4);p.add_argument('--smoke',action='store_true')
p.add_argument('--label-versions',default='v2,v3');p.add_argument('--dataset-only',action='store_true')
p.add_argument('--label-root',type=Path,help='Separate generation/physics label root; original data remain unchanged')
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(91);np.random.seed(91);device='cpu' if a.dataset_only else 'cuda:0';started=time.monotonic()
base=ROOT/'artifacts/dro-grasp';hand=AbilityDRO(device);rng=np.random.default_rng(91)
label_base=a.label_root.resolve() if a.label_root else base
assets=json.loads((base/'general-assets/manifest.json').read_text());split=json.loads((base/'general-assets/split.json').read_text())
examples=[];clouds={};normals={};counts={};label_errors=[];label_rejections=[];teachers={}
for asset in assets:
    name=asset['name'];counts[name]=0
    for version in a.label_versions.split(','):
        report=label_base/f'teacher-physics-{version}'/name/'evaluation.json'
        if not report.exists():continue
        r=json.loads(report.read_text());g=np.load(label_base/f'teacher-generation-{version}'/name/'grasps.npz');count=0
        recording=np.load(report.parent/'evaluation-replay.npz');body_names=list(recording['body_names']);joint_names=list(recording['joint_names']);wrist_index=body_names.index('ability_hand')
        provenance=label_base/f'teacher-generation-{version}'/name/'generation.json'
        if provenance.exists():teachers[version]=json.loads(provenance.read_text()).get('method','DexGraspNet optimizer')
        for row in r['records']:
            if not row['success']:continue
            index=row['grasp_index'];trial=row['trial'];wrist=recording['body_poses'][-1,trial,wrist_index];obj=recording['object_poses'][-1,trial]
            objR=Rotation.from_quat(obj[3:]).as_matrix();R=objR.T@Rotation.from_quat(wrist[3:]).as_matrix();position=objR.T@(wrist[:3]-obj[:3])
            # Geometry labels describe the measured retained posture. Closing
            # setpoints include servo overdrive and are not attainable poses
            # while an object obstructs the fingers.
            measured=recording['joint_positions'][-1,trial]
            command=np.array([measured[joint_names.index(n)] for n in ('index_mcp','middle_mcp','ring_mcp','pinky_mcp','thumb_mcp','thumb_cmc')])
            for i,finger in enumerate(('index','middle','ring','pinky')):
                pip=measured[joint_names.index(finger+'_pip')]
                command[i]=(command[i]+1.05851325*(pip-.72349796))/(1+1.05851325**2)
            command=np.clip(command,hand.joints_lower.cpu().numpy()+.001,hand.joints_upper.cpu().numpy()-.001)
            q=np.r_[position,R[:,0],R[:,1],command]
            actual_points=[]
            for body,points in hand.points_by_body.items():
                actual=recording['body_poses'][-1,trial,body_names.index(hand.names[body])]
                world=points.cpu().numpy()@Rotation.from_quat(actual[3:]).as_matrix().T+actual[:3]
                actual_points.append((world-obj[:3])@objR)
            with torch.no_grad():fitted=hand.cloud(torch.tensor(q[None],device=device,dtype=torch.float32))[0].cpu().numpy()
            delta=fitted-np.concatenate(actual_points);rmse=float(np.sqrt(np.mean(delta**2)));maximum=float(np.linalg.norm(delta,axis=-1).max())
            error=dict(object=name,version=version,trial=trial,point_rmse_m=rmse,maximum_point_error_m=maximum)
            if rmse>.002 or maximum>.005:label_rejections.append(error);continue
            label_errors.append(error)
            examples.append(dict(object=name,q=q,trial=trial,grasp_index=index,version=version));count+=1
        counts[name]+=count
    mesh=trimesh.load(asset['visual'],force='mesh');points,faces=trimesh.sample.sample_surface(mesh,4096,seed=rng)
    clouds[name]=torch.tensor(points,dtype=torch.float32,device=device);normals[name]=torch.tensor(mesh.face_normals[faces],dtype=torch.float32,device=device)
train=[x for x in examples if x['object'] in split['train']];validation=[x for x in examples if x['object'] in split['validation']]
if a.smoke:
    # Pure plumbing check before teacher data is ready; never saved as trained benchmark model.
    if not train:
        q=hand.initial(n=8).cpu().numpy();train=[dict(object=split['train'][0],q=x) for x in q]
    if not validation:validation=train[:4]
else:
    assert a.dataset_only or (len(train)>=8 and len(validation)>=2), f'Insufficient retained non-tool data: train={len(train)}, validation={len(validation)}'
    assert not {'hammer','drill','clamp','scissors','screwdriver'}&set(counts)
data_report=dict(train_grasps=len(train),validation_grasps=len(validation),retained_by_object=counts,split=split,
                 provenance='Documented non-tool grasp teachers; physically validated labels with recorded admission gates',teachers=teachers,
                 label_versions=a.label_versions.split(','),label_root=str(label_base),posture='Retained final object-relative wrist pose; six-motor projection of measured joints, not preloaded servo targets',
                 hand_range=hand.range_profile,joint_lower=hand.joints_lower.cpu().tolist(),joint_upper=hand.joints_upper.cpu().tolist(),
                 measured_posture_fit=label_errors,rejected_posture_fits=label_rejections,
                 tools_in_training=False,smoke=a.smoke,seed=91,validation_scope='All retained held-out examples, fixed-seed prior; grasp-weighted MAE',
                 source_sha256={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (REPO/'model').glob('*.py')})
(a.output/'dataset.json').write_text(json.dumps(data_report,indent=2)+'\n')
np.savez_compressed(a.output/'training-labels.npz',q=np.stack([x['q'] for x in train]) if train else np.empty((0,15)),objects=np.array([x['object'] for x in train]))
np.savez_compressed(a.output/'validation-labels.npz',q=np.stack([x['q'] for x in validation]) if validation else np.empty((0,15)),objects=np.array([x['object'] for x in validation]))
if a.dataset_only:
    print(json.dumps(data_report,indent=2),flush=True);raise SystemExit(0)
def status(**fields):
    fields.update(pid=os.getpid(),seconds=time.monotonic()-started)
    (a.output/'status.json').write_text(json.dumps(fields,indent=2)+'\n');print(fields,flush=True)
def sample(rows,batch,noise=True,chosen=None):
    if chosen is None:chosen=[rows[int(rng.integers(len(rows)))] for _ in range(batch)]
    batch=len(chosen)
    q=torch.tensor(np.stack([x['q'] for x in chosen]),dtype=torch.float32,device=device)
    with torch.no_grad():target=hand.cloud(q);initial=hand.cloud(hand.initial(q));indices=torch.randint(4096,(batch,512),device=device)
    obj=torch.stack([clouds[x['object']][indices[i]] for i,x in enumerate(chosen)])
    if noise:obj=obj+.002*torch.randn_like(obj)
    return chosen,initial,obj,target
def depth_loss(points,rows):
    fixed=torch.stack([clouds[x['object']] for x in rows]);normal=torch.stack([normals[x['object']] for x in rows])
    distance,index=torch.cdist(points,fixed).min(-1);ii=index[:,:,None].expand(-1,-1,3)
    delta=points-fixed.gather(1,ii);n=normal.gather(1,ii)
    return (distance*((delta*n).sum(-1)<0)).mean()

encoder=Encoder(512).to(device);optimizer=torch.optim.Adam(encoder.parameters(),lr=1e-4)
pretrain_epochs=1 if a.smoke else a.pretrain_epochs
for epoch in range(pretrain_epochs):
    encoder.train();losses=[];orders=[]
    for step in range(2 if a.smoke else a.pretrain_steps):
        with torch.no_grad():
            q=hand.initial(n=8);q[:,9:]=hand.joints_lower+torch.rand((8,6),device=device)*(hand.joints_upper-hand.joints_lower)
            first=hand.cloud(q);second=hand.cloud(hand.initial(q));first-=first.mean(1,keepdim=True);second-=second.mean(1,keepdim=True)
        optimizer.zero_grad();phi1=encoder(first);phi2=encoder(second)
        loss,similarity=infonce_loss(phi1,phi2,dist2weight(first,lambda x:torch.tanh(10*x)),.1)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite encoder loss')
        loss.backward();optimizer.step();losses.append(float(loss));orders.append(float(mean_order(similarity)))
    torch.save(encoder.state_dict(),a.output/'encoder-latest.pt')
    status(state='pretraining',epoch=epoch+1,epochs=pretrain_epochs,loss=float(np.mean(losses)),mean_order=float(np.mean(orders)))
    if (epoch+1)%10==0:torch.save(encoder.state_dict(),a.output/f'encoder-{epoch+1}.pt')
torch.save(encoder.state_dict(),a.output/'encoder.pt');del optimizer,encoder;torch.cuda.empty_cache()
net=network('train',a.output/'encoder.pt',device);optimizer=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=1e-4)
history=[];best=math.inf;skips=0;epochs=1 if a.smoke else a.epochs
steps=2 if a.smoke else max(8,math.ceil(len(train)/a.batch_size))
def validate_prior():
    global rng
    net.eval();net.mode='validate';values=[]
    torch_state=torch.cuda.get_rng_state();torch_cpu_state=torch.get_rng_state();original_rng=rng;global_np_state=np.random.get_state()
    torch.manual_seed(991);np.random.seed(991);rng=np.random.default_rng(991)
    try:
        with torch.no_grad():
            for start in range(0,len(validation),a.batch_size):
                subset=validation[start:start+a.batch_size]
                rows,initial,obj,target=sample(validation,len(subset),False,chosen=subset)
                prediction=net(initial,obj)['dro'];values.extend((prediction-torch.cdist(target,obj)).abs().mean((1,2)).cpu().tolist())
    finally:
        torch.cuda.set_rng_state(torch_state);torch.set_rng_state(torch_cpu_state);rng=original_rng;np.random.set_state(global_np_state)
    return float(np.mean(values))
baseline=validate_prior()
(a.output/'baseline-validation.json').write_text(json.dumps(dict(validation_prior_distance_mae=baseline,validation_examples=len(validation),
    scope='After hand-encoder pretraining, before main network training; same full held-out set and fixed prior as checkpoint selection'),indent=2)+'\n')
for epoch in range(epochs):
    net.train();net.encoder_robot.eval();net.mode='train';losses=[];terms=[]
    for step in range(steps):
        rows,initial,obj,target=sample(train,a.batch_size);optimizer.zero_grad()
        output=net(initial,obj,target);dro=output['dro'];mu=output['mu'];logvar=output['logvar']
        gt=torch.cdist(target,obj);lr=(dro-gt).abs().mean();kl=-.5*(1+logvar-mu.square()-logvar.exp()).sum();lkl=(torch.sqrt(1+kl.square())-1)*.01
        mlat=multilateration(dro,obj);transformed,points=compute_link_pose([hand.links_pc]*a.batch_size,mlat)
        with torch.no_grad():truth,_=compute_link_pose([hand.links_pc]*a.batch_size,target)
        se3=[]
        for predicted,expected in zip(transformed,truth):
            for name,T in predicted.items():
                E=expected[name];trace=torch.trace(T[:3,:3].T@E[:3,:3]);angle=torch.acos(((trace-1)/2).clamp(-1+1e-6,1-1e-6))
                se3.append((T[:3,3]-E[:3,3]).norm()+angle)
        lse3=torch.stack(se3).mean()*.01;ldepth=depth_loss(points,rows);loss=lr+lkl+lse3+ldepth
        if not torch.isfinite(loss):skips+=1;continue
        loss.backward()
        finite=all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        if not finite:skips+=1;optimizer.zero_grad();continue
        optimizer.step();losses.append(float(loss));terms.append([float(lr),float(lkl),float(lse3),float(ldepth)])
    if not losses:raise RuntimeError('All training updates nonfinite')
    # Evaluate prior samples, with a fixed seed and without touching train RNG state.
    value=validate_prior();record=dict(epoch=epoch+1,loss=float(np.mean(losses)),loss_terms=np.mean(terms,0).tolist(),validation_prior_distance_mae=value,skipped_updates=skips)
    history.append(record);(a.output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    payload=dict(model=net.state_dict(),epoch=epoch+1,architecture=dict(emb_dim=512,latent_dim=64,points=512),dataset=data_report,history=history)
    torch.save(payload,a.output/'latest.pt')
    if value<best:best=value;torch.save(payload,a.output/'best.pt')
    if (epoch+1)%20==0:torch.save(payload,a.output/f'epoch-{epoch+1}.pt')
    status(state='training',epochs=epochs,best_validation_mae=best,**record)
status(state='complete',epochs=epochs,pretrain_epochs=pretrain_epochs,train_grasps=len(train),validation_grasps=len(validation),best_validation_mae=best,baseline_validation_mae=baseline,skipped_updates=skips,smoke=a.smoke)
