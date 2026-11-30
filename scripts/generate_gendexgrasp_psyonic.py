"""Fit the constrained Ability hand to frozen GenDexGrasp contact maps."""
import argparse,os,hashlib,json,time
from pathlib import Path
import mujoco,numpy as np,torch
from gendexgrasp_psyonic import PsyonicCMapAdam,fit_metrics,ROOT,REPO
from dexgraspnet_psyonic import ToolObject,MOTORS
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--maps',type=Path,default=ROOT/'artifacts/gendexgrasp/maps-v1')
p.add_argument('--output',type=Path,required=True);p.add_argument('--object',default='all')
p.add_argument('--particles',type=int,default=32);p.add_argument('--iterations',type=int,default=100)
p.add_argument('--maps-per-batch',type=int,default=4);p.add_argument('--limit-maps',type=int,default=32)
p.add_argument('--fused-nearest',action='store_true')
p.add_argument('--seed',type=int,default=71);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(a.seed);np.random.seed(a.seed)
import gendexgrasp_psyonic as adapter
adapter.USE_FUSED_NEAREST=a.fused_nearest
all_assets=json.loads(Path(os.environ.get('TOOL_MANIFEST',ROOT/'artifacts/dexgraspnet/assets/manifest.json')).read_text())
assets=[x for x in all_assets if a.object=='all' or x['name']==a.object]
inference=json.loads((a.maps/'inference.json').read_text());device='cuda:0'

def self_collisions(hand,motors):
    model=hand.model;data=mujoco.MjData(model);bodies=set(hand.bodies);result=[]
    for q in motors:
        values=dict(zip(MOTORS,q))
        for f in ('index','middle','ring','pinky'):values[f+'_pip']=np.clip(.72349796+1.05851325*values[f+'_mcp'],.767,2.609)
        for name,value in values.items():
            j=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name);data.qpos[model.jnt_qposadr[j]]=value
        mujoco.mj_forward(model,data);bad=False
        for contact in data.contact[:data.ncon]:
            if contact.dist>=-.0005:continue
            b1,b2=[int(model.geom_bodyid[int(g)]) for g in (contact.geom1,contact.geom2)]
            if b1 not in bodies or b2 not in bodies or b1==b2:continue
            if model.body_parentid[b1]==b2 or model.body_parentid[b2]==b1:continue
            bad=True;break
        result.append(bad)
    return np.asarray(result,dtype=bool)

for asset in assets:
    directory=a.output/asset['name'];directory.mkdir(exist_ok=True)
    if (directory/'generation.json').exists():print('Already generated',asset['name'],flush=True);continue
    data=np.load(a.maps/asset['name']/'contact_maps.npz');total=min(a.limit_maps,len(data['values']))
    selected=[];all_particles=[];trace=[];started=time.monotonic()
    for begin in range(0,total,a.maps_per_batch):
        count=min(a.maps_per_batch,total-begin);batch=count*a.particles
        goal=torch.tensor(np.c_[data['points'],data['normals'],data['values'][begin]],device=device,dtype=torch.float32)
        model=PsyonicCMapAdam('psyonic',num_particles=batch,learning_rate=.005,init_rand_scale=.5,device=device)
        model.reset(goal,f'{asset["name"]}-{begin}','align_dist');model.particles_per_map=a.particles
        targets=torch.tensor(data['values'][begin:begin+count],device=device)
        model.contact_value_goal=targets.repeat_interleave(a.particles,0)
        for step in range(a.iterations):
            model.step()
            if step%25==0 or step+1==a.iterations:
                row=dict(object=asset['name'],first_map=begin,map_count=count,iteration=step+1,min_energy=float(model.energy.detach().min()),seconds=time.monotonic()-started)
                trace.append(row);(a.output/'progress.json').write_text(json.dumps(row,indent=2)+'\n');print('GenDex fit',row,flush=True)
        with torch.no_grad():
            model.handmodel.update_kinematics(model.q_current)
            energy=model.compute_energy().detach();stats=fit_metrics(model)
            q=model.q_current.detach().clone();motors=q[:,9:].cpu().numpy()
            geometry_seed=71+next(i for i,x in enumerate(all_assets) if x['name']==asset['name'])
            obj=ToolObject(asset,batch,device,2000,geometry_seed)
            maximum_penetration=model.handmodel.cal_distance(obj.surface_points_tensor).max(-1).values.clamp_min(0)
            table_clearance=model.handmodel.cal_dis_plane(obj.plane_parameters).min(-1).values
            self_bad=torch.tensor(self_collisions(model.handmodel,motors),device=device)
            feasible=(maximum_penetration<=.002)&~self_bad
            for local in range(count):
                lo=local*a.particles;hi=lo+a.particles
                energies=energy[lo:hi];mask=feasible[lo:hi]
                # Prefer a genuinely feasible hand, while retaining the map as
                # a failed case if no particle satisfies the hand constraints.
                best=int(torch.where(mask,energies,torch.inf).argmin()) if mask.any() else int(energies.argmin())
                index=lo+best;raw_best=lo+int(energies.argmin())
                record=dict(map_index=begin+local,particle_index=best,raw_best_particle_index=raw_best-lo,
                            selection='lowest_energy_hand_feasible' if mask.any() else 'no_hand_feasible_particle',
                            q=q[index].cpu().numpy(),translation=q[index,:3].cpu().numpy(),
                            rotation=model.handmodel.global_rotation[index].cpu().numpy(),motors=motors[index],energy=float(energy[index]),
                            maximum_penetration=float(maximum_penetration[index]),table_clearance=float(table_clearance[index]),
                            hand_self_collision=bool(self_bad[index]),hand_geometry_feasible=bool(feasible[index]),
                            contact_map_mae=float(stats['mae'][index]),contact_map_precision=float(stats['precision'][index]),
                            contact_map_recall=float(stats['recall'][index]),contact_map_f1=float(stats['f1'][index]),
                            target_has_high_contacts=bool(stats['active'][index]),contact_map_match_passed=bool(stats['match_passed'][index]),
                            contact_map_match_feasible=bool(stats['match_passed'][index]&feasible[index]),
                            target_high_contact_count=int((targets[local]>.5).sum()),joint_projection_events=int(model.limit_projection_events[index]),
                            feasible_particles=int(mask.sum()),matched_particles=int(stats['match_passed'][lo:hi].sum()),
                            predicted_contact=stats['contact'][index].cpu().numpy())
                selected.append(record)
                all_particles.append(dict(map_index=begin+local,q=q[lo:hi].cpu().numpy(),energy=energy[lo:hi].cpu().numpy(),
                                          fit_mae=stats['mae'][lo:hi].cpu().numpy(),fit_f1=stats['f1'][lo:hi].cpu().numpy(),
                                          feasible=feasible[lo:hi].cpu().numpy(),matched=stats['match_passed'][lo:hi].cpu().numpy()))
        np.savez_compressed(directory/'partial-selected.npz',**{k:np.asarray([x[k] for x in selected]) for k in selected[0] if k!='q'})
        del model,obj;torch.cuda.empty_cache()
    arrays={k:np.asarray([x[k] for x in selected]) for k in selected[0] if k!='q'}
    arrays['strict_geometric_valid']=arrays['hand_geometry_feasible']&(arrays['table_clearance']>=-.0005)
    arrays['motor_names']=np.array(MOTORS)
    np.savez_compressed(directory/'grasps.npz',**arrays)
    np.savez_compressed(directory/'all-particles.npz',q=np.stack([x['q'] for x in all_particles]),energy=np.stack([x['energy'] for x in all_particles]),
                        fit_mae=np.stack([x['fit_mae'] for x in all_particles]),fit_f1=np.stack([x['fit_f1'] for x in all_particles]),
                        feasible=np.stack([x['feasible'] for x in all_particles]),matched=np.stack([x['matched'] for x in all_particles]))
    report=dict(method='GenDexGrasp',object=asset['name'],candidates=total,maps=total,particles_per_map=a.particles,raw_optimized_particles=total*a.particles,
                iterations=a.iterations,learning_rate=.005,hand_surface_samples_per_link=128,object_surface_samples=2048,
                initialization_pad_normal=[0,1,0],initialization_audit='artifacts/ability-pad-direction-audit.json',
                nearest_pair_backend='Fused aligned search + stock cdist penetration; loss/gradient verified' if a.fused_nearest else 'PyTorch pair search',
                geometry_check_surface_seed=geometry_seed,
                inference=inference['checkpoint'],weights_sha256=inference['weights_sha256'],pretrained_inference=True,neural_training=False,
                official_optimizer_source_sha256=hashlib.sha256((REPO/'utils_model/CMapAdam.py').read_bytes()).hexdigest(),
                energy='Released aligned-distance + normal-based penetration loss; memory-efficient equivalent, loss/gradient verified',
                constraints='Hard motor-limit projection, coupled PIP FK, collision-aware particle selection; common physics filters unchanged',
                strict_geometry_definition='Hand collision feasible, <=2mm sampled object penetration, >=-0.5mm table clearance; excludes contact-map fit',
                strict_geometric_candidates=int(arrays['strict_geometric_valid'].sum()),table_clear_candidates=int((arrays['table_clearance']>=-.0005).sum()),
                selected_hand_feasible=int(arrays['hand_geometry_feasible'].sum()),selected_contact_matches=int(arrays['contact_map_match_passed'].sum()),
                selected_feasible_contact_matches=int(arrays['contact_map_match_feasible'].sum()),
                match_criterion=dict(mae_max=.10,high_contact_threshold=.5,f1_min=.5,requires_nonempty_high_contact_target=True,
                                    note='Operational diagnostic thresholds, not an official GenDexGrasp success criterion'),
                selected_match_mae=arrays['contact_map_mae'].tolist(),selected_match_f1=arrays['contact_map_f1'].tolist(),
                caveat='Failed numerical fits within this budget do not prove mathematical unreachability.',
                seconds=time.monotonic()-started,trace=trace,asset=asset)
    (directory/'generation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('GENDEX GENERATION RESULT',{k:report[k] for k in ['object','maps','raw_optimized_particles','selected_hand_feasible','selected_contact_matches','selected_feasible_contact_matches','seconds']},flush=True)
