"""Verify new grasp-only evidence and archive its inputs/sources before completion."""
import argparse,csv,hashlib,json,math,shutil,subprocess,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args();O=a.output.resolve()
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
comparison=json.loads((O/'comparison.json').read_text());rows=comparison['rows'];errors=[];physical=0;loaded=0;replays=0;actual_peak_checks=0
control=json.loads((O/'controls/hammerhead/evaluation.json').read_text());assert len(control['records'])==18 and all(x['success'] for x in control['records'])
assert json.loads((O/'controls/gendex-reachable-map/report.json').read_text())['passed']
variants=['dgn-table-control','gendex-stock','graspit-auto','dro-root-corrected','dgn-free','gendex-identity300','dexzero-active']
decision=json.loads((O/'dro-training-decision.json').read_text()) if (O/'dro-training-decision.json').exists() else dict(trained=False,state='pending')
if decision.get('trained'):
 variants+=['dro-new-data']
 training=json.loads((O/'dro-training/status.json').read_text());dataset=json.loads((O/'dro-training/dataset.json').read_text())
 assert training['state']=='complete' and not training['smoke'] and training['epochs']==200 and training['pretrain_epochs']==100
 assert dataset['train_grasps']>=64 and dataset['validation_grasps']>=16 and not dataset['tools_in_training']
 assert not set(dataset['split']['train'])&set(dataset['split']['validation'])
 assert not {'hammer','drill','scissors','screwdriver','clamp'}&set(dataset['retained_by_object'])

assets=json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text())
for variant in variants:
 for seed in (81,82,83):
  for tool in assets:
   name=tool['name'];base=O/'physics'/variant/str(seed)/name/'static';path=base/'evaluation.json'
   if not path.exists():errors.append(f'Missing {variant}/{seed}/{name}');continue
   d=json.loads(path.read_text());physical+=1;assert d['protocol']==('native_airborne_retention' if variant=='dexzero-active' else 'static') and d['initially_airborne'] and not d['end_to_end_pickup'];assert d['selected_grasps']==32;assert d['retention_criterion_version']=='contact90-pose-window100ms-v3'
   spec=d['execution_parameters'];assert spec['hand_motor_effort_limit_nm']==1. and spec['friction']==.8;assert spec['control_profile']=='firm' and spec['hand_stiffness_nm_per_rad']==20. and spec['hand_damping']==.2
   assert d['closure_preload_rad']==(0. if variant=='dexzero-active' else .12) and len(d['records'])==32 and d['successes']==sum(x['success'] for x in d['records'])
   recording=np.load(base/'evaluation-replay.npz');assert all(np.isfinite(recording[k]).all() for k in ('joint_positions','object_poses','body_poses','forces'));replays+=1
   if not d['successes']:continue
   loadpath=O/'loads'/variant/str(seed)/name/'evaluation.json'
   if not loadpath.exists():errors.append(f'Missing loads {variant}/{seed}/{name}');continue
   lr=json.loads(loadpath.read_text());assert lr['baseline_report_sha256']==digest(path);assert lr['protocol']['criterion_version']=='contact90-pose-window100ms-v3';assert lr['conditions']==18 and lr['tested_grasps']==d['successes'];assert lr['execution_parameters']['control_profile']=='firm';assert lr['wrench_calibration']['passed'];assert lr.get('active_policy',False)==(variant=='dexzero-active')
   eligible={x['trial'] for x in d['records'] if x['success']};counts={t:0 for t in eligible}
   replay=np.load(loadpath.parent/'evaluation-replay.npz');assert all(np.isfinite(replay[k]).all() for k in ('joint_positions','object_poses','external_force','external_torque'));replays+=1
   for i,x in enumerate(lr['records']):
    assert x['source_trial'] in eligible;counts[x['source_trial']]+=1;loaded+=1
    if x['success']:
     assert x['settled'] and x['hold_frames']==600 and x['contact_frames']>=540 and x['final_stable_frames']>=60
     assert x['maximum_slip_m']<=.010001 and x['maximum_rotation_slip_degrees']<=15.001
     force=replay['external_force'][:,i];torque=replay['external_torque'][:,i]
     actual=((np.linalg.norm(force-np.array(x['peak_force_n']),axis=-1)<1e-4)&(np.linalg.norm(torque-np.array(x['peak_torque_nm']),axis=-1)<1e-4)).sum();assert actual>=95;actual_peak_checks+=1
   assert all(n==18 for n in counts.values())
# Original benchmark evidence must remain unchanged, including all old replays.
for rel,h in json.loads((O/'input-manifest.json').read_text()).items():assert digest(R/rel)==h,rel
preserved=0;original={}
for path in (R/'artifacts/experiment-audit-v1/original-result-hashes.json',R/'artifacts/comparison-v1/preserved-baselines-sha256.json',R/'artifacts/robustness-v1/preserved-baselines-sha256.json'):original.update(json.loads(path.read_text()))
for rel,h in original.items():assert digest(R/rel)==h,rel;preserved+=1
if errors and not a.allow_partial:raise RuntimeError(errors)
qualification=dict(DexGraspNet='Coupled Ability optimizer; free-space variant and paired table-objective control, common controller. Native-hand reproduction not established.',GenDexGrasp='Released frozen maps plus Ability fitting. Reachable-map oracle passed; requested-map agreement reported separately, thresholds are operational diagnostics.',GraspIt='Verified coupled model/native quality positive control; CONTACT-to-AUTO warm-start search and extra compute disclosed.',DRO_Grasp='New non-tool adaptation training completed; dataset scale remains limited.' if decision.get('trained') else 'New-data admission not met; old-model reconstruction ablation remains a small-data pilot, excluded from a qualified main ranking.',DexGrasp_Zero='Frozen actor remains active in PhysX through retention and loads, including UR5e wrist. Added fixed-object closure phase is disclosed; no object constraints in scored phases. Separate active-policy group, not an original licensed RaiSim reproduction.')
comparison.update(partial=bool(errors),qualification=qualification,dro_training=decision,verification_errors=errors)
(O/'comparison.json').write_text(json.dumps(comparison,indent=2))
with (O/'comparison.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else []);writer.writeheader();writer.writerows(rows)
lines=['Grasp-only v2 '+('PARTIAL' if errors else 'completed checks'), 'Same UR5e/right-large Ability, tools, firm PD20/.2,1Nm per simulated joint, operational coupling/range. Generators use .12rad preload; native actor controls targets.','All attempts counted; generator repeats reuse160unique poses per variant. Native active-policy episodes use32initializations/tool/reset seed; separate group.','Each retained grasp:18fresh independent gravity/pull/twist tests. Fixed wrist for generators; native actor/wrist active in separate group.5N pulls,.1Nm torques,10s peak.','Synthesis budgets/initializations differ and are recorded. This is a practical adapted-pipeline study, not equal-compute or exact paper reproduction.','','Variant | reset seed | 10s holds/160 | all18/160']
for variant in variants:
 for seed in (81,82,83):
  xs=[x for x in rows if x['variant']==variant and x['seed']==seed];lines.append(f"{variant} | {seed} | {sum(x['retained'] for x in xs)}/{sum(x['selected'] for x in xs)} | {sum(x['all18'] for x in xs)}/{sum(x['selected'] for x in xs)} ({len(xs)}/5tools)")
lines+=['','Qualification:']+[k+': '+v for k,v in qualification.items()]+['','DRO new training decision: '+json.dumps(decision),'','Controls: historical hammerhead18/18 under shared controller; GenDex8/8 attainable-map fits. These are diagnostic controls, not additional scored method successes.','Stable retention does not imply useful handle contact or functional tool use. Real actuator/friction/mass properties remain uncalibrated.','Per-tool and map-match details:comparison.csv; raw evaluation/replay files:physics/ and loads/.']
(O/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
# All plot points are per-reset rates. Ranges describe reset variation, not independent-synthesis confidence intervals.
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(11,5));xx=np.arange(len(variants));width=.35
for offset,key,title,color in ((-.5,'retained','10s retention','#3575b5'),(.5,'all18','All18loads','#26956c')):
 values=[];low=[];high=[]
 for variant in variants:
  rates=[sum(x[key] for x in rows if x['variant']==variant and x['seed']==seed)/max(1,sum(x['selected'] for x in rows if x['variant']==variant and x['seed']==seed))*100 for seed in (81,82,83)]
  avg=np.mean(rates);values.append(avg);low.append(avg-min(rates));high.append(max(rates)-avg)
 ax.bar(xx+offset*width,values,width,label=title,color=color,yerr=[low,high],capsize=3)
ax.set_xticks(xx,variants,rotation=30,ha='right');ax.set_ylabel('Attempts passing (%)');ax.set_title('Ability tool-grasp adaptations — common controller; differing synthesis budgets');ax.legend();ax.grid(axis='y',alpha=.2)
fig.text(.01,.01,'DRO pilot and native active-policy transfer are separate adaptation groups. Error bars: physics-reset range; generator candidates reused; native wrist/actor active. Handle suitability not scored.',fontsize=8);fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(O/'comparison.png',dpi=170);plt.close(fig)
archive=O/'source-archive';archive.mkdir(exist_ok=True);manifest={}
for source in [*sorted((R/'scripts').glob('*.py')),R/'python.sh',R/'python-dexzero.sh',R/'view-grasp-v2.sh',R/'GRASP_COMPARISON_V2.txt',O/'protocol.json',O/'input-manifest.json']:
 rel=source.relative_to(R);dest=archive/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest);manifest[str(rel)]=digest(source)
repos={}
for name in ('DexGraspNet-table','GenDexGrasp','DRO-Grasp','graspit','DexGrasp-Zero'):
 root=R/'vendor'/name;repos[name]=dict(commit=subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True).strip(),diff=subprocess.check_output(['git','-C',root,'diff'],text=True))
(archive/'vendor-provenance.json').write_text(json.dumps(repos,indent=2));(archive/'manifest.json').write_text(json.dumps(manifest,indent=2))
report=dict(passed=not errors,physical_cases=physical,loaded_trials=loaded,replays_finite=replays,successful_load_peaks_verified=actual_peak_checks,preserved_original_files=preserved,errors=errors,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
(O/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
