"""Report repaired experiments without conflating budget or execution variants."""
import json, hashlib, csv, subprocess, shutil, time
from pathlib import Path
from collections import Counter
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1'
def read(p):return json.loads(p.read_text())
def totals(p):
 if not p.exists():return None
 st=p.parent/'status.json'
 if st.exists() and read(st).get('state')!='complete':return None
 rows=read(p)['rows'];return dict(selected=sum(r.get('static_selected',r.get('episodes',0)) for r in rows),air_holds=sum(r.get('static_successes',0) for r in rows),pickups=sum(r.get('pickup_successes',r.get('successes',0)) for r in rows),rows=rows)
fixed={m:totals(O/'material-corrected'/m/'summary.json') for m in ('dexgraspnet','gendexgrasp','graspit','dro-grasp','dexgrasp-zero')}
variants={m:totals(O/p/'summary.json') for m,p in [('DexGraspNet pad-only diagnostic,64starts','dexgraspnet-pad64-physics'),('DexGraspNet matched synthesis bug fixes,32starts','final-corrected/dexgraspnet-matched32'),('GraspIt quality-guided default friction 2.0, 64 starts','graspit-quality64-physics'),('GraspIt matched friction 0.8, 64 starts x1000','graspit-quality64-mu08-physics'),('GraspIt direct epsilon+volume,32 starts @60CPU-s','final-corrected/graspit-auto32-mu08-60cpu'),('DRO revised robust-label adaptation,legacy controller','dro-v2-physics'),('DRO revised robust-label adaptation,firm controller','dro-v2-firm-physics'),('GraspIt limited range + firm controller,32 starts @60CPU-s','limitedrange-firm-physics'),('GraspIt full manufacturer range + firm controller,32 starts @60CPU-s','fullrange-firm-physics')]}
final={name:totals(O/('pose-aware-corrected' if name in ('dexgraspnet','gendexgrasp','graspit','dro-grasp') else 'final-corrected')/name/'summary.json') for name in ('dexgraspnet','gendexgrasp','graspit','dro-grasp','dexgraspnet-matched32','graspit-auto32-mu08-60cpu')}
robust=[]
for p in sorted((O/'corrected-robustness').glob('*/*/evaluation.json')):
 d=read(p);by={}
 for row in d['records']:by.setdefault(row['source_trial'],[]).append(row)
 def passes(rows,group):return len([r for r in rows if r['group']==group])==6 and all(r['success'] for r in rows if r['group']==group)
 robust.append(dict(variant=p.parent.parent.name,object=d['object'],selected=d['baseline_selected'],retained=d['baseline_retained'],tested=d['tested_grasps'],loaded_trials=len(d['records']),all18=sum(len(rows)==18 and all(r['success'] for r in rows) for rows in by.values()),all_gravity=sum(passes(rows,'gravity') for rows in by.values()),all_pull=sum(passes(rows,'pull') for rows in by.values()),all_twist=sum(passes(rows,'twist') for rows in by.values()),individual_passes=sum(r['success'] for r in d['records'])))
ready=all((O/name).exists() and read(O/name).get('state')=='complete' for name in ('final-robustness-status.json','limitedrange-firm-evaluation-status.json','fullrange-firm-evaluation-status.json'))
report=dict(evaluation_state='complete' if ready else 'running',updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),followup=read(O/'followup-status.json'),matched_material_correction=fixed,final_repaired_pipelines=final,additional_search_variants=variants,robustness=robust,teacher_admission=read(O/'teacher-admission-direct.json') if (O/'teacher-admission-direct.json').exists() else read(O/'teacher-admission.json') if (O/'teacher-admission.json').exists() else None,
 earlier_guided_teacher_admission=read(O/'teacher-admission.json') if (O/'teacher-admission.json').exists() else None,
 training_decision=read(O/'dro-training-decision-direct.json') if (O/'dro-training-decision-direct.json').exists() else read(O/'dro-training-decision.json') if (O/'dro-training-decision.json').exists() else None,
 native_reference=read(O/'graspit-native-mug-auto-60cpu/report.json') if (O/'graspit-native-mug-auto-60cpu/report.json').exists() else None,
 method_qualification={'DexGraspNet':'Hand-adapted optimizer; geometry backend and contact candidates corrected','GenDexGrasp':'Frozen released contact maps; physical holds are not valid requested-map matches','GraspIt':'Custom coupled hand verified by FK; native objective/build positive control passed; bounded search reported','DRO-Grasp':'Only prior19-label small-data pilot evaluated; revised robust-label adaptation NOT trained if data insufficient','DexGrasp-Zero':'Separate frozen-policy transfer with simulator/control/coupling differences; not native author reproduction'},
 gendex_convergence=read(O/'gendex-convergence-comparison.json') if (O/'gendex-convergence-comparison.json').exists() else None,
 findings=['Physics material did not bind instanced collision meshes; root binding verified on actual collider proxies','Ability FSR sensor centers were inside collision hulls; contact candidates now projected onto collision skin','Overlapping convex object pieces were treated as a concatenated solid; corrected union sign passes independent containment oracle','GraspIt forced Qhull pointer ABI against system struct ABI; quality crashed; compatibility repaired and positive-epsilon grasps synthesized','Native Barrett/mug reference passed1/4 with released AUTO_GRASP_QUALITY_ENERGY at6000 steps; guided objective0/4 at6000 and50000. Final GraspIt uses native epsilon+volume objective, not guided volume/proximity','GraspIt native actual-contact friction defaulted to rubber/rubber 2.0 versus benchmark 0.8; matched-friction generation now isolated and explicitly verified','Nominal flat-plane tabletop prefilter falsely rejected4 frozen DGN candidates at their settled poses; removed it in favor of actual full collision checking; affected acquisition comparison rerun','Three IK starts missed valid arm configurations:3 of28 sampled rejections rescued by12 fixed fallback starts; final reruns use expanded search','Old DRO labels used preloaded servo targets instead of measured retained postures; measured-posture projection now used with fit rejection'],
 limitations=['All methods are hand/robot/simulator adaptations, not exact native-author benchmarks','Material-only reruns reuse identical original synthesized candidates and budgets','New GraspIt run changes objective to native guided autograsp quality and has 64 starts; not an isolated ABI ablation','New DGN run changes signed-solid representation and contact candidates and has 64 starts; do not compare raw counts to 32-start baseline','Air retention starts already grasped and does not demonstrate acquisition','Load screen keeps wrist fixed and changes tool loading direction; not actual arm reorientation','Effort/friction/dynamics remain assumed, not calibrated on physical Ability hardware; tool COM at centered-frame origin and bounding-box inertia, not measured/original URDF inertial properties','Native policy transfer differs from released RaiSim setup; zero transfer success does not establish method failure','DRO teacher/data scale is an adaptation limitation; tools are excluded; no relaxed load gate'])
if (O/'dro-training-v2/status.json').exists() and read(O/'dro-training-v2/status.json').get('state')=='complete':
 report['method_qualification']['DRO-Grasp']='Revised Ability adaptation trained on physically robust non-tool examples, measured-pose labels and held-out objects; sample counts and model metrics reported, still a small-data adaptation'
report['manual_capability_control']={}
for profile in ('legacy','firm'):
 base=O/'manual-hammer-control'/profile/'hammer';path=base/'static/evaluation.json'
 if path.exists():
  d=read(path);row=dict(selected=d['selected_grasps'],retained=d['successes'])
  if (base/'loads/evaluation.json').exists():
   load=read(base/'loads/evaluation.json');by={}
   for x in load['records']:by.setdefault(x['source_trial'],[]).append(x)
   row['all18']=sum(len(rows)==18 and all(x['success'] for x in rows) for rows in by.values());row['all6gravity']=sum(all(x['success'] for x in rows if x['group']=='gravity') for rows in by.values())
  report['manual_capability_control'][profile]=row
(O/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['UR5e + right-large PSYONIC experiment audit', 'Updated '+report['updated_utc'], 'FINAL evaluation state: '+report['evaluation_state']+'; archive completion requires completion.json','','Matched 32-start material-only correction (air retention / table pickup):']
old={'dexgraspnet':8,'gendexgrasp':17,'graspit':47,'dro-grasp':0}
for name,row in fixed.items():
 if row:
  if name=='dexgrasp-zero':lines.append(f"{name}: {row['pickups']}/{row['selected']} native-policy pickup; initialized air retention NOT TESTED")
  else:lines.append(f"{name}: {row['air_holds']}/{row['selected']} air, {row['pickups']}/{row['selected']} pickup; former air {old[name]}/160")
lines+=['','Final repaired pipelines: matched friction and fixed fallback IK (separate from material-only diagnostic):']
for name,row in final.items():
 if row:
  suffix=('; matched physical successes '+str(sum(r.get('static_matched_successes',0) for r in row['rows']))) if name=='gendexgrasp' else ''
  if name=='dro-grasp':suffix+='; PRIOR small-data pilot only, new robust-data adaptation not qualified'
  lines.append(f"{name}: {row['air_holds']}/{row['selected']} air, {row['pickups']}/{row['selected']} pickup"+suffix)
lines+=['','Additional search variants (separate budgets/objectives):']
for name,row in variants.items():
 if row:lines.append(f"{name}: {row['air_holds']}/{row['selected']} air, {row['pickups']}/{row['selected']} pickup")
lines+=['','Loaded robustness by completed variant (all18 / all6gravity; conditional among retained states):']
for variant in sorted({r['variant'] for r in robust}):
 rows=[r for r in robust if r['variant']==variant];n=sum(r['tested'] for r in rows);a=sum(r['all18'] for r in rows);g=sum(r['all_gravity'] for r in rows)
 lines.append(f'{variant}: all18 {a}/{n}, all6gravity {g}/{n}; {sum(r["loaded_trials"] for r in rows)} loaded trials')
if report['teacher_admission']:lines+=['','Non-tool robust-label admission:',json.dumps(report['teacher_admission'])]
if report['manual_capability_control']:lines+=['','Separate manual geometry capability controls (NOT method results):',json.dumps(report['manual_capability_control'])]
lines+=['','Method qualification:']+[name+': '+text for name,text in report['method_qualification'].items()]
lines+=['','Verified setup defects:']+report['findings']+['','Interpretation and limits:']+report['limitations']
(O/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
if robust:
 with (O/'robustness.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(robust[0]));w.writeheader();w.writerows(robust)
try:
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 names=list(old);fig,axes=plt.subplots(1,2,figsize=(14,5.3));x=list(range(len(names)))
 axes[0].bar([i-.18 for i in x],[old[n]/160*100 for n in names],width=.36,label='Former material binding')
 axes[0].bar([i+.18 for i in x],[fixed[n]['air_holds']/fixed[n]['selected']*100 for n in names],width=.36,label='Corrected material binding')
 axes[0].set_xticks(x,['DexGraspNet','GenDexGrasp','GraspIt','DRO'],rotation=15);axes[0].set_ylabel('Initialized 10s retention (%)');axes[0].set_title('Matched candidates: 160 per method');axes[0].legend(fontsize=8)
 vr=[(n,row) for n,row in variants.items() if row];axes[1].bar(range(len(vr)),[row['air_holds']/row['selected']*100 for _,row in vr],color='#478b64');axes[1].set_xticks(range(len(vr)),[n.replace(', ','\n') for n,_ in vr],fontsize=7,rotation=15);axes[1].set_title('Additional search variants; different budgets');axes[1].set_ylabel('Initialized 10s retention (%)')
 for i,(_,row) in enumerate(vr):axes[1].text(i,row['air_holds']/row['selected']*100+.2,f"{row['air_holds']}/{row['selected']}",ha='center')
 fig.suptitle('Repaired grasp experiments — retention is not pickup or loaded stability');fig.tight_layout();fig.savefig(O/'comparison.png',dpi=170);plt.close(fig)
except ImportError:pass
print('\n'.join(lines))
