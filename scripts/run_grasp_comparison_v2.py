"""Resumable grasp-only work across all five adaptations; no pickup evaluations."""
import argparse,fcntl,hashlib,json,os,signal,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=R/'artifacts/grasp-comparison-v2');a=p.parse_args();O=a.output.resolve();O.mkdir(parents=True,exist_ok=True);(O/'logs').mkdir(exist_ok=True)
lock=(O/'.supervisor.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assets=json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text());general=json.loads((R/'artifacts/dro-grasp/general-assets/manifest.json').read_text());child=None;errors=[];events=json.loads((O/'events.json').read_text()) if (O/'events.json').exists() else []
env=os.environ.copy();env.update(OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',GRASP_CONTROL_PROFILE='firm',GRASP_HAND_RANGE='legacy',CUBLAS_WORKSPACE_CONFIG=':4096:8')
PYTHON=R/'.venv-dexgraspnet/bin/python';KIT=[R/'python.sh'];NATIVE_KIT=[R/'python-dexzero.sh'];KIT_ARGS=['--kit_args=--disable omni.kit.telemetry'];TOOL_MANIFEST=R/'artifacts/dexgraspnet/assets/manifest.json';GENERAL_MANIFEST=R/'artifacts/dro-grasp/general-assets/manifest.json'
def status(**v):
 v.update(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),errors=errors);tmp=O/'status.pending.json';tmp.write_text(json.dumps(v,indent=2));tmp.replace(O/'status.json')
def stop_child():
 if child is not None and child.poll() is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
def interrupt(sig,frame):stop_child();status(state='stopped',signal=sig);raise SystemExit(128+sig)
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
def summarize():
 rows=[]
 for variant in ('dgn-table-control','gendex-stock','graspit-auto','dro-root-corrected','dgn-free','gendex-identity300','dexzero-active','dro-new-data'):
  for seed in (81,82,83):
   for tool in assets:
    name=tool['name'];path=O/'physics'/variant/str(seed)/name/'static/evaluation.json'
    if not path.exists():continue
    d=json.loads(path.read_text());load=O/'loads'/variant/str(seed)/name/'evaluation.json';lr=json.loads(load.read_text()) if load.exists() else None;by={}
    if lr:
     for row in lr['records']:by.setdefault(row['source_trial'],[]).append(row)
    rows.append(dict(variant=variant,seed=seed,object=name,selected=d['selected_grasps'],planned=d['planned_trials'],retained=d['successes'],load_evaluation_complete=d['successes']==0 or lr is not None,loaded=len(by),all6=sum(len([x for x in xs if x['group']=='gravity'])==6 and all(x['success'] for x in xs if x['group']=='gravity') for xs in by.values()),all18=sum(len(xs)==18 and all(x['success'] for x in xs) for xs in by.values()),group='active_policy_transfer' if variant=='dexzero-active' else 'fixed_PD_grasp_generator',requested_map_matches=d.get('selected_feasible_contact_matches'),matched_retained=d.get('feasible_matched_physical_successes')))
 (O/'comparison.json').write_text(json.dumps(dict(partial=True,rows=rows,errors=errors,scope='Initialized grasp stability; fixed-PD generators and active native-policy transfer are separate groups'),indent=2))
 text=['Grasp-only comparison v2: live, incomplete until completion.json','All tests use firm PD; native actor/wrist remain active in a separate group: Kp20,Kd0.2,1Nm per simulated joint, legacy motor range; generators use .12rad preload, native actor supplies its own targets.','Methods/variants have different synthesis budgets, explicitly recorded in generation.json; do not call this equal-compute or exact native reproduction.','Variant | physics seed | completed tools | retained / attempted | all18 (pending load cases excluded)']
 for variant in sorted({x['variant'] for x in rows}):
  for seed in sorted({x['seed'] for x in rows if x['variant']==variant}):
   xs=[x for x in rows if x['variant']==variant and x['seed']==seed];text.append(f"{variant} | {seed} | {len(xs)}/5 | {sum(x['retained'] for x in xs)}/{sum(x['selected'] for x in xs)} | {sum(x['all18'] for x in xs)}; {sum(not x['load_evaluation_complete'] for x in xs)} pending load cases")
 text+=['','DRO new-data status: '+str(json.loads((O/'dro-training-decision.json').read_text()) if (O/'dro-training-decision.json').exists() else 'pending teacher data and measured-pose audit'),'Native policy: no licensed RaiSim runtime/build found; Active PhysX policy transfer reported separately from fixed-target generators.','GenDex requested-map fit is an operational diagnostic, not an official success threshold.','Positive hammerhead control validates simulated retention/load path, not usable handle grip or hardware calibration.']
 (O/'RESULTS.txt').write_text('\n'.join(text)+'\n')
def ready(expected):
 if not expected.exists():return False
 if expected.name=='status.json':
  return json.loads(expected.read_text()).get('state')=='complete'
 if expected.name=='best.pt':
  statusfile=expected.parent/'status.json'
  return statusfile.exists() and json.loads(statusfile.read_text()).get('state')=='complete'
 return True
def run(label,cmd,expected,timeout=14400):
 global child
 if ready(expected):return True
 log=O/'logs'/(label+'.log');started=time.monotonic()
 for attempt in range(1,4):
  status(state='running',stage=label,attempt=attempt,log=str(log));print('START',label,flush=True)
  with log.open('a') as f:
   f.write('\nCOMMAND '+json.dumps(list(map(str,cmd)))+'\n');f.flush();child=subprocess.Popen(list(map(str,cmd)),cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   last=time.monotonic();size=0
   while child.poll() is None:
    time.sleep(5);new=log.stat().st_size
    if new!=size:size=new;last=time.monotonic()
    with log.open('rb') as reader:reader.seek(max(0,new-6000));tail=reader.read().decode(errors='replace')
    if '[crash] A crash has occurred' in tail or time.monotonic()-started>timeout or time.monotonic()-last>1200:stop_child();break
    status(state='running',stage=label,child_pid=child.pid,log=str(log),elapsed_seconds=round(time.monotonic()-started))
  if child.returncode==0 and ready(expected):events.append(dict(stage=label,seconds=time.monotonic()-started));(O/'events.json').write_text(json.dumps(events,indent=2));return True
 errors.append(dict(stage=label,log=str(log)));summarize();return False
def evaluate(variant,method,generation,seeds=(81,)):
 for seed in seeds:
  for asset in assets:
   name=asset['name'];source=generation/name/'grasps.npz'
   if not source.exists():continue
   base=O/'physics'/variant/str(seed)/name/'static';cmd=KIT+['scripts/evaluate_dexgraspnet_isaac.py']+KIT_ARGS+['--method',method,'--object',name,'--grasps',source,'--protocol','static','--trials','32','--seed',str(seed),'--output',base]
   if not run(f'hold-{variant}-{seed}-{name}',cmd,base/'evaluation.json'):continue
   d=json.loads((base/'evaluation.json').read_text());dest=O/'loads'/variant/str(seed)/name
   if d['successes']:
    run(f'load-{variant}-{seed}-{name}',KIT+['scripts/evaluate_grasp_control_ablation.py']+KIT_ARGS+['--method',method,'--object',name,'--baseline',base,'--output',dest,'--profile','firm'],dest/'evaluation.json')
   summarize()
def evaluate_native(seeds=(81,)):
 for seed in seeds:
  for asset in assets:
   name=asset['name'];base=O/'physics/dexzero-active'/str(seed)/name/'static'
   if not run(f'native-active-{seed}-{name}',NATIVE_KIT+['scripts/evaluate_dexzero_isaac.py']+KIT_ARGS+['--object',name,'--trials','32','--seed',str(seed),'--steps','1320','--airborne-grasp-test','--output',base],base/'evaluation.json',timeout=3600):continue
   d=json.loads((base/'evaluation.json').read_text());dest=O/'loads/dexzero-active'/str(seed)/name
   if d['successes']:run(f'native-active-load-{seed}-{name}',NATIVE_KIT+['scripts/evaluate_grasp_control_ablation.py']+KIT_ARGS+['--method','DexGrasp-Zero','--object',name,'--baseline',base,'--output',dest,'--profile','firm','--active-policy'],dest/'evaluation.json',timeout=3600)
   summarize()
def main():
 protocol=dict(version=2,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),scope='Grasp synthesis, initialized10s retention and18 independent loads; no acquisition',controller=dict(profile='firm',kp=20.,kd=.2,effort_per_simulated_joint_nm=1.,preload_rad=.12,motor_range='legacy'),attempts_per_tool=32,tools=[x['name'] for x in assets],physics_reset_seeds=[81,82,83],synthesis_repeat_caveat='Reset repeats reuse candidates; not independent optimization seeds',synthesis_budgets='Method-specific, recorded, including GraspIt CONTACT warm starts. No equal-compute claim.',functional_use='Generic stability and grasp location are distinct; hammerhead success is not functional handle use.',dro_new_dataset=dict(teacher='Native CONTACT_ENERGY,128starts x6000steps,12non-tools,mu0.8',label_gate='10s current-physics retention plus measured-posture projection; NOT previous all6gravity gate',train_minimum=64,validation_minimum=16,train_objects_minimum=4,validation_objects_minimum=2,qualification='Small adaptation study, not published-scale reproduction'),dexzero='Frozen actor stays active through airborne release, retention and loads, including UR5e wrist motion.10s fixed-object closure,2s release settling,10s scored retention; no pickup or lift guidance. Separate group; no native RaiSim reproduction.')
 if not (O/'protocol.json').exists():(O/'protocol.json').write_text(json.dumps(protocol,indent=2))
 # The known positive is preselected from historical results and never scored as a new method output.
 control=O/'controls/hammerhead';run('positive-control',KIT+['scripts/evaluate_grasp_control_ablation.py']+KIT_ARGS+['--method','GraspIt','--object','hammer','--baseline',R/'artifacts/experiment-audit-v1/limitedrange-firm-physics/hammer/static','--output',control,'--profile','firm','--smoke'],control/'evaluation.json')
 if (control/'evaluation.json').exists():
  d=json.loads((control/'evaluation.json').read_text());assert len(d['records'])==18 and all(x['success'] for x in d['records']),'Known positive no longer passes; fix physics before interpreting comparisons'
 run('gendex-reachable-map',[PYTHON,'scripts/check_gendexgrasp_reachable_map.py','--output',O/'controls/gendex-reachable-map'],O/'controls/gendex-reachable-map/report.json')
 run('dro-root',[PYTHON,'scripts/generate_dro_psyonic.py','--output',O/'dro-root-corrected','--root-initialization','predicted-palm'],O/'dro-root-corrected/scissors/generation.json')
 variants=[('dgn-table-control','DexGraspNet',R/'artifacts/experiment-audit-v1/dexgraspnet-matched32'),('gendex-stock','GenDexGrasp',R/'artifacts/gendexgrasp/generation-v2'),('graspit-auto','GraspIt',R/'artifacts/experiment-audit-v1/graspit-auto32-mu08-60cpu'),('dro-root-corrected','DRO-Grasp',O/'dro-root-corrected')]
 for variant,method,generation in variants:evaluate(variant,method,generation)
 # Released alternative preprocessing, separately named; do not silently replace stock maps.
 maps=O/'gendex-identity-maps';run('gendex-identity-inference',[PYTHON,'scripts/infer_gendexgrasp_maps.py','--preprocessing','identity','--output',maps],maps/'inference.json')
 generation=O/'gendex-identity300'
 if (maps/'inference.json').exists():run('gendex-identity-fit',[PYTHON,'scripts/generate_gendexgrasp_psyonic.py','--maps',maps,'--output',generation,'--iterations','300','--fused-nearest'],generation/'scissors/generation.json')
 evaluate('gendex-identity300','GenDexGrasp',generation)
 # Native actor remains active after release and during loads; separate policy group.
 evaluate_native()
 # Current-physics training labels: general objects only; preserve old stricter dataset/results.
 data=O/'dro-data';teachers=data/'teacher-generation-contact128'
 if not (teachers/'status.json').exists():run('contact-teachers',[PYTHON,'scripts/run_grasp_v2_teachers.py','--output',teachers],teachers/'status.json')
 for asset in general:
  name=asset['name'];base=data/'teacher-physics-contact128'/name;g=teachers/name/'grasps.npz'
  if g.exists():run('teacher-hold-'+name,KIT+['scripts/evaluate_dexgraspnet_isaac.py']+KIT_ARGS+['--method','GraspIt','--object',name,'--asset-manifest',GENERAL_MANIFEST,'--grasps',g,'--protocol','static','--trials','128','--seed','191','--output',base],base/'evaluation.json')
 fit=data/'measured-label-audit';run('new-label-fit',[PYTHON,'scripts/train_dro_ability.py','--dataset-only','--label-root',data,'--label-versions','contact128','--output',fit],fit/'dataset.json')
 if (fit/'dataset.json').exists():
  f=json.loads((fit/'dataset.json').read_text());split=f['split'];counts=f['retained_by_object'];nt=sum(counts[x]>0 for x in split['train']);nv=sum(counts[x]>0 for x in split['validation']);ok=f['train_grasps']>=64 and f['validation_grasps']>=16 and nt>=4 and nv>=2
  decision=dict(trained=False,gate_passed=ok,train=f['train_grasps'],validation=f['validation_grasps'],train_objects=nt,validation_objects=nv,qualification='Bounded Ability adaptation; not published-scale data',label_admission=protocol['dro_new_dataset']['label_gate']);(O/'dro-training-decision.json').write_text(json.dumps(decision,indent=2))
  if ok:
   training=O/'dro-training';success=run('dro-train',[PYTHON,'scripts/train_dro_ability.py','--label-root',data,'--label-versions','contact128','--output',training],training/'best.pt')
   if success and json.loads((training/'status.json').read_text()).get('state')=='complete':
    decision.update(trained=True,checkpoint=str(training/'best.pt'));(O/'dro-training-decision.json').write_text(json.dumps(decision,indent=2));generation=O/'dro-new-data';run('dro-new-inference',[PYTHON,'scripts/generate_dro_psyonic.py','--checkpoint',training/'best.pt','--output',generation],generation/'scissors/generation.json');evaluate('dro-new-data','DRO-Grasp',generation);variants.append(('dro-new-data','DRO-Grasp',generation))
 # Remove table-related synthesis bias. One independent process/tool, resume-safe.
 generation=O/'dgn-free'
 for asset in assets:
  name=asset['name'];run('dgn-free-'+name,[PYTHON,'scripts/generate_dexgraspnet_psyonic.py','--object',name,'--batch-size','32','--iterations','6000','--free-space','--output',generation/name],generation/name/'generation.json')
 evaluate('dgn-free','DexGraspNet',generation);variants.extend([('dgn-free','DexGraspNet',generation),('gendex-identity300','GenDexGrasp',O/'gendex-identity300')])
 # Reset variation is reported separately for each unchanged generated candidate set.
 for variant,method,generation in variants:evaluate(variant,method,generation,seeds=(82,83))
 evaluate_native(seeds=(82,83))
 summarize()
 verification=O/'verification.json'
 if not run('verify-and-archive',[PYTHON,'scripts/finalize_grasp_comparison_v2.py','--output',O],verification):errors.append(dict(stage='final-verification-failed'))
 state='complete_with_errors' if errors else 'complete';status(state=state)
 (O/'completion.json').write_text(json.dumps(dict(state=state,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),errors=errors),indent=2));print('SUITE FINISHED',state,flush=True)
try:main()
except Exception as exc:status(state='failed',error=str(exc));summarize();raise
