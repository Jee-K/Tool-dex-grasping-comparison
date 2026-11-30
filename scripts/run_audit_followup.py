"""Resume the audited comparison, robust teacher filtering, and conditional adaptation."""
import json, os, subprocess, time, signal, fcntl
from pathlib import Path
R=Path(__file__).resolve().parents[1]; O=R/'artifacts/experiment-audit-v1'; os.chdir(R)
lock=(O/'.followup.lock').open('a+'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy(); env.update(OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
child=None

def status(**kw):
 kw.update(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())); p=O/'followup-status.pending.json';p.write_text(json.dumps(kw,indent=2));p.replace(O/'followup-status.json');print(kw,flush=True)
def stop(sig,frame):
 if child is not None and child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
 status(state='stopped');raise SystemExit(128+sig)
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
def complete(expected):
 if not expected.exists():return False
 if expected.name in ('summary.json','best.pt'):
  st=expected.parent/'status.json'
  return st.exists() and json.loads(st.read_text()).get('state')=='complete'
 return True

def run(name,cmd,expected,profile='legacy',timeout=3600):
 global child
 if complete(expected):return
 for attempt in range(1,4):
  status(state='running',stage=name,attempt=attempt); e=env.copy();e['GRASP_CONTROL_PROFILE']=profile
  with (O/(name+f'-attempt-{attempt}.log')).open('a') as log:
   child=subprocess.Popen(list(map(str,cmd)),cwd=R,env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:code=child.wait(timeout=timeout)
   except subprocess.TimeoutExpired:
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=15)
    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
    code=-1
  if code==0 and complete(expected):return
 raise RuntimeError(f'{name} failed; inspect stage logs')

def robust(name,method,base,out,manifest,profile='legacy',groups='all'):
 report=json.loads((base/'evaluation.json').read_text())
 if not report['successes']:return
 cmd=[R/'python.sh','scripts/evaluate_grasp_control_ablation.py','--kit_args=--disable omni.kit.telemetry','--method',method,'--object',name,'--baseline',base,'--asset-manifest',manifest,'--output',out,'--profile',profile,'--groups',groups]
 run('robust-'+out.parent.name+'-'+name,cmd,out/'evaluation.json',profile,timeout=900)

def main():
 tools=json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text());manifest=R/'artifacts/dexgraspnet/assets/manifest.json'
 # Same legacy gains and ranges for the primary repaired-search comparison.
 physics=O/'graspit-quality64-physics'
 run('graspit-quality64-physics',['python3','scripts/run_dexgraspnet_benchmark.py','--method','GraspIt','--generation',O/'graspit-quality64','--output',physics,'--trials','64'],physics/'summary.json',timeout=3600)
 variants=[('DexGraspNet',O/'material-corrected/dexgraspnet','material-dexgraspnet'),('GenDexGrasp',O/'material-corrected/gendexgrasp','material-gendexgrasp'),('GraspIt',O/'material-corrected/graspit','material-graspit'),('DexGraspNet',O/'dexgraspnet-pad64-physics','pad64'),('GraspIt',physics,'quality64')]
 for method,base,label in variants:
  for asset in tools:
   name=asset['name'];robust(name,method,base/name/'static',O/'corrected-robustness'/label/name,manifest)
 # Matched-friction search is separate from upstream-default quality search.
 while not all((O/'graspit-quality64-mu08'/x['name']/'generation.json').exists() for x in tools):
  status(state='waiting',stage='matched-friction-tool-generation');time.sleep(5)
 mu_physics=O/'graspit-quality64-mu08-physics'
 run('graspit-quality64-mu08-physics',['python3','scripts/run_dexgraspnet_benchmark.py','--method','GraspIt','--generation',O/'graspit-quality64-mu08','--output',mu_physics,'--trials','64'],mu_physics/'summary.json',timeout=3600)
 for asset in tools:
  name=asset['name'];robust(name,'GraspIt',mu_physics/name/'static',O/'corrected-robustness/quality64-mu08'/name,manifest)
 while not (O/'general-legal128-mu08/status.json').exists():
  status(state='waiting',stage='matched-friction-general-generation');time.sleep(5)
 # Source-quality non-tool teacher: all 128 starts stay in the denominator.
 generalmanifest=R/'artifacts/dro-grasp/general-assets/manifest.json';assets=json.loads(generalmanifest.read_text());counts={}
 for asset in assets:
  name=asset['name'];base=O/'general-quality128-mu08-physics'/name;base.mkdir(parents=True,exist_ok=True)
  run('teacher-physics-'+name,[R/'python.sh','scripts/evaluate_dexgraspnet_isaac.py','--kit_args=--disable omni.kit.telemetry','--method','GraspIt','--object',name,'--asset-manifest',generalmanifest,'--grasps',O/'general-legal128-mu08'/name/'grasps.npz','--protocol','static','--trials','128','--seed','191','--output',base],base/'evaluation.json','firm',900)
  loaded=O/'general-quality128-mu08-gravity'/name;robust(name,'GraspIt',base,loaded,generalmanifest,'firm','gravity')
  report=json.loads((base/'evaluation.json').read_text());admitted=set()
  if loaded.joinpath('evaluation.json').exists():
   load=json.loads((loaded/'evaluation.json').read_text());bytrial={}
   for row in load['records']:bytrial.setdefault(row['source_trial'],[]).append(row)
   admitted={i for i,rows in bytrial.items() if len(rows)==6 and all(x['success'] for x in rows)}
  target=R/'artifacts/dro-grasp/teacher-physics-v6'/name;target.mkdir(parents=True,exist_ok=True)
  for row in report['records']:
   row['single_orientation_retained']=row['success'];row['success']=row['trial'] in admitted
  report.update(successes=len(admitted),label_admission='Single-orientation retention AND all six independent gravity directions; firm gains, same 1Nm effort cap; measured posture projection additionally filtered at training',unfiltered_report=str(base/'evaluation.json'),gravity_report=str(loaded/'evaluation.json'))
  (target/'evaluation.json').write_text(json.dumps(report,indent=2))
  for filename in ('evaluation-replay.npz','plans.json'):
   dst=target/filename
   if not dst.exists():dst.symlink_to(base/filename)
  counts[name]=len(admitted)
 split=json.loads((R/'artifacts/dro-grasp/general-assets/split.json').read_text());train=sum(counts[n] for n in split['train']);val=sum(counts[n] for n in split['validation'])
 admission=dict(counts=counts,train=train,validation=val,minimum_train=8,minimum_validation=2,tools_excluded=True)
 (O/'teacher-admission.json').write_text(json.dumps(admission,indent=2));status(state='teacher_filter_complete',**admission)
 dataset=O/'robust-label-fit-audit'
 run('robust-label-fit-audit',['.venv-dexgraspnet/bin/python','scripts/train_dro_ability.py','--dataset-only','--label-versions','v6','--output',dataset],dataset/'dataset.json',timeout=900)
 fitted=json.loads((dataset/'dataset.json').read_text());train=fitted['train_grasps'];val=fitted['validation_grasps']
 admission.update(posture_fit_train=train,posture_fit_validation=val,posture_fit_rejected=len(fitted['rejected_posture_fits']))
 (O/'teacher-admission.json').write_text(json.dumps(admission,indent=2))
 if train>=8 and val>=2:
  training=O/'dro-training-v2'
  run('dro-train',['.venv-dexgraspnet/bin/python','scripts/train_dro_ability.py','--label-versions','v6','--output',training],training/'best.pt',timeout=14400)
  generation=O/'dro-generation-v2'
  run('dro-generate',['.venv-dexgraspnet/bin/python','scripts/generate_dro_psyonic.py','--checkpoint',training/'best.pt','--output',generation],generation/'scissors/generation.json',timeout=1800)
  physics=O/'dro-v2-physics'
  run('dro-v2-physics',['python3','scripts/run_dexgraspnet_benchmark.py','--method','DRO-Grasp','--generation',generation,'--output',physics,'--trials','32'],physics/'summary.json',timeout=3600)
  for asset in tools:
   name=asset['name'];robust(name,'DRO-Grasp',physics/name/'static',O/'corrected-robustness/dro-v2'/name,manifest)
 else:
  (O/'dro-training-decision.json').write_text(json.dumps(dict(trained=False,reason='Insufficient non-tool labels passing predeclared physical robustness gate; no synthetic/smoke replacement and no threshold relaxation',**admission),indent=2))
 status(state='complete')
try:main()
except Exception as exc:status(state='failed',error=str(exc));raise
