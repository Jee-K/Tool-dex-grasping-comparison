"""Physical filtering and conditional DRO training after the validated native objective change."""
import json,subprocess,os,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1';env=os.environ.copy();env.update(OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
def status(**fields):
 fields.update(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid());p=O/'direct-adaptation-status.pending.json';p.write_text(json.dumps(fields,indent=2));p.replace(O/'direct-adaptation-status.json');print(fields,flush=True)
def ready(path):
 if not path.exists():return False
 if path.name in ('summary.json','best.pt'):
  st=path.parent/'status.json';return st.exists() and json.loads(st.read_text()).get('state')=='complete'
 return True
def run(label,cmd,expected,profile='legacy'):
 if ready(expected):return
 for attempt in range(1,4):
  status(state='running',stage=label,attempt=attempt);e=env.copy();e['GRASP_CONTROL_PROFILE']=profile
  with (O/(label+f'-attempt-{attempt}.log')).open('a') as f:p=subprocess.run(list(map(str,cmd)),cwd=R,env=e,stdout=f,stderr=subprocess.STDOUT)
  if p.returncode==0 and ready(expected):return
 raise RuntimeError(label)
def robust(name,method,base,dest,manifest,profile,groups):
 report=json.loads((base/'evaluation.json').read_text())
 if not report['successes']:return
 run('direct-load-'+dest.parent.name+'-'+name,[R/'python.sh','scripts/evaluate_grasp_control_ablation.py','--kit_args=--disable omni.kit.telemetry','--method',method,'--object',name,'--baseline',base,'--asset-manifest',manifest,'--output',dest,'--profile',profile,'--groups',groups],dest/'evaluation.json',profile)
def main():
 manifest=R/'artifacts/dro-grasp/general-assets/manifest.json';assets=json.loads(manifest.read_text());counts={}
 link=R/'artifacts/dro-grasp/teacher-generation-v7'
 if not link.exists():link.symlink_to(O/'direct-general8',target_is_directory=True)
 for asset in assets:
  name=asset['name'];base=O/'direct-general8-physics'/name;base.mkdir(parents=True,exist_ok=True)
  run('direct-teacher-physics-'+name,[R/'python.sh','scripts/evaluate_dexgraspnet_isaac.py','--kit_args=--disable omni.kit.telemetry','--method','GraspIt','--object',name,'--asset-manifest',manifest,'--grasps',O/'direct-general8'/name/'grasps.npz','--protocol','static','--trials','8','--seed','191','--output',base],base/'evaluation.json','firm')
  loaded=O/'direct-general8-gravity'/name;robust(name,'GraspIt',base,loaded,manifest,'firm','gravity');admitted=set()
  if (loaded/'evaluation.json').exists():
   load=json.loads((loaded/'evaluation.json').read_text());by={}
   for row in load['records']:by.setdefault(row['source_trial'],[]).append(row)
   admitted={i for i,rows in by.items() if len(rows)==6 and all(x['success'] for x in rows)}
  report=json.loads((base/'evaluation.json').read_text())
  for row in report['records']:row.update(single_orientation_retained=row['success'],success=row['trial'] in admitted)
  report.update(successes=len(admitted),label_admission='Retention AND six independent gravity directions; measured-posture fit additionally checked before training',unfiltered_report=str(base/'evaluation.json'),gravity_report=str(loaded/'evaluation.json'),teacher='Native AUTO_GRASP_QUALITY_ENERGY; eight evenly spaced non-tool starts;60CPU-s cap')
  target=R/'artifacts/dro-grasp/teacher-physics-v7'/name;target.mkdir(parents=True,exist_ok=True);(target/'evaluation.json').write_text(json.dumps(report,indent=2))
  for filename in ('evaluation-replay.npz','plans.json'):
   dst=target/filename
   if not dst.exists():dst.symlink_to(base/filename)
  counts[name]=len(admitted)
 fitted=O/'direct-label-fit-audit';run('direct-label-fit-audit',['.venv-dexgraspnet/bin/python','scripts/train_dro_ability.py','--dataset-only','--label-versions','v6,v7','--output',fitted],fitted/'dataset.json')
 fit=json.loads((fitted/'dataset.json').read_text());n=fit['train_grasps'];v=fit['validation_grasps'];decision=dict(trained=False,new_direct_counts=counts,counts=fit['retained_by_object'],label_versions=['v6','v7'],earlier_guided_proposals=1536,train=n,validation=v,minimum_train=8,minimum_validation=2,posture_fit_rejected=len(fit['rejected_posture_fits']),tools_excluded=True,proposal_count=96,proposal_energy='Native AUTO_GRASP_QUALITY_ENERGY',physical_admission='Retention AND six independent gravity directions AND measured-posture fit; thresholds unchanged')
 (O/'teacher-admission-direct.json').write_text(json.dumps(decision,indent=2))
 if n>=8 and v>=2:
  training=O/'dro-training-v2';run('direct-dro-train',['.venv-dexgraspnet/bin/python','scripts/train_dro_ability.py','--label-versions','v6,v7','--output',training],training/'best.pt')
  generation=O/'dro-generation-v2';run('direct-dro-generate',['.venv-dexgraspnet/bin/python','scripts/generate_dro_psyonic.py','--checkpoint',training/'best.pt','--output',generation],generation/'scissors/generation.json')
  tools=json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text());toolmanifest=R/'artifacts/dexgraspnet/assets/manifest.json'
  for profile,label in [('legacy','dro-v2-physics'),('firm','dro-v2-firm-physics')]:
   physics=O/label;run('direct-'+label,['python3','scripts/run_dexgraspnet_benchmark.py','--method','DRO-Grasp','--generation',generation,'--output',physics,'--trials','32'],physics/'summary.json',profile)
   for tool in tools:
    name=tool['name'];robust(name,'DRO-Grasp',physics/name/'static',O/'corrected-robustness'/label/name,toolmanifest,profile,'all')
  decision.update(trained=True,checkpoint=str(training/'best.pt'),evaluation='Both shared legacy controller and teacher-matched firm controller; separate variants')
 else:decision.update(reason='Insufficient robust non-tool train/held-out labels; no threshold relaxation and no substitute weights')
 (O/'teacher-admission-direct.json').write_text(json.dumps(decision,indent=2));
 (O/'dro-training-decision-direct.json').write_text(json.dumps(decision,indent=2));status(state='complete',**decision)
try:main()
except Exception as exc:status(state='failed',error=str(exc));raise
