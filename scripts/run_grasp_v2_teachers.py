"""Generate independent non-tool CONTACT teachers with native GraspIt; no tool data."""
import concurrent.futures,json,os,subprocess,time,argparse,fcntl
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
lock=(a.output/'.generation.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
owner=a.output/'generation-owner.json'
if owner.exists():
 old=json.loads(owner.read_text()).get('pid')
 while old and old!=os.getpid() and Path(f'/proc/{old}/cmdline').exists() and b'run_grasp_v2_teachers.py' in Path(f'/proc/{old}/cmdline').read_bytes():
  print('Waiting for existing teacher generator',old,flush=True);time.sleep(30)
owner.write_text(json.dumps(dict(pid=os.getpid())))
assets=json.loads((R/'artifacts/dro-grasp/general-assets/manifest.json').read_text());assert not {'hammer','drill','clamp','scissors','screwdriver'}&{x['name'] for x in assets}
errors=[]
def run(asset):
 name=asset['name'];expected=a.output/name/'generation.json'
 if expected.exists():return name
 cmd=['.venv-dexgraspnet/bin/python','scripts/generate_graspit_psyonic.py','--object',name,'--manifest','artifacts/dro-grasp/general-assets/manifest.json','--starts','128','--steps','6000','--energy-type','CONTACT_ENERGY','--friction','0.8','--binary','artifacts/experiment-audit-v1/graspit-budget-build/ability_graspit_batch','--model','artifacts/experiment-audit-v1/graspit-model-auto/Ability.xml','--output',a.output]
 env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 with (a.output/(name+'.log')).open('a') as f:subprocess.run(list(map(str,cmd)),cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 return name
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 futures={pool.submit(run,x):x['name'] for x in assets}
 for f in concurrent.futures.as_completed(futures):
  try:print('TEACHER COMPLETE',f.result(),flush=True)
  except Exception as e:errors.append(dict(object=futures[f],error=str(e)));print('TEACHER ERROR',errors[-1],flush=True)
(a.output/'status.json').write_text(json.dumps(dict(state='failed' if errors else 'complete',errors=errors,objects=12,starts=128,energy='CONTACT_ENERGY',tools_excluded=True,training_label_admission='Independent current-physics ten-second retention; measured coupled-pose fit. Load robustness remains an evaluation, not a prerequisite for this separately declared dataset.'),indent=2))
if errors:raise SystemExit(1)
