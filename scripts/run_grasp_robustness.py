"""Serialized immutable-baseline robustness reevaluation; resumable, no training."""
import fcntl,hashlib,json,os,signal,subprocess,time
from pathlib import Path
from grasp_robustness_protocol import METHODS,PROTOCOL
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/robustness-v1';OUT.mkdir(parents=True,exist_ok=True)
lock=(OUT/'.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assets=json.loads((ROOT/'artifacts/dexgraspnet/assets/manifest.json').read_text());env=os.environ.copy()
env.update(OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1')
child=None
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def status(**d):
    d.update(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    temp=OUT/'status.pending.json';temp.write_text(json.dumps(d,indent=2)+'\n');temp.replace(OUT/'status.json')
def stop(sig,frame):
    if child is not None and child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
    status(state='stopped',signal=sig);raise SystemExit(128+sig)
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
gate=OUT/'smoke-calibrated/evaluation.json'
assert gate.exists(),'Run the calibrated18-condition smoke test first'
smoke=json.loads(gate.read_text());assert smoke['wrench_calibration']['passed']
assert len(smoke['records'])==18 and any(x['success'] and x['condition']=='gravity_nz' for x in smoke['records'])
snapshot=OUT/'preserved-baselines-sha256.json'
if not snapshot.exists():
    checks={}
    for family,run in list(METHODS.values())+[('dexgrasp-zero','benchmark-v1')]:
        for p in (ROOT/'artifacts'/family/run).glob('*/*/*'):
            if p.is_file() and p.suffix in ('.json','.npz','.xml'):checks[str(p.relative_to(ROOT))]=sha(p)
    snapshot.write_text(json.dumps(checks,indent=2)+'\n')
(OUT/'protocol.json').write_text(json.dumps(PROTOCOL,indent=2)+'\n')
try:
    for method in ('GraspIt','DexGraspNet','GenDexGrasp','DRO-Grasp'):
        family,run=METHODS[method]
        for asset in assets:
            name=asset['name'];directory=OUT/family/name;directory.mkdir(parents=True,exist_ok=True)
            if (directory/'evaluation.json').exists():continue
            source=ROOT/'artifacts'/family/run/name/'static/evaluation.json';baseline=json.loads(source.read_text())
            if not baseline['successes']:
                (directory/'evaluation.json').write_text(json.dumps(dict(method=method,object=name,smoke=False,
                    baseline_selected=32,baseline_retained=0,tested_grasps=0,conditions=18,records=[],asset=asset,seed=81,protocol=PROTOCOL,
                    baseline_report=str(source),baseline_report_sha256=sha(source),status='no_prior_retained_grasps_eligible'),indent=2)+'\n');continue
            for attempt in range(1,5):
                log=directory/f'attempt-{attempt}-{int(time.time())}.log'
                cmd=[ROOT/'python.sh',ROOT/'scripts/evaluate_grasp_robustness.py','--kit_args=--disable omni.kit.telemetry',
                    '--method',method,'--object',name,'--output',directory]
                with log.open('w') as stream:
                    child=subprocess.Popen(list(map(str,cmd)),cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    started=time.monotonic();size=0;last_output=started
                    while child.poll() is None:
                        time.sleep(5);current=log.stat().st_size
                        if current!=size:size=current;last_output=time.monotonic()
                        tail=log.read_text(errors='replace')[-20000:]
                        if '[crash] A crash has occurred' in tail or time.monotonic()-last_output>600:
                            os.killpg(child.pid,signal.SIGTERM)
                            try:child.wait(timeout=15)
                            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
                            break
                        status(state='running',method=method,object=name,attempt=attempt,child_pid=child.pid,log=str(log))
                if child.returncode==0 and (directory/'evaluation.json').exists():break
            else:raise RuntimeError(f'{method} {name} failed all attempts')
    subprocess.run(['python3',ROOT/'scripts/summarize_grasp_robustness.py'],cwd=ROOT,check=True)
    for p,h in json.loads(snapshot.read_text()).items():assert sha(ROOT/p)==h,p
    status(state='complete');print('ROBUSTNESS SUITE COMPLETE',flush=True)
except Exception as error:status(state='failed',error=str(error));raise
