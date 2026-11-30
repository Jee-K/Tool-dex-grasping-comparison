"""Serialized GPU stages for the authorized five-method research comparison."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/experiment-audit-v1';OUT.mkdir(parents=True,exist_ok=True)
lock=(OUT/'.suite.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy();env.update(OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
child=None
def status(**fields):
    fields.update(pid=os.getpid(),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    temp=OUT/'status.pending.json';temp.write_text(json.dumps(fields,indent=2)+'\n');temp.replace(OUT/'status.json')
def stop(sig,frame):
    if child is not None and child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
    status(state='stopped',signal=sig);raise SystemExit(128+sig)
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
def ready(condition):
    path=ROOT/condition['path']
    if not path.exists():return False
    if 'field' in condition:
        try:return json.loads(path.read_text()).get(condition['field'])==condition['value']
        except json.JSONDecodeError:return False
    return True
index=0
try:
    while True:
        # Read between stages so independent remaining work can be expanded
        # safely without interrupting a running experiment.
        stages=json.loads((ROOT/'configs/experiment-audit-v1/stages.json').read_text())
        if index>=len(stages):break
        stage=stages[index];name=stage['name'];conditions=stage.get('wait',[])
        while not all(ready(c) for c in conditions):status(state='waiting',stage=name,index=index,conditions=conditions);time.sleep(5)
        if all(ready(c) for c in stage.get('complete',[])) and stage.get('complete'):
            print('Already complete',name,flush=True);index+=1;continue
        log=OUT/(name+'.log');command=stage['command'];print('STAGE',name,command,flush=True)
        with log.open('a',buffering=1) as stream:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:status(state='running',stage=name,index=index,child_pid=child.pid,log=str(log));time.sleep(5)
        if child.returncode:raise RuntimeError(f'{name} failed: exit {child.returncode}, see {log}')
        if stage.get('complete') and not all(ready(c) for c in stage['complete']):raise RuntimeError(f'{name} exited without expected completed artifacts')
        index+=1
    status(state='complete',stages=index);print('ALL COMPARISON STAGES COMPLETE',flush=True)
except Exception as error:status(state='failed',stage=name,index=index,error=str(error));raise
