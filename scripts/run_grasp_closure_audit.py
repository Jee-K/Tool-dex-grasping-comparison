"""Paired old-state tests separating material, gain and range changes."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/experiment-audit-v1/closure-ablation';OUT.mkdir(parents=True,exist_ok=True)
lock=(OUT/'.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy();env.update(OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1')
profiles=[('old','legacy',True),('fixed-material','legacy',False),('firm','firm',False),('firm-full','firm-full',False)]
cases=[('pudding_box','DexGraspNet',['--baseline','artifacts/dro-grasp/teacher-physics-v3/pudding_box','--asset-manifest','artifacts/dro-grasp/general-assets/manifest.json']),
       ('clamp','DexGraspNet',[]),('hammer','GraspIt',[])]
child=None
def status(**v):
    v.update(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));(OUT/'status.json').write_text(json.dumps(v,indent=2)+'\n')
def stop(sig,frame):
    if child and child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
    status(state='stopped');raise SystemExit(128+sig)
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
try:
    for name,method,extra in cases:
        for label,profile,legacy in profiles:
            directory=OUT/label/name;directory.mkdir(parents=True,exist_ok=True)
            if (directory/'evaluation.json').exists():continue
            cmd=[str(ROOT/'python.sh'),str(ROOT/'scripts/evaluate_grasp_control_ablation.py'),'--kit_args=--disable omni.kit.telemetry',
                 '--method',method,'--object',name,'--profile',profile,'--output',str(directory),*extra]
            if legacy:cmd+=['--legacy-materials']
            for attempt in range(1,5):
                log=directory/f'attempt-{attempt}-{int(time.time())}.log'
                with log.open('w') as stream:
                    child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    last=time.monotonic();size=0
                    while child.poll() is None:
                        time.sleep(5);current=log.stat().st_size
                        if current!=size:size=current;last=time.monotonic()
                        tail=log.read_text(errors='replace')[-15000:]
                        if '[crash] A crash has occurred' in tail or time.monotonic()-last>600:
                            os.killpg(child.pid,signal.SIGTERM)
                            try:child.wait(timeout=15)
                            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
                            break
                        status(state='running',object=name,profile=label,child_pid=child.pid,log=str(log))
                if child.returncode==0 and (directory/'evaluation.json').exists():break
            else:raise RuntimeError(f'{name}/{label} failed')
    rows=[]
    for name,method,_ in cases:
        for label,profile,legacy in profiles:
            r=json.loads((OUT/label/name/'evaluation.json').read_text());by={}
            for x in r['records']:by.setdefault(x['source_trial'],[]).append(x)
            rows.append(dict(object=name,method=method,profile=label,eligible=len(by),normal_control=sum(x['success'] and x['condition']=='gravity_nz' for x in r['records']),
                gravity_all_six=sum(all(x['success'] for x in xs if x['group']=='gravity') for xs in by.values()),
                all18=sum(all(x['success'] for x in xs) for xs in by.values()),individual_conditions_pass=sum(x['success'] for x in r['records'])))
    (OUT/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n');status(state='complete');print(json.dumps(rows,indent=2),flush=True)
except Exception as error:status(state='failed',error=str(error));raise
