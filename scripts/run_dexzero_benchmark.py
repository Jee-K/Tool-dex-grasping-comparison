"""Run the frozen native policy transfer on all tools, with startup retries."""
import argparse,json,os,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'artifacts/dexgrasp-zero/benchmark-v1');a=p.parse_args()
OUT=a.output.resolve();OUT.mkdir(parents=True,exist_ok=True)
assets=json.loads((ROOT/'artifacts/dexgraspnet/assets/manifest.json').read_text());env=os.environ.copy();env.update(OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1')
child=None
def status(**fields):fields.update(pid=os.getpid(),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));(OUT/'status.json').write_text(json.dumps(fields,indent=2)+'\n')
def interrupted(sig,frame):
    if child is not None and child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
    status(state='stopped',signal=sig);raise SystemExit(128+sig)
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
for asset in assets:
    name=asset['name'];out=OUT/name/'pickup';out.mkdir(parents=True,exist_ok=True)
    if (out/'evaluation.json').exists():continue
    for attempt in range(1,5):
        command=[Path.home()/'.local/bin/uv','run','--project',ROOT/'vendor/IsaacLab','--locked','--extra','isaacsim','--extra','video','--with','torch-geometric==2.7.0','--with','urdf-parser-py==0.0.4',
                 'python',ROOT/'scripts/evaluate_dexzero_isaac.py','--kit_args=--disable omni.kit.telemetry','--object',name,'--trials','32','--output',out]
        log=out/f'attempt-{attempt}-{int(time.time())}.log'
        with log.open('a',buffering=1) as stream:
            child=subprocess.Popen(list(map(str,command)),cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True);started=time.monotonic();size=0;last_output=started
            while child.poll() is None:
                time.sleep(5);current=log.stat().st_size
                if current!=size:size=current;last_output=time.monotonic()
                tail=log.read_text(errors='replace')[-16000:]
                if '[crash] A crash has occurred' in tail or time.monotonic()-last_output>600 or time.monotonic()-started>7200:
                    os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=20);break
                status(state='running',object=name,attempt=attempt,child_pid=child.pid,log=str(log))
        if child.returncode==0 and (out/'evaluation.json').exists():break
    else:status(state='failed',object=name);raise RuntimeError(f'Native policy evaluation failed for {name}')
rows=[]
for asset in assets:
    r=json.loads((OUT/asset['name']/'pickup/evaluation.json').read_text());rows.append(dict(object=asset['name'],episodes=r['selected_grasps'],initialized=r['planned_trials'],lifted=r['lift_successes'],successes=r['successes']))
summary=dict(method='DexGrasp-Zero',group='native_policy_transfer',retraining=False,rows=rows,limitations='PhysX/UR5e/coupled-hand transfer with documented initializer/control/guidance differences, not original RaiSim reproduction')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');status(state='complete',rows=rows)
