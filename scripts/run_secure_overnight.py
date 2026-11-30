"""Supervise resumable overnight training and full-tabletop evaluations."""
import argparse,fcntl,json,os,re,signal,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--iterations',type=int,default=10000,help='Additional PPO updates after the starting checkpoint.')
p.add_argument('--num-envs',type=int,default=128)
p.add_argument('--checkpoint',type=Path,default=ROOT/'artifacts/secure-grasp/ppo-reactive-latch-2/model_250.pt')
p.add_argument('--states',type=Path,default=ROOT/'artifacts/secure-grasp/curriculum-mixed-v1.npz')
p.add_argument('--output',type=Path,default=ROOT/'artifacts/secure-grasp/overnight-v1')
p.add_argument('--evaluation-seeds',type=int,nargs='+',default=[805,906])
p.add_argument('--startup-timeout',type=int,default=240)
p.add_argument('--max-attempts',type=int,default=4)
a=p.parse_args()
if a.iterations<1:p.error('Iterations must be positive')
a.output=a.output.resolve();a.checkpoint=a.checkpoint.resolve();a.states=a.states.resolve()
if not a.checkpoint.is_file() or not a.states.is_file():p.error('Checkpoint and curriculum file must exist')
match=re.fullmatch(r'model_(\d+)\.pt',a.checkpoint.name)
if not match:p.error('Use a numbered model checkpoint so restart iteration accounting is explicit')
a.output.mkdir(parents=True,exist_ok=True)
lock=(a.output/'.overnight.lock').open('a+')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:sys.exit('Another overnight supervisor is already using this output directory')
env=os.environ.copy();env.update(OMNI_KIT_ACCEPT_EULA='YES',WANDB_MODE='disabled',PYTHONUNBUFFERED='1',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python')
status_path=a.output/'supervisor-status.json';child=None
target=int(match.group(1))+a.iterations
plan=dict(starting_checkpoint=str(a.checkpoint),target_iteration=target,states=str(a.states),num_envs=a.num_envs,evaluation_seeds=a.evaluation_seeds)
plan_path=a.output/'overnight-plan.json'
if plan_path.exists() and json.loads(plan_path.read_text())!=plan:
    sys.exit('This output directory has a different run plan; use a new --output directory.')
plan_path.write_text(json.dumps(plan,indent=2)+'\n')

def write_status(**fields):
    fields.update(updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),supervisor_pid=os.getpid(),target_iteration=target)
    pending=status_path.with_suffix('.pending.json');pending.write_text(json.dumps(fields,indent=2)+'\n');pending.replace(status_path)

def terminate_child():
    global child
    if child is not None and child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()

def interrupted(signum,frame):
    terminate_child();write_status(state='stopped',signal=signum);sys.exit(128+signum)

signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)

def latest_checkpoint():
    options=[(int(match.group(1)),a.checkpoint)]
    for path in a.output.glob('model_*.pt'):
        m=re.fullmatch(r'model_(\d+)\.pt',path.name)
        if m and path.stat().st_size>0:options.append((int(m.group(1)),path))
    return max(options,key=lambda item:item[0])

def run_attempt(command,phase,attempt):
    global child
    logfile=a.output/f'{phase}-attempt-{attempt}.log'
    print(f'{phase}: attempt {attempt}; detailed log: {logfile}',flush=True)
    with logfile.open('a',buffering=1) as log:
        log.write('\nCOMMAND '+json.dumps(list(map(str,command)))+'\n')
        start_offset=logfile.stat().st_size
        child=subprocess.Popen(list(map(str,command)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        started=time.monotonic();last_update=0;ready=False;position=start_offset;tail='';last_output=started
        while child.poll() is None:
            time.sleep(5)
            with logfile.open() as reader:
                reader.seek(position);new=reader.read();tail=(tail+new)[-60000:];position=reader.tell()
            if new:last_output=time.monotonic()
            ready|=any(marker in tail for marker in ('Learning iteration','Curriculum evaluation','Full-chain evaluation'))
            startup_crash='[crash] A crash has occurred' in tail
            if not ready and (startup_crash or time.monotonic()-started>a.startup_timeout):
                print(f'{phase}: Kit startup failed or stalled; terminating this attempt before retry.',flush=True)
                terminate_child();return False
            if ready and time.monotonic()-last_output>600:
                print(f'{phase}: no output for 10 minutes; restarting from a saved checkpoint.',flush=True)
                terminate_child();return False
            if time.monotonic()-last_update>30:
                iterations=re.findall(r'Learning iteration\s+(\d+)/(\d+)',tail)
                progress=iterations[-1][0] if iterations else None
                write_status(state='running',phase=phase,attempt=attempt,child_pid=child.pid,latest_iteration=progress,log=str(logfile))
                print(f'{phase}: '+(f'iteration {progress}' if progress else 'initializing/evaluating'),flush=True)
                last_update=time.monotonic()
        if child.returncode:
            print(f'{phase}: process exited {child.returncode}; see {logfile}',flush=True)
        return child.returncode==0

def main():
    write_status(state='starting',starting_checkpoint=str(a.checkpoint),iterations=a.iterations)
    # A final checkpoint and completed curriculum report mean training finished
    # on an earlier invocation; proceed directly to remaining evaluations.
    trained=(a.output/'final.pt').is_file() and (a.output/'evaluation.json').is_file()
    for attempt in range(1,a.max_attempts+1):
        if trained:break
        iteration,checkpoint=latest_checkpoint();remaining=max(1,target-iteration)
        cmd=[ROOT/'train-secure-regrasp.sh','--checkpoint',checkpoint,'--states',a.states,'--secure-latch',
             '--num-envs',a.num_envs,'--iterations',remaining,'--output',a.output]
        trained=run_attempt(cmd,'train',attempt)
    if not trained:raise RuntimeError('Training failed repeatedly; latest checkpoints are preserved. Inspect attempt logs before restarting.')
    results={}
    for seed in a.evaluation_seeds:
        directory=a.output/f'full-chain-seed{seed}';report=directory/'evaluation.json'
        if not report.is_file():
            cmd=[ROOT/'python.sh',ROOT/'scripts/evaluate_secure_pickup.py','--kit_args=--disable omni.kit.telemetry',
                 '--controller','learned','--checkpoint',a.output/'final.pt','--secure-latch','--seed',seed,
                 '--num-envs',a.num_envs,'--output',directory]
            passed=False
            for attempt in range(1,a.max_attempts+1):
                if run_attempt(cmd,f'eval-{seed}',attempt):passed=True;break
            if not passed:raise RuntimeError(f'Training completed, but seed {seed} evaluation failed; checkpoint preserved.')
        r=json.loads(report.read_text())
        results[str(seed)]={k:r[k] for k in ('episodes','pickup_successes','secure_successes','all_four_secure_successes','final_lifted','secure_before_disturbance','disturbance_survivors')}
    summary=dict(checkpoint=str(a.output/'final.pt'),curriculum_evaluation=str(a.output/'evaluation.json'),
                 full_tabletop_evaluations=results,baseline_seed805={'episodes':128,'pickup_successes':75,'secure_successes':0,'all_four_secure_successes':0,'final_lifted':30},
                 note='Training starts from saved held states, including geometry initialized wraps. Full tabletop evaluations start with the hammer on the table; the controller includes an explicit contact reflex.')
    (a.output/'overnight-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    write_status(state='complete',summary=str(a.output/'overnight-summary.json'))
    print(json.dumps(summary,indent=2),flush=True)

try:main()
except Exception as exc:
    terminate_child();write_status(state='failed',error=str(exc));raise
