"""Gated retention/upright curriculum, evaluated from real tabletop pickups."""
import argparse,fcntl,json,os,re,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--states',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--num-envs',type=int,default=128)
p.add_argument('--chunk-updates',type=int,default=1000)
p.add_argument('--chunks-per-level',type=int,default=6)
p.add_argument('--task',choices=('retention','grasp-adjustment'),default='retention')
p.add_argument('--angles',type=int,nargs='+',default=[0,15,30,45,60,75,90])
p.add_argument('--load-force',type=float,default=1.)
p.add_argument('--load-torque',type=float,default=.02)
p.add_argument('--adjust-seconds',type=float,default=30.)
p.add_argument('--keep-residual',action='store_true',help='Continue the existing adjustment policy instead of reinitializing it')
p.add_argument('--initial-updates',type=int,default=100)
a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
lock=(a.output/'.supervisor.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
environment=os.environ.copy();environment.update(PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1')
child=None
plan=dict(angles=a.angles,hold_seconds=10,rotation_speed_degrees_s=10,
          minimum_pickups=30,hold_gate=.8,rotation_gate=.7,verification_seconds=5,
          num_envs=a.num_envs,chunk_updates=a.chunk_updates,chunks_per_level=a.chunks_per_level,
          starting_checkpoint=str(a.checkpoint.resolve()),actual_pickup_states=str(a.states.resolve()),
          initial_head_zeroed=not a.keep_residual,initial_exploration_std=.025,initial_validation_updates=a.initial_updates,
          training_reset='tabletop',frozen_pickup_deterministic=True,fixed_learning_rate=3e-5)
if a.task=='grasp-adjustment':plan.update(task=a.task,adjustment_seconds=a.adjust_seconds,load_force_n=a.load_force,load_torque_nm=a.load_torque)
planfile=a.output/'training-plan.json'
if planfile.exists() and json.loads(planfile.read_text())!=plan:raise RuntimeError('Plan differs; use another output directory')
planfile.write_text(json.dumps(plan,indent=2)+'\n')
def write_status(**kw):
    kw.update(pid=os.getpid(),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    temporary=a.output/'status.pending.json';temporary.write_text(json.dumps(kw,indent=2)+'\n');temporary.replace(a.output/'status.json')
def stop_child():
    if child is not None and child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
def interrupted(sig,frame):
    stop_child();write_status(state='stopped',signal=sig);raise SystemExit(128+sig)
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
def numbered(directory):
    paths=[]
    for path in directory.glob('model_*.pt'):
        m=re.fullmatch(r'model_(\d+)\.pt',path.name)
        if m:paths.append((int(m[1]),path))
    return max(paths,default=None,key=lambda x:x[0])
def execute(command,directory,attempt,angle):
    global child
    logfile=directory/f'attempt-{attempt}.log'
    with logfile.open('a',buffering=1) as log:
        log.write('\nCOMMAND '+json.dumps(list(map(str,command)))+'\n')
        child=subprocess.Popen(list(map(str,command)),cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        start=time.monotonic();last_output=start;size=0;ready=False
        while child.poll() is None:
            time.sleep(5)
            current=logfile.stat().st_size
            if current!=size:last_output=time.monotonic();size=current
            with logfile.open() as reader:
                reader.seek(max(0,size-16000));tail=reader.read()
            ready|='Learning iteration' in tail or 'Retention evaluation' in tail
            if (not ready and ('[crash] A crash has occurred' in tail or time.monotonic()-start>240)) or time.monotonic()-last_output>600:
                stop_child();return False
            write_status(state='running',rotation_degrees=angle,child_pid=child.pid,log=str(logfile),checkpoint=str(directory/'final.pt') if (directory/'final.pt').exists() else None)
        return child.returncode==0
def run_chunk(checkpoint,angle,index,initial=False):
    directory=a.output/f'angle-{angle:02d}'/f'chunk-{index:02d}';directory.mkdir(parents=True,exist_ok=True)
    for attempt in range(1,5):
        if (directory/'evaluation.json').exists():break
        mode='evaluate' if (directory/'final.pt').exists() else 'train'
        source=directory/'final.pt' if mode=='evaluate' else checkpoint
        updates=a.initial_updates if initial else a.chunk_updates
        resume=[];latest=numbered(directory)
        if mode=='train' and latest:
            source=latest[1];target=json.loads((directory/'training-state.json').read_text())['target_iteration']
            updates=max(1,target-latest[0]);resume=['--resume']
        command=[ROOT/'train-grip-retention.sh','--mode',mode,'--controller','learned','--checkpoint',source,
                 '--states',a.states.resolve(),'--num-envs',a.num_envs,'--rotation-degrees',angle,'--rotation-speed',10,
                 '--iterations',updates,'--reset-mode','tabletop','--seed',1805+index,'--output',directory,*resume]
        if a.task=='grasp-adjustment':command+=['--task',a.task,'--load-force',a.load_force,'--load-torque',a.load_torque,'--adjust-seconds',a.adjust_seconds]
        if initial and mode=='train' and not latest and not a.keep_residual:command+=['--reset-residual']
        if execute(command,directory,attempt,angle):break
    report_path=directory/'evaluation.json'
    if not report_path.exists():raise RuntimeError(f'Worker failed after retries: {directory}')
    report=json.loads(report_path.read_text())
    if report['episodes']!=a.num_envs:raise RuntimeError('Incomplete tabletop evaluation')
    return directory/'final.pt',report
def main():
    current=a.checkpoint.resolve();results=[]
    for angle in plan['angles']:
        passed=False
        for index in range(a.chunks_per_level):
            candidate,r=run_chunk(current,angle,index,initial=angle==plan['angles'][0] and index==0)
            pickups=r['pickup_successes'];holds=r['hold_successes'];success=r['full_sequence_successes']
            rotation_rate=success/holds if holds else 0.
            passed=pickups>=plan['minimum_pickups'] and r['conditional_hold_rate']>=plan['hold_gate'] and (angle==0 or rotation_rate>=plan['rotation_gate'])
            entry=dict(angle=angle,chunk=index,checkpoint=str(candidate),pickups=pickups,holds=holds,hold_rate=r['conditional_hold_rate'],full_successes=success,rotation_rate_given_hold=rotation_rate,passed=passed)
            results.append(entry);(a.output/'results.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(entry),flush=True)
            # Preserve the last policy that passed every previous level.
            # Within the current level, continue optimization from this chunk.
            current=candidate
            if passed:
                (a.output/'last-passed-checkpoint.txt').write_text(str(candidate)+'\n');break
        if not passed:
            write_status(state='gate_not_met',rotation_degrees=angle,result=results[-1],reason='Stopped before increasing difficulty; inspect retention/rotation failures')
            return
    write_status(state='complete',checkpoint=str(current),results=str(a.output/'results.json'))
try:main()
except Exception as exc:
    stop_child();write_status(state='failed',error=str(exc));raise
