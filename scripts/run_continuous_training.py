"""Resumable staged pose-reaching training, with automatic tabletop evaluation."""
import argparse,fcntl,json,os,re,signal,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--output',type=Path,default=ROOT/'artifacts/continuous-pose/extensive-v1')
p.add_argument('--num-envs',type=int,default=128)
p.add_argument('--updates',type=int,nargs=3,default=[2000,2000,8000],metavar=('WARMUP','INTERMEDIATE','FULL'))
p.add_argument('--evaluation-seeds',type=int,nargs='+',default=[805,906])
p.add_argument('--max-attempts',type=int,default=4)
p.add_argument('--curriculum',choices=('staged','finetune'),default='staged')
p.add_argument('--finetune-updates',type=int,default=10000)
p.add_argument('--timing-profile',choices=('long','legacy'),default='long')
p.add_argument('--fresh-critic',action='store_true')
p.add_argument('--gamma',type=float,default=.997)
a=p.parse_args()
if min(a.updates)<1:p.error('All three stage update counts must be positive')
if a.finetune_updates<1:p.error('Fine-tuning updates must be positive')
a.output=a.output.resolve();a.checkpoint=a.checkpoint.resolve()
if not a.checkpoint.is_file():p.error('Starting checkpoint must exist')
a.output.mkdir(parents=True,exist_ok=True)
lock=(a.output/'.supervisor.lock').open('a+')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:sys.exit('A continuous-training supervisor is already using this directory')
env=os.environ.copy();env.update(OMNI_KIT_ACCEPT_EULA='YES',WANDB_MODE='disabled',PYTHONUNBUFFERED='1',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python')
child=None;status_path=a.output/'supervisor-status.json'
stages=[dict(name='warmup',upright_degrees=30,swing_degrees=10),dict(name='intermediate',upright_degrees=60,swing_degrees=20),dict(name='full',upright_degrees=90,swing_degrees=25)]
updates=a.updates
if a.curriculum=='finetune':stages=stages[-1:];updates=[a.finetune_updates]
from pose_timing import timing_profile
plan=dict(starting_checkpoint=str(a.checkpoint),num_envs=a.num_envs,updates=updates,seeds=a.evaluation_seeds,
          stages=stages,curriculum=a.curriculum,timing_profile=a.timing_profile,timing=timing_profile(a.timing_profile).config(),
          fresh_critic=a.fresh_critic or a.curriculum=='finetune',gamma=a.gamma,
          finger_count_objective=False,grasp_latch=False,overhand_start=True)
plan_path=a.output/'training-plan.json'
if plan_path.exists() and json.loads(plan_path.read_text())!=plan:sys.exit('Different plan already exists; use a new output directory')
plan_path.write_text(json.dumps(plan,indent=2)+'\n')

def status(**values):
    values.update(updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),supervisor_pid=os.getpid())
    pending=status_path.with_suffix('.pending.json');pending.write_text(json.dumps(values,indent=2)+'\n');pending.replace(status_path)

def terminate():
    if child is not None and child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()

def interrupted(signum,frame):
    terminate();status(state='stopped',signal=signum);sys.exit(128+signum)

signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)

def numbered(directory):
    candidates=[]
    for path in directory.glob('model_*.pt'):
        m=re.fullmatch(r'model_(\d+)\.pt',path.name)
        if m and path.stat().st_size>0:candidates.append((int(m.group(1)),path))
    return max(candidates,key=lambda item:item[0]) if candidates else None

def iteration(checkpoint):
    m=re.fullmatch(r'model_(\d+)\.pt',checkpoint.name)
    if m:return int(m.group(1))
    sibling=numbered(checkpoint.parent)
    if sibling:return sibling[0]
    raise ValueError(f'No numbered checkpoint alongside {checkpoint}')

def publish_checkpoint(path):
    pending=a.output/'latest-checkpoint.pending.txt';pending.write_text(str(path.resolve())+'\n');pending.replace(a.output/'latest-checkpoint.txt')

def run(command,phase,attempt,checkpoint_directory=None):
    global child
    logfile=a.output/f'{phase}-attempt-{attempt}.log'
    print(f'{phase}: starting attempt {attempt}; log {logfile}',flush=True)
    with logfile.open('a',buffering=1) as log:
        log.write('\nCOMMAND '+json.dumps(list(map(str,command)))+'\n');position=logfile.stat().st_size
        child=subprocess.Popen(list(map(str,command)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        started=time.monotonic();last_output=started;last_status=0;tail='';ready=False
        while child.poll() is None:
            time.sleep(5)
            with logfile.open() as reader:
                reader.seek(position);new=reader.read();position=reader.tell();tail=(tail+new)[-60000:]
            if new:last_output=time.monotonic()
            ready|=('Learning iteration' in tail or 'Pose evaluation' in tail)
            if not ready and ('[crash] A crash has occurred' in tail or time.monotonic()-started>240):
                print(f'{phase}: startup failure; terminating this attempt.',flush=True);terminate();return False
            if ready and time.monotonic()-last_output>600:
                print(f'{phase}: output stalled; restarting from saved checkpoint.',flush=True);terminate();return False
            if time.monotonic()-last_status>30:
                matches=re.findall(r'Learning iteration\s+(\d+)/(\d+)',tail)
                progress=int(matches[-1][0]) if matches else None
                checkpoint=numbered(checkpoint_directory) if checkpoint_directory else None
                if checkpoint:publish_checkpoint(checkpoint[1])
                status(state='running',phase=phase,attempt=attempt,child_pid=child.pid,iteration=progress,log=str(logfile),checkpoint=str(checkpoint[1]) if checkpoint else None)
                print(f'{phase}: '+(f'iteration {progress}' if progress is not None else 'initializing/evaluating'),flush=True)
                last_status=time.monotonic()
        if child.returncode:print(f'{phase}: exited {child.returncode}',flush=True)
        return child.returncode==0

def evaluate(checkpoint,directory,seed,reset_mode,upright,swing,phase):
    report=directory/'evaluation.json'
    if not report.is_file():
        command=[ROOT/'train-continuous-hammer.sh','--mode','evaluate','--checkpoint',checkpoint,'--seed',seed,
                 '--num-envs',a.num_envs,'--reset-mode',reset_mode,'--eval-reset-mode',reset_mode,
                 '--upright-degrees',upright,'--swing-degrees',swing,'--output',directory]
        command+=['--timing-profile',a.timing_profile,'--gamma',a.gamma]
        for attempt in range(1,a.max_attempts+1):
            if run(command,phase,attempt):break
        else:raise RuntimeError(f'{phase} failed after {a.max_attempts} attempts')
    r=json.loads(report.read_text())
    if r['completed_episodes']!=r['expected_episodes']:raise RuntimeError(f'{phase}: incomplete evaluation')
    keys=('reset_mode','full_tabletop','upright_degrees','swing_degrees','completed_episodes','stage_successes','full_sequence_successes','dropped','recovery_attempts','recovery_successes','timing_profile')
    return {k:r[k] for k in keys if k in r}

def main():
    current=a.checkpoint;publish_checkpoint(current);reports=[]
    status(state='starting',checkpoint=str(current),total_updates=sum(updates))
    for index,stage in enumerate(plan['stages']):
        directory=a.output/stage['name'];directory.mkdir(exist_ok=True)
        stage_plan=directory/'stage-plan.json'
        if stage_plan.exists():saved=json.loads(stage_plan.read_text())
        else:
            saved=dict(starting_checkpoint=str(current),target_iteration=iteration(current)+updates[index])
            stage_plan.write_text(json.dumps(saved,indent=2)+'\n')
        done=(directory/'final.pt').is_file() and (directory/'evaluation.json').is_file()
        for attempt in range(1,a.max_attempts+1):
            if done:break
            latest=numbered(directory);checkpoint=latest[1] if latest else Path(saved['starting_checkpoint'])
            remaining=max(1,saved['target_iteration']-iteration(checkpoint))
            command=[ROOT/'train-continuous-hammer.sh','--checkpoint',checkpoint,'--iterations',remaining,'--num-envs',a.num_envs,
                     '--reset-mode','mixed','--eval-reset-mode','tabletop','--upright-degrees',stage['upright_degrees'],
                     '--swing-degrees',stage['swing_degrees'],'--output',directory]
            command+=['--timing-profile',a.timing_profile,'--gamma',a.gamma,
                      '--checkpoint-load-mode','actor' if not latest and plan['fresh_critic'] else 'resume']
            done=run(command,f'train-{stage["name"]}',attempt,directory)
        if not done:raise RuntimeError(f'{stage["name"]} training failed; checkpoints preserved')
        current=directory/'final.pt';publish_checkpoint(current)
        held=evaluate(current,directory/'held-evaluation',1000+index,'held',stage['upright_degrees'],stage['swing_degrees'],f'held-{stage["name"]}')
        table=json.loads((directory/'evaluation.json').read_text())
        reports.append(dict(stage=stage,held=held,tabletop={k:table[k] for k in ('completed_episodes','stage_successes','full_sequence_successes')}))
        (a.output/'stage-results.json').write_text(json.dumps(reports,indent=2)+'\n')
    final={}
    baseline=None
    if a.curriculum=='finetune':
        baseline=evaluate(a.checkpoint,a.output/'starting-policy-long-window-baseline',a.evaluation_seeds[0],'tabletop',90,25,'starting-policy-baseline')
    for seed in a.evaluation_seeds:
        final[str(seed)]=evaluate(current,a.output/f'full-tabletop-seed{seed}',seed,'tabletop',90,25,f'final-{seed}')
    summary=dict(checkpoint=str(current),total_requested_updates=sum(updates),stages=reports,full_tabletop_evaluations=final,
                 timing_profile=a.timing_profile,timing=plan['timing'],starting_policy_same_timing_baseline=baseline,
                 finger_count_objective=False,grasp_latch=False,overhand_start=True,workpiece_impact_tested=False)
    (a.output/'training-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    status(state='complete',summary=str(a.output/'training-summary.json'),checkpoint=str(current));print(json.dumps(summary,indent=2),flush=True)

try:main()
except Exception as exc:
    terminate();status(state='failed',error=str(exc));raise
