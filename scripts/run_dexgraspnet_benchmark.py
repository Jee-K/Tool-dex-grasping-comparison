"""Run selected physical protocols for five tools; default to grasp retention."""
import argparse,csv,fcntl,json,os,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--generation',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--trials',type=int,default=32)
p.add_argument('--protocols',default='static',help='Comma-separated protocols; default: static grasp retention only. Request pickup explicitly.')
p.add_argument('--method',choices=('DexGraspNet','GenDexGrasp','DRO-Grasp','GraspIt'),default='DexGraspNet')
p.add_argument('--wait-for-generation',action='store_true',help='Wait for all assets before starting GPU physics')
a=p.parse_args();a.protocols=tuple(dict.fromkeys(a.protocols.split(',')))
if not a.protocols or any(x not in ('static','pickup') for x in a.protocols):p.error('--protocols must contain static and/or pickup')
a.output=a.output.resolve();a.generation=a.generation.resolve();a.output.mkdir(parents=True,exist_ok=True)
lock=(a.output/'.supervisor.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assets=json.loads((ROOT/'artifacts/dexgraspnet/assets/manifest.json').read_text());child=None
environment=os.environ.copy();environment.update(OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1')
def status(**fields):
    fields.update(pid=os.getpid(),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    temporary=a.output/'status.pending.json';temporary.write_text(json.dumps(fields,indent=2)+'\n');temporary.replace(a.output/'status.json')
def terminate():
    if child is not None and child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
def interrupted(sig,frame):terminate();status(state='stopped',signal=sig);raise SystemExit(128+sig)
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
def worker(tool,protocol,directory,attempt):
    global child
    logpath=directory/f'attempt-{attempt}.log'
    command=[ROOT/'python.sh',ROOT/'scripts/evaluate_dexgraspnet_isaac.py','--kit_args=--disable omni.kit.telemetry',
             '--object',tool,'--grasps',a.generation/tool/'grasps.npz','--protocol',protocol,'--trials',a.trials,'--output',directory,'--method',a.method]
    print('Starting',tool,protocol,'attempt',attempt,'log',logpath,flush=True)
    with logpath.open('a',buffering=1) as log:
        log.write('\nCOMMAND '+json.dumps(list(map(str,command)))+'\n')
        child=subprocess.Popen(list(map(str,command)),cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        started=time.monotonic();last_output=started;size=0;ready=False;last_notice=0
        while child.poll() is None:
            time.sleep(5);current=logpath.stat().st_size
            if current!=size:last_output=time.monotonic();size=current
            with logpath.open() as reader:reader.seek(max(0,size-18000));tail=reader.read()
            ready|='Clone wrist placement' in tail
            if (not ready and ('[crash] A crash has occurred' in tail or time.monotonic()-started>240)) or time.monotonic()-last_output>900:
                terminate();return False
            status(state='running',object=tool,protocol=protocol,child_pid=child.pid,log=str(logpath))
            if time.monotonic()-last_notice>60:print(tool,protocol,'running',round(time.monotonic()-started),'seconds',flush=True);last_notice=time.monotonic()
        return child.returncode==0
def summarize():
    rows=[];reports=[]
    for asset in assets:
        tool=asset['name'];row=dict(object=tool,mass_kg=asset['mass_kg'])
        generation=a.generation/tool/'generation.json'
        if generation.exists():
            g=json.loads(generation.read_text());row.update(generated=g['candidates'],strict_geometry=g['strict_geometric_candidates'],table_clear=g['table_clear_candidates'])
            if a.method=='GenDexGrasp':
                row.update(contact_maps=g['maps'],raw_particles=g['raw_optimized_particles'],map_matches=g['selected_contact_matches'],
                           feasible_map_matches=g['selected_feasible_contact_matches'],hand_feasible=g['selected_hand_feasible'])
        for protocol in a.protocols:
            file=a.output/tool/protocol/'evaluation.json'
            if file.exists():
                r=json.loads(file.read_text());reports.append(r)
                row.update({protocol+'_selected':r['selected_grasps'],protocol+'_planned':r['planned_trials'],protocol+'_lifted':r['lift_successes'],protocol+'_successes':r['successes']})
                if a.method=='GenDexGrasp':row[protocol+'_matched_successes']=r['feasible_matched_physical_successes']
        rows.append(row)
    summary=dict(method={'DexGraspNet':'Official DexGraspNet tabletop energy/annealing with PSYONIC adapter','GenDexGrasp':'Released GenDexGrasp contact maps + constrained PSYONIC matching','DRO-Grasp':'Ability-trained released DRO architecture + constrained reconstruction','GraspIt':'Released GraspIt SimAnnPlanner + verified coupled Ability model'}[a.method],
                 protocols_tested=list(a.protocols),pretrained_contact_map_inference=a.method=='GenDexGrasp',neural_training=a.method=='DRO-Grasp',rows=rows,
                 generation=str(a.generation),physics='Isaac Sim / Isaac Lab PhysX',ground_truth_object_pose=True,
                 limitations=['Nominal benchmark masses and friction, uncalibrated hand dynamics','Scissors/clamp treated as rigid meshes','Static success is not pickup success','Generic stability objective has no functional grasp guidance'])
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    columns=sorted(set().union(*(r.keys() for r in rows)))
    with (a.output/'summary.csv').open('w') as file:
        writer=csv.DictWriter(file,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    return summary
try:
    if a.wait_for_generation:
        while any(not (a.generation/asset['name']/'generation.json').exists() for asset in assets):
            status(state='waiting_for_generation',generation=str(a.generation));time.sleep(5)
    for asset in assets:
        tool=asset['name']
        while not (a.generation/tool/'grasps.npz').exists():status(state='waiting_for_generation',object=tool,generation=str(a.generation));time.sleep(5)
        for protocol in a.protocols:
            directory=a.output/tool/protocol;directory.mkdir(parents=True,exist_ok=True)
            if (directory/'evaluation.json').exists():summarize();continue
            for attempt in range(1,5):
                if worker(tool,protocol,directory,attempt):break
            else:raise RuntimeError(f'{tool} {protocol} failed after four worker attempts')
            summary=summarize();print(json.dumps(summary['rows']),flush=True)
    status(state='complete',summary=str(a.output/'summary.json'));print('BENCHMARK COMPLETE',flush=True)
except Exception as exc:terminate();status(state='failed',error=str(exc));raise
