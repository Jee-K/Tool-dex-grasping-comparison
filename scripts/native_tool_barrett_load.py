"""Score native Barrett dynamics traces, preserving unsuccessful solver calls."""
import argparse
import concurrent.futures
import json
import os
import subprocess
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from native_tool_hand_cases import ROOT,OUT,TOOLS
from native_tool_metrics import score,load_settle
from grasp_robustness_protocol import conditions,wrench

REPO=ROOT/'vendor/graspit'
BINARY=OUT/'graspit-build/barrett_dynamics'
ENV=dict(os.environ,GRASPIT=str(REPO),QT_QPA_PLATFORM='offscreen',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def save(path,data):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False));t.replace(path)
def pose(t,r):return np.r_[t,r.as_quat()[[3,0,1,2]]].tolist()
def run(tool,folder,job):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'trajectory.json'
    if path.exists():return json.loads(path.read_text())
    save(folder/'job.json',job)
    args=[BINARY,REPO/'models/robots/Barrett/Barrett.xml',OUT/'graspit-preshapes'/tool/'object.xml',folder/'job.json',folder/'trajectory.tmp']
    with (folder/'solver.log').open('w') as f:
        try:code=subprocess.run(list(map(str,args)),cwd=folder,env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=200).returncode
        except subprocess.TimeoutExpired:code=124
    if code:
        return {'status':'solver_exit_'+str(code),'trace':[]}
    (folder/'trajectory.tmp').replace(path)
    return json.loads(path.read_text())

class Replay:
    def __init__(self,rows,asset,hand):
        self.n=1;self.i=0
        o=np.asarray(rows)
        self.force=o[:,7];self.r=Rotation.from_quat(o[:,[4,5,6,3]]);self.p=o[:,:3]/1000.
        self.palm=Rotation.from_quat(np.asarray(hand)[[4,5,6,3]]).inv()
        self.palm_p=np.asarray(hand[:3])/1000.
        vs=np.asarray([[float(x) for x in l.split()[1:4]] for part in asset['collision_parts'] for l in Path(part).read_text().splitlines() if l.startswith('v ')])
        self.clear=self.p[:,2]+(self.r.as_matrix()[:,2,:]@vs.T).min(1)
        self.floor_centers=.4-asset['bounds_m'][0][2]
    def step(self,ft=None):self.i+=1
    def observe(self):
        k=self.i
        return self.palm.apply(self.p[k:k+1]-self.palm_p),(self.palm*self.r[k:k+1]).as_quat(),self.clear[k:k+1],self.p[k:k+1,2]
    def touching(self):return self.force[self.i:self.i+1]>.1

def trial(args):
    tool,i,seed,xy,rot=args
    asset=TOOLS[tool]
    root=OUT/'physics/graspit-kinematic'/str(seed)/tool
    case=root/f'{i:03d}'
    result=case/'outcome.json'
    if result.exists():return json.loads(result.read_text())
    row=json.loads((OUT/'graspit-preshapes'/tool/f'{i:03d}'/'planner.json').read_text())
    h=row['pose'];hr=Rotation.from_quat(np.asarray(h)[[4,5,6,3]])
    o=np.r_[xy,.65-asset['bounds_m'][0][2]]*1000
    job=dict(hand=pose(o+rot.apply(h[:3]),rot*hr),object=pose(o,rot),motors=row['motors'],full_posture=row['preshape'],dynamic_closure=True,
             wrench=[0.]*6,mass=asset['mass_kg'],drop_below_mm=400.,load=False)
    data=run(tool,case/'hold',job)
    status=data['status']
    retained=None
    if status=='dropped':retained=False
    if status=='ok':
        sim=Replay(data['trace'],asset,job['hand']);sim.i=300
        hold=score(sim,600,None)[0];retained=hold['success']
    else:hold={'success':retained}
    hold.update(trial=i,solver_status=status)
    loads=[]
    if retained:
        for c in conditions():
            v=np.concatenate(wrench(c,asset['mass_kg'])).tolist()
            restore=dict(job,object=data['object'],hand=data['hand'],links=data['links'],motors=data['motor_targets'],full_posture=data['full_posture'],load=True,wrench=v)
            branched=run(tool,case/c['name'],restore)
            s=branched['status'];passed=False if s=='dropped' else None
            record={}
            if s=='ok':
                sim=Replay(branched['trace'],asset,restore['hand'])
                settled=bool(load_settle(sim)[0]);record=score(sim,660,np.array([v]),True)[0]
                passed=bool(settled and record['success']);record['settled']=settled
            record.update(trial=i,condition=c['name'],success=passed,solver_status=s);loads.append(record)
    out={'hold':hold,'loads':loads}
    save(result,out)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=81);p.add_argument('--tool',choices=list(TOOLS));p.add_argument('--limit',type=int,default=32);args=p.parse_args()
    for tool,asset in TOOLS.items():
        if args.tool and args.tool!=tool:continue
        root=OUT/'physics/graspit-kinematic'/str(args.seed)/tool
        check=dict(object=[0.,0.,700.,1,0,0,0],hand=[500.,500.,700.,1,0,0,0],mass=asset['mass_kg'],motors=[0]*4,
                   full_posture='0 0 0 0 0 0 0 0 0 0',control=True,wrench=[0.]*6,drop_below_mm=0.)
        ref=run(tool,root/'calibration',check)
        if ref['status']!='ok':raise RuntimeError(('free-fall calibration failed',ref['status']))
        a=np.array(ref['trace']);fall=(a[0,2]-a[-1,2])/1000.;t=a[-1,-1]
        assert abs(2*fall/t**2-9.81)<.25 and a[:,7].max()<.1,(fall,t)
        rng=np.random.default_rng(args.seed);xy=rng.uniform(-.015,.015,(32,2));yaw=rng.uniform(-15,15,32)
        jobs=[(tool,i,args.seed,xy[i],Rotation.from_euler('z',yaw[i],degrees=True)) for i in range(args.limit)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(trial,jobs))
        holds=[r['hold'] for r in results];loads=[x for r in results for x in r['loads']]
        k=sum(h['success'] is True for h in holds);unknown=sum(h['success'] is None for h in holds)
        winners=[r['hold']['trial'] for r in results if len(r['loads'])==18 and all(x['success'] is True for x in r['loads'])]
        possible=unknown+sum(len(r['loads'])==18 and any(x['success'] is None for x in r['loads']) and all(x['success'] is not False for x in r['loads']) for r in results)
        summary=dict(method='graspit-kinematic',tool=tool,seed=args.seed,attempts=len(holds),retained=k,all18=len(winners),load_trials=len(loads),all18_indices=winners,unresolved_hold=unknown,unresolved_all18=possible,unresolved_load_conditions=sum(x['success'] is None for x in loads))
        save(root/'retention.json',dict(summary,engine='native GraspIt dynamics',trials=holds,free_fall_acceleration_m_s2=2*fall/t**2))
        save(root/'loads.json',dict(summary=summary,conditions=loads))
        print('BARRETT',summary,flush=True)
if __name__=='__main__':main()
