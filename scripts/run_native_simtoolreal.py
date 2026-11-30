"""Run the native active policy and branch each retained trajectory into 18 fresh environments."""
import json
import os
import subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/native-tool-baselines-v1'
def run(tool,extra,log):
    cmd=[ROOT/'vendor/simtoolreal/.venv_isaacsim/bin/python','-u',ROOT/'scripts/native_tool_simtoolreal.py','--tool',tool,*extra]
    with log.open('w') as f:
        subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,OMNI_KIT_ACCEPT_EULA='YES'),stdout=f,stderr=subprocess.STDOUT,check=True)
def main():
    for tool in ('hammer','drill','clamp','tape_measure','screwdriver'):
        d=OUT/'physics/simtoolreal/81'/tool
        if not (d/'retention.json').exists():run(tool,[],OUT/f'simtoolreal-{tool}.log')
        h=json.loads((d/'retention.json').read_text());assert h['attempts']==32
        loads=[];winners=[]
        for r in h['trials']:
            if not r['success']:continue
            i=r['trial'];f=d/f'branch-{i:03d}.json'
            if not f.exists():run(tool,['--phase','load','--source-trial',str(i)],OUT/f'simtoolreal-{tool}-load-{i}.log')
            branch=json.loads(f.read_text());assert len({x['condition'] for x in branch})==18
            if all(z['success'] for z in branch):winners.append(i)
            loads.extend(branch)
        s=dict(method='simtoolreal',seed=81,tool=tool,attempts=32,retained=h['retained'],all18=len(winners),all18_indices=winners,load_trials=len(loads))
        tmp=d/'loads.tmp';tmp.write_text(json.dumps(dict(summary=s,conditions=loads),indent=2));tmp.replace(d/'loads.json')
        print('Complete',s,flush=True)
if __name__=='__main__':main()
