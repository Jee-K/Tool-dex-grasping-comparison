"""Separate full-range/firm-gain execution ablation, same 1Nm per-joint effort cap."""
import json,subprocess,os,argparse
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1'
p=argparse.ArgumentParser();p.add_argument('--limited-range',action='store_true');a=p.parse_args()
label='limitedrange-firm' if a.limited_range else 'fullrange-firm';profile='firm' if a.limited_range else 'firm-full';hand_range='legacy' if a.limited_range else 'manufacturer';generation='graspit-auto32-mu08-60cpu' if a.limited_range else 'graspit-auto-fullrange32-mu08-60cpu';out=O/(label+'-physics');env=os.environ.copy();env.update(GRASP_CONTROL_PROFILE=profile,GRASP_HAND_RANGE=hand_range,OMNI_KIT_ACCEPT_EULA='YES',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',PYTHONUNBUFFERED='1')
subprocess.run(['python3','scripts/run_dexgraspnet_benchmark.py','--method','GraspIt','--generation',str(O/generation),'--output',str(out),'--trials','32'],cwd=R,env=env,check=True)
for asset in json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text()):
 name=asset['name'];base=out/name/'static';dest=O/'corrected-robustness'/label/name;d=json.loads((base/'evaluation.json').read_text())
 if not d['successes'] or (dest/'evaluation.json').exists():continue
 cmd=[R/'python.sh','scripts/evaluate_grasp_control_ablation.py','--kit_args=--disable omni.kit.telemetry','--method','GraspIt','--object',name,'--baseline',base,'--output',dest,'--profile',profile]
 for attempt in range(1,4):
  with (O/f'{label}-robustness-{name}-{attempt}.log').open('a') as f:p=subprocess.run(list(map(str,cmd)),cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT)
  if p.returncode==0:break
 else:raise RuntimeError(name)
(O/(label+'-evaluation-status.json')).write_text(json.dumps(dict(state='complete',hand_range=hand_range,control_profile=profile,effort_nm_per_simulated_joint=1.,source='GraspIt direct epsilon+volume quality,32starts,max6000steps,60CPU-seconds perstart,matched friction0.8')))
