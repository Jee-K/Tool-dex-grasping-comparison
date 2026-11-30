"""Render five verified recorded grasps in Isaac RTX and assemble a scientific figure."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import numpy as np
from PIL import Image
R=Path(__file__).resolve().parents[1];A=R/'artifacts/grasp-comparison-v2'
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=R/'artifacts/successful-grasps-figure-v1');p.add_argument('--assemble-only',action='store_true');a=p.parse_args();O=a.output.resolve();O.mkdir(parents=True,exist_ok=True);(O/'screenshots').mkdir(exist_ok=True)
choices=[('hammer','Hammer','dexzero-active',81,1),('screwdriver','Screwdriver','dexzero-active',81,3),('drill','Power drill','dexzero-active',83,16),('clamp','Clamp','dgn-free',83,0),('scissors','Scissors','dexzero-active',82,1)]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=[]
for name,label,variant,seed,trial in choices:
 base=A/'physics'/variant/str(seed)/name/'static';load=A/'loads'/variant/str(seed)/name
 report=json.loads((base/'evaluation.json').read_text());record=next(x for x in report['records'] if x['trial']==trial)
 loaded=json.loads((load/'evaluation.json').read_text());tests=[r for r in loaded['records'] if r['source_trial']==trial]
 assert record['success'] and len(tests)==18 and all(r['success'] for r in tests),(name,trial)
 data=np.load(base/'evaluation-replay.npz');frame=len(data['body_poses'])-2
 row=dict(object=name,label=label,variant=variant,method=report['method'],seed=seed,trial=trial,grasp_index=record['grasp_index'],retention_success=True,all18_passed=True,load_conditions=[x['condition'] for x in tests],frame=frame,time_seconds=frame/float(data['fps']),screenshot=str(O/'screenshots'/f'{name}.png'),baseline_report=str(base/'evaluation.json'),load_report=str(load/'evaluation.json'),baseline_report_sha256=sha(base/'evaluation.json'),load_report_sha256=sha(load/'evaluation.json'),recording_sha256=sha(base/'evaluation-replay.npz'),display='Original visual meshes referenced into render-only Xforms at recorded rigid-body poses. Arm, ground and table omitted; hand/tool geometry and poses unchanged.')
 manifest.append(row)
 if not a.assemble_only:
  command=[R/'replay-grasp-isaac.sh','--variant',variant,'--object',name,'--seed',str(seed),'--trial',str(trial),'--offscreen','--screenshot',row['screenshot'],'--closeup','--hide-context','--width','1100','--height','1100','--kit_args=--disable omni.kit.telemetry']
  print('CAPTURE',name,variant,seed,trial,flush=True)
  with (O/f'{name}.log').open('w') as f:subprocess.run(list(map(str,command)),cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300)
  assert Path(row['screenshot']).exists()
(O/'selection.json').write_text(json.dumps(dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),examples=manifest,selection='One selected all18-load survivor per tool; illustrative examples, not a method ranking. Methods differ by panel.',source_completed_verification=str(A/'verification.json')),indent=2))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'savefig.facecolor':'white'})
fig,axes=plt.subplots(1,5,figsize=(18,5.4),facecolor='white');fig.subplots_adjust(left=.015,right=.985,bottom=.20,top=.77,wspace=.045)
for i,(ax,row) in enumerate(zip(axes,manifest)):
 im=np.asarray(Image.open(row['screenshot']).convert('RGB'))
 # Tight crop for the panel; full untouched RTX screenshots remain available.
 border=np.concatenate((im[0],im[-1],im[:,0],im[:,-1]),axis=0);background=np.median(border,axis=0)
 mask=np.max(np.abs(im.astype(float)-background),axis=-1)>18
 ys,xs=np.where(mask)
 if not len(xs):raise ValueError('Screenshot has no visible foreground:'+row['object'])
 margin=45;x0=max(0,int(xs.min())-margin);x1=min(im.shape[1],int(xs.max())+margin+1);y0=max(0,int(ys.min())-margin);y1=min(im.shape[0],int(ys.max())+margin+1)
 row['panel_crop_xyxy']=[x0,y0,x1,y1]
 cropped=im[y0:y1,x0:x1];side=max(cropped.shape[:2]);canvas=Image.new('RGB',(side,side),tuple(int(x) for x in background));canvas.paste(Image.fromarray(cropped),((side-cropped.shape[1])//2,(side-cropped.shape[0])//2));ax.imshow(canvas);ax.set_axis_off();ax.set_title(f"({chr(97+i)})  {row['label']}",fontsize=14,fontweight='bold',pad=15,color='#162838')
 method='DexGrasp-Zero · active policy' if row['variant']=='dexzero-active' else 'DexGraspNet · free-space'
 box=ax.get_position();cx=(box.x0+box.x1)/2
 fig.text(cx,.155,method,ha='center',fontsize=9.5,color='#33475a')
 fig.text(cx,.11,'18 / 18 load tests passed',ha='center',fontsize=10.5,color='#167349',fontweight='bold')
fig.text(.025,.93,'Successful grasps across five workshop tools',fontsize=23,fontweight='bold',color='#162838',ha='left')
fig.text(.025,.86,'Right PSYONIC Ability Hand on UR5e  |  Recorded Isaac Lab / PhysX experiments',fontsize=12,color='#526575',ha='left')
fig.text(.025,.045,'Selected final retention poses. Each grasp passed six gravity directions, six 5 N pulls and six 0.1 N·m twists.',fontsize=10,color='#526575',ha='left')
fig.text(.025,.012,'Grasp stability does not establish functional tool use. Arm/table omitted for clarity; original meshes are rendered at recorded hand/tool poses.',fontsize=9,color='#6b7d8c',ha='left')
for suffix in ('png','pdf'):fig.savefig(O/f'successful-tool-grasps.{suffix}',dpi=240)
plt.close(fig)
(O/'selection.json').write_text(json.dumps(dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),examples=manifest,selection='One selected all18-load survivor per tool; illustrative examples, not a method ranking. Methods differ by panel.',source_completed_verification=str(A/'verification.json')),indent=2))
print('FIGURE',O/'successful-tool-grasps.png',flush=True)
