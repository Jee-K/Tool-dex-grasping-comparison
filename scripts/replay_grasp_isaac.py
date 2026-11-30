"""Loop recorded benchmark poses in the actual Isaac Lab / Isaac Sim viewport.

This is recorded playback, not a fresh policy rollout or physics evaluation.
It reads completed benchmark artifacts without modifying their results.
"""
import argparse,json,os,sys,time
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
R=Path(__file__).resolve().parents[1]
VARIANTS=('dexzero-active','dgn-free','dgn-table-control','graspit-auto','gendex-stock','gendex-identity300','dro-new-data','dro-root-corrected')
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--benchmark-root',type=Path,default=R/'artifacts/grasp-comparison-v2',help='Completed comparison directory containing physics and loads')
p.add_argument('--variant',choices=VARIANTS,default='dexzero-active');p.add_argument('--object',default='hammer');p.add_argument('--seed',type=int,default=81)
p.add_argument('--mode',choices=('retention','loads'),default='retention');p.add_argument('--condition',default='twist_px')
p.add_argument('--trial',type=int,help='Recorded source trial; default prefers an all18-load survivor')
p.add_argument('--speed',type=float,default=1.);p.add_argument('--offscreen',action='store_true');p.add_argument('--frames',type=int,default=0,help='Stop after this many displayed frames;0loops until closed')
p.add_argument('--screenshot',type=Path,help='Capture one recorded pose as an Isaac RTX screenshot')
p.add_argument('--snapshot-frame',type=int,default=-2,help='Recorded frame for screenshot; default is last frame inside the scored hold')
p.add_argument('--closeup',action='store_true',help='Frame the hand and tool from the palm side')
p.add_argument('--camera-offset',type=float,nargs=3,default=[-.25,.38,.23],help='Closeup camera offset in the hand frame, in metres')
p.add_argument('--width',type=int,default=1280);p.add_argument('--height',type=int,default=720)
p.add_argument('--hide-context',action='store_true',help='Hide table/ground/arm visuals for a hand/tool figure; recorded poses unchanged')
add_launcher_args(p);a=p.parse_args()
if a.speed<=0:p.error('--speed must be positive')
if a.offscreen and a.frames<=0 and not a.screenshot:p.error('--offscreen requires --frames or --screenshot')
if a.screenshot:a.enable_cameras=True
import numpy as np,torch
import isaaclab.sim as su
import native_grasp_task as ng
from grasp_benchmark_shared import custom_scene
from isaaclab_visualizers.kit import KitVisualizerCfg

def select():
 root=a.benchmark_root.expanduser().resolve()
 base=root/'physics'/a.variant/str(a.seed)/a.object/'static';loaded=root/'loads'/a.variant/str(a.seed)/a.object
 if not (base/'evaluation.json').exists():raise FileNotFoundError(base/'evaluation.json')
 baseline=json.loads((base/'evaluation.json').read_text());load=json.loads((loaded/'evaluation.json').read_text()) if (loaded/'evaluation.json').exists() else None
 by={}
 if load:
  for row in load['records']:by.setdefault(row['source_trial'],[]).append(row)
 successful=[r['trial'] for r in baseline['records'] if r['success']]
 winners=[t for t,rows in by.items() if len(rows)==18 and all(x['success'] for x in rows)]
 trial=a.trial if a.trial is not None else (winners or successful or [0])[0]
 if trial not in {r['trial'] for r in baseline['records']}:raise ValueError('Trial absent from recording')
 directory=base;index=trial
 if a.mode=='loads':
  if load is None:raise ValueError('No load recording available for this method/object')
  matches=[i for i,r in enumerate(load['records']) if r['source_trial']==trial and r['condition']==a.condition]
  if not matches:raise ValueError(f'No {a.condition} load for trial{trial}')
  directory=loaded;index=matches[0]
 data=np.load(directory/'evaluation-replay.npz');record=baseline['records'][trial]
 print(f'RECORDED PLAYBACK: {root.name}, {a.variant} {a.object}, seed{a.seed}, trial{trial},10s retention={record["success"]},all18={trial in winners},mode={a.mode}',flush=True)
 if a.variant=='dexzero-active' and a.mode=='retention':print('Recording:10s fixed-object closure,2s released settling,10s active retention. No live actor is running during this replay.',flush=True)
 return data,index,baseline

def snapshot_visuals(sim,e,data,frame,index):
 # Reference original visual meshes into independent render-only world poses.
 # Hiding articulated instances directly can invalidate the Fabric visual cache;
 # these static copies instead use the actual recorded rigid-body transforms.
 from pxr import Usd,UsdGeom,UsdPhysics,Gf
 from scipy.spatial.transform import Rotation
 hand_names={'ability_hand','thumb_metacarp','thumb_mcp',*[f'{f}_{part}' for f in ('index','middle','ring','pinky') for part in ('prox','int_dist')]}
 names=list(data['body_names']);cache=UsdGeom.XformCache();sources=[]
 for kind,root in [('hand','/World/envs/env_0/Robot'),('tool','/World/envs/env_0/Hammer')]:
  base=sim.stage.GetPrimAtPath(root)
  for prim in Usd.PrimRange(base):
   if not (prim.IsInstance() or prim.IsA(UsdGeom.Mesh)):continue
   visible=[x for x in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()) if x.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(x).ComputeVisibility()!='invisible' and UsdGeom.Imageable(x).ComputePurpose()!='guide']
   if not visible:continue
   node=prim;owner=None
   while node.IsValid() and node.GetPath()!=base.GetPath():
    if kind=='hand' and node.GetName() in hand_names:owner=node;break
    if kind=='tool' and node.HasAPI(UsdPhysics.RigidBodyAPI):owner=node;break
    node=node.GetParent()
   if owner is None:continue
   pose=data['body_poses'][frame,index,names.index(owner.GetName())] if kind=='hand' else data['object_poses'][frame,index]
   world=np.eye(4);world[:3,:3]=Rotation.from_quat(pose[3:]).as_matrix();world[:3,3]=pose[:3]
   local=np.asarray(cache.ComputeRelativeTransform(prim,owner)[0]).T
   sources.append((prim,world@local))
 if len(sources)<6:raise RuntimeError('Missing render-only hand/tool geometry')
 UsdGeom.Xform.Define(sim.stage,'/World/RecordedFigure')
 for k,(source,matrix) in enumerate(sources):
  target=sim.stage.DefinePrim(f'/World/RecordedFigure/part_{k:03d}',source.GetTypeName())
  target.GetReferences().AddInternalReference(source.GetPath());target.SetInstanceable(False)
  UsdGeom.Xformable(target).MakeMatrixXform().Set(Gf.Matrix4d(matrix.T.tolist()))
 for root in ('/World/envs/env_0/Robot','/World/envs/env_0/Hammer'):
  UsdGeom.Imageable(sim.stage.GetPrimAtPath(root)).MakeInvisible()
 print('Render-only recorded geometry parts:',len(sources),flush=True)

def execute(sim,selected):
 data,index,baseline=selected
 os.environ['GRASP_CONTROL_PROFILE']=baseline.get('execution_parameters',{}).get('control_profile','firm')
 asset=baseline.get('asset')
 if asset is None:
  asset=next(x for x in json.loads((R/'artifacts/dexgraspnet/assets/manifest.json').read_text()) if x['name']==a.object)
 original=ng.scene_config;ng.scene_config=custom_scene(asset,original,'Recorded '+a.variant,'static')
 try:e=ng.NativeGraspEnv(sim,1,a.seed,scene='tabletop',full_hand_contacts=True)
 finally:ng.scene_config=original
 if a.hide_context:
  from pxr import Usd,UsdGeom
  for path in ('/World/Ground','/World/envs/env_0/Table',*[f'/World/envs/env_0/TableLeg_{i}' for i in range(4)]):
   prim=sim.stage.GetPrimAtPath(path)
   if prim.IsValid():UsdGeom.Imageable(prim).MakeInvisible()
 assert list(data['joint_names'])==e.names
 q=torch.tensor(data['joint_positions'][:,index:index+1],device=e.device,dtype=torch.float32)
 obj=torch.tensor(data['object_poses'][:,index:index+1],device=e.device,dtype=torch.float32);obj[:,:,:3]+=e.scene.env_origins[None]
 zeros=torch.zeros_like(q[0]);vel=torch.zeros((1,6),device=e.device);ids=torch.zeros(1,device=e.device,dtype=torch.long)
 frames=len(q);fps=float(data['fps']);shown=0;loop=-1
 limit=a.frames or (1 if a.screenshot else 0)
 while sim.is_running() and (not limit or shown<limit):
  start=time.monotonic();i=a.snapshot_frame%frames if a.screenshot else shown%frames
  e.robot.write_joint_state_to_sim_index(position=q[i],velocity=zeros,env_ids=ids)
  e.hammer.write_root_pose_to_sim_index(root_pose=obj[i],env_ids=ids)
  e.hammer.write_root_velocity_to_sim_index(root_velocity=vel,env_ids=ids)
  sim.forward();e.scene.update(1e-6)
  if shown==0:
   actual=e.robot.data.body_link_pose_w.torch[0,:,:3].cpu().numpy()-e.scene.env_origins[0].cpu().numpy()
   expected=data['body_poses'][i,index,:,:3]
   assert list(data['body_names'])==e.robot.body_names
   error=float(np.linalg.norm(actual-expected,axis=-1).max())
   print('Recorded vs replay body-position maximum error:',error,'m',flush=True)
   if error>.005:raise RuntimeError('Replay geometry does not align with recorded poses')
   if a.screenshot and a.hide_context:snapshot_visuals(sim,e,data,i,index)
  sim.render()
  if shown//frames!=loop:
   loop=shown//frames;print('Replay loop',loop+1,'— Ctrl+C or close viewport to stop',flush=True)
  shown+=1
  if not a.offscreen:time.sleep(max(0.,1/(fps*a.speed)-(time.monotonic()-start)))
 if a.screenshot:
  import imageio.v2 as imageio
  for _ in range(24):
   sim.render();rgb=sim.visualizers[0].render_rgb_array()
  if rgb.std()<2:raise RuntimeError('RTX capture is blank')
  a.screenshot.parent.mkdir(parents=True,exist_ok=True);imageio.imwrite(a.screenshot,rgb)
  print('Saved screenshot',a.screenshot,'frame',i,'time',i/fps,flush=True)
 print('Replay completed',shown,'frames',flush=True)

def main():
 selected=select();data,index,_=selected;eye=(1.05,-.85,1.05);lookat=(.5,0.,.6)
 if a.closeup:
  from scipy.spatial.transform import Rotation
  i=a.snapshot_frame%len(data['body_poses']);wrist=data['body_poses'][i,index,list(data['body_names']).index('ability_hand')]
  rotation=Rotation.from_quat(wrist[3:]).as_matrix();palm=wrist[:3]+rotation@np.array([0.,.025,.09])
  lookat=.65*data['object_poses'][i,index,:3]+.35*palm;eye=lookat+rotation@np.asarray(a.camera_offset)
 cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=1,visualizer_cfgs=[KitVisualizerCfg(headless=a.offscreen,eye=tuple(eye),lookat=tuple(lookat),window_width=a.width,window_height=a.height,background_color=(.97,.975,.985) if a.hide_context else (.30,.55,.82))])
 with launch_simulation(cfg,a):
  try:execute(su.SimulationContext(cfg),selected)
  except KeyboardInterrupt:print('Replay stopped',flush=True)
  sys.stdout.flush();os._exit(0)
if __name__=='__main__':main()
