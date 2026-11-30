"""Replay actual independently loaded grasp trajectories; no simulator needed."""
import argparse,json,time
from pathlib import Path
import numpy as np,trimesh,viser
from grasp_robustness_protocol import METHODS,conditions
METHODS=dict(METHODS,**{'DexGrasp-Zero':('dexgrasp-zero','benchmark-v1')})
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8089)
p.add_argument('--trial',type=int,help='Original recorded trial; defaults to most load conditions passed')
p.add_argument('--method',choices=list(METHODS),default='GraspIt');p.add_argument('--object',default='hammer')
p.add_argument('--benchmark-root',type=Path,required=True,help='Robustness folder containing object/evaluation.json')
p.add_argument('--condition',choices=[x['name'] for x in conditions()],default='gravity_pz');a=p.parse_args()
assets=json.loads((ROOT/'artifacts/dexgraspnet/assets/manifest.json').read_text());by_name={x['name']:x for x in assets}
server=viser.ViserServer(host='127.0.0.1',port=a.port)
server.gui.add_markdown('# Grasp robustness\n\nRecorded Isaac/PhysX loading tests. Each condition starts fresh.')
method=server.gui.add_dropdown('Method',options=[a.method] if a.benchmark_root else list(METHODS),initial_value=a.method)
obj=server.gui.add_dropdown('Object',options=list(by_name),initial_value=a.object)
trial=server.gui.add_dropdown('Original trial',options=['pending'],initial_value='pending')
condition=server.gui.add_dropdown('Load condition',options=[x['name'] for x in conditions()],initial_value=a.condition)
frame=server.gui.add_slider('Frame',min=0,max=1,step=1,initial_value=0);play=server.gui.add_checkbox('Play',initial_value=True)
summary=server.gui.add_markdown('');details=server.gui.add_markdown('')
show_wrenches=server.gui.add_checkbox('Show external wrench',initial_value=True)
server.gui.add_markdown('Orange: external force. Purple: torque axis. Arrow lengths are scaled for display; numeric values show actual recorded commands.')
server.scene.add_grid('/ground',width=2,height=2,cell_size=.1)
table=trimesh.creation.box(extents=(.70,.85,.04));table.visual.vertex_colors=[110,75,40,255]
server.scene.add_mesh_trimesh('/table',table,position=(.55,-.03,.38));handles={}
for asset in json.loads((ROOT/'artifacts/dexgraspnet/benchmark-v1/hammer/static/viewer/assets.json').read_text()):
    handles[asset['body']]=server.scene.add_frame('/robot/'+asset['body'],show_axes=False)
    server.scene.add_mesh_trimesh('/robot/'+asset['body']+'/mesh',trimesh.load(asset['mesh'],force='mesh'))
tool=server.scene.add_frame('/tool',show_axes=False)
meshes={name:server.scene.add_mesh_trimesh('/tool/'+name,trimesh.load(asset['visual'],force='mesh'),visible=False) for name,asset in by_name.items()}
@server.on_client_connect
def camera(client):client.camera.position=(.95,-.55,.9);client.camera.look_at=(.53,0,.57)
force_arrow=server.scene.add_line_segments('/wrench/force',np.zeros((3,2,3),np.float32),(255,110,30),line_width=5,visible=False)
torque_arrow=server.scene.add_line_segments('/wrench/torque',np.zeros((3,2,3),np.float32),(190,80,255),line_width=4,visible=False)
def arrow_points(start,vector,scale):
 length=float(np.linalg.norm(vector))*scale
 if length<1e-8:return np.zeros((3,2,3),np.float32)
 axis=vector/np.linalg.norm(vector);side=np.cross(axis,[0,0,1] if abs(axis[2])<.9 else [1,0,0]);side/=np.linalg.norm(side);end=start+vector*scale;head=min(.025,max(.008,length*.25))
 return np.asarray([[start,end],[end,end-head*axis+head*.4*side],[end,end-head*axis-head*.4*side]],np.float32)
loaded=None;selected=None;data=None;cli_trial_used=False
print(f'Robustness recordings: http://127.0.0.1:{a.port}',flush=True)
try:
    while True:
        key=(method.value,obj.value)
        if key!=loaded:
            loaded=key;data=None;selected=None;family,_=METHODS[method.value]
            directory=(a.benchmark_root/obj.value) if a.benchmark_root else ROOT/'artifacts/robustness-v1'/family/obj.value;path=directory/'evaluation.json'
            for h in handles.values():h.visible=False
            tool.visible=False;force_arrow.visible=False;torque_arrow.visible=False
            for name,h in meshes.items():h.visible=name==obj.value
            if not path.exists():summary.content='No load recording available. Check aggregate results for zero eligible grasps or pending evaluation.';details.content='';loaded=None
            else:
                report=json.loads(path.read_text())
                if not report['tested_grasps']:summary.content='No prior retained grasps eligible for this robustness screen.';details.content=''
                else:
                    data=dict(np.load(directory/'evaluation-replay.npz',allow_pickle=False));rows=report['records']
                    available_conditions=list(dict.fromkeys(r['condition'] for r in rows));prior_condition=condition.value;condition.options=available_conditions;condition.value=prior_condition if prior_condition in available_conditions else available_conditions[0]
                    candidates=sorted({r['source_trial'] for r in rows});trial.options=[str(x) for x in candidates];best=max(candidates,key=lambda c:sum(r['success'] for r in rows if r['source_trial']==c))
                    if a.trial is not None and key==(a.method,a.object) and not cli_trial_used:
                        if a.trial not in candidates:raise ValueError(f'Requested trial {a.trial} not eligible; available: {candidates}')
                        best=a.trial;cli_trial_used=True
                    trial.value=str(best)
                    survivors=sum(all(r['success'] for r in rows if r['source_trial']==c) for c in candidates)
                    summary.content=f"**{method.value} · {obj.value}: {survivors}/{report['baseline_selected']} passed all{report['conditions']} conditions.**\n\nPreviously retained: {report['baseline_retained']}/{report['baseline_selected']}. Every condition has an independent fresh start.\n\nControl profile: {report['protocol'].get('control_profile','legacy')}. Loads: six gravity directions; full screens also include5N pulls and0.1Nm twists.2s settling +1s ramp +10s load.\n\nGravity direction changes loading on the object. See the control-group note below. This is not tabletop pickup or proof of tool-use readiness."
                    summary.content+=('\n\nSeparate native-policy group: actor/wrist remain active under loads.' if report.get('active_policy') else '\n\nFixed arm and finger targets during load tests.')
                    frame.max=len(data['body_poses'])-1;frame.value=0
                    for h in handles.values():h.visible=True
                    tool.visible=True
        if data is None:time.sleep(.2);continue
        candidate=int(trial.value);env=next(i for i,r in enumerate(rows) if r['source_trial']==candidate and r['condition']==condition.value)
        if selected!=env:frame.value=0;selected=env
        row=rows[env];i=frame.value
        for body,pose in zip(data['body_names'],data['body_poses'][i,env]):
            if str(body) in handles:handles[str(body)].position=pose[:3];handles[str(body)].wxyz=pose[[6,3,4,5]]
        pose=data['object_poses'][i,env];tool.position=pose[:3];tool.wxyz=pose[[6,3,4,5]]
        phase=str(data['stage_names'][int(data['stage'][i,env])]);slip=float(data['relative_slip_m'][i,env]);rotation=float(data['rotation_slip_degrees'][i,env])
        details.content=f"**Trial {candidate} · {condition.value}: {'PASS' if row['success'] else 'FAIL'}**\n\n{i/10:.1f}s · {phase}\n\nRelative slip {slip*1000:.1f}mm / {rotation:.1f}°.\n\nFirst failure: {row['first_failure_seconds']:.2f}s (-1 means no latched slip/clearance failure).\n\nActual external force (N): {np.round(data['external_force'][i,env],3).tolist()}\n\nActual torque (Nm): {np.round(data['external_torque'][i,env],3).tolist()}\n\nExternal load is removed after failure; recovery does not change the result."
        applied_f=data['external_force'][i,env];applied_t=data['external_torque'][i,env];force_arrow.points=arrow_points(pose[:3],applied_f,.025);torque_arrow.points=arrow_points(pose[:3],applied_t,.8);force_arrow.visible=show_wrenches.value and np.linalg.norm(applied_f)>1e-7;torque_arrow.visible=show_wrenches.value and np.linalg.norm(applied_t)>1e-7
        if 'forces' in data:details.content+='\n\nFinger/palm contacts (N): '+', '.join(f'{name} {value:.2f}' for name,value in zip(report['contact_regions'],data['forces'][i,env]))
        if method.value=='GenDexGrasp':details.content+='\n\nOriginal target-map fit failures remain failures; this view shows physical loading only.'
        if play.value:frame.value=(i+1)%len(data['body_poses'])
        time.sleep(.1)
except KeyboardInterrupt:pass
finally:server.stop()
