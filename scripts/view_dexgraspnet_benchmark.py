"""Interactive, honestly labelled recorded-physics browser for the five-tool benchmark."""
import argparse,json,time
from pathlib import Path
import numpy as np,trimesh,viser
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=ROOT/'artifacts/dexgraspnet/benchmark-v1')
p.add_argument('--port',type=int,default=8086)
p.add_argument('--method',choices=('DexGraspNet','GenDexGrasp'),default='DexGraspNet')
p.add_argument('--maps',type=Path,default=ROOT/'artifacts/gendexgrasp/maps-v1');a=p.parse_args()
assets=json.loads((ROOT/'artifacts/dexgraspnet/assets/manifest.json').read_text());by_name={x['name']:x for x in assets}
server=viser.ViserServer(host='127.0.0.1',port=a.port)
description='Grasp optimization; no learned pickup policy.' if a.method=='DexGraspNet' else 'Frozen learned contact maps + offline hand-pose fitting; no online policy.'
server.gui.add_markdown(f'# {a.method} · UR5e + PSYONIC\n\nRecorded Isaac/PhysX experiments. '+description)
object_select=server.gui.add_dropdown('Object',options=list(by_name),initial_value='hammer')
protocol=server.gui.add_dropdown('Protocol',options=['Airborne final-grasp diagnostic','Tabletop pickup'],initial_value='Airborne final-grasp diagnostic')
trial=server.gui.add_dropdown('Trial',options=['loading'],initial_value='loading')
slider=server.gui.add_slider('Frame',min=0,max=1,step=1,initial_value=0)
play=server.gui.add_checkbox('Play recording',initial_value=True)
show_map=server.gui.add_checkbox('Show requested contact map',initial_value=False,visible=a.method=='GenDexGrasp')
summary=server.gui.add_markdown('Loading results');status=server.gui.add_markdown('')
server.scene.add_grid('/ground',width=2,height=2,cell_size=.1)
mesh=trimesh.creation.box(extents=(.70,.85,.04));mesh.visual.vertex_colors=[110,75,40,255]
server.scene.add_mesh_trimesh('/table',mesh,position=(.55,-.03,.38))
handles={}
common=a.results/'hammer/static/viewer/assets.json'
if not common.exists():common=ROOT/'artifacts/dexgraspnet/benchmark-v1/hammer/static/viewer/assets.json'
for asset in json.loads(common.read_text()):
    handles[asset['body']]=server.scene.add_frame('/robot/'+asset['body'],show_axes=False)
    server.scene.add_mesh_trimesh('/robot/'+asset['body']+'/mesh',trimesh.load(asset['mesh'],force='mesh'))
tool=server.scene.add_frame('/tool',show_axes=False);tool_meshes={}
target_cloud=server.scene.add_point_cloud('/tool/requested_contacts',points=np.zeros((1,3),dtype=np.float32),colors=np.zeros((1,3),dtype=np.uint8),point_size=.002,visible=False)
for name,asset in by_name.items():
    tool_meshes[name]=server.scene.add_mesh_trimesh('/tool/'+name,trimesh.load(asset['visual'],force='mesh'),visible=name=='hammer')
@server.on_client_connect
def camera(client):
    client.camera.position=(.95,-.55,.9);client.camera.look_at=(.53,0,.57)
loaded=None;data=None;report=None;trial_map={};selection=None;map_data=None
print(f'{a.method} recorded results: http://127.0.0.1:{a.port}',flush=True)
try:
    while True:
        name=object_select.value;mode='static' if protocol.value.startswith('Airborne') else 'pickup'
        key=(name,mode);directory=a.results/name/mode
        if key!=loaded:
            loaded=key;selection=None
            for n,handle in tool_meshes.items():handle.visible=n==name
            file=directory/'evaluation.json';recording=directory/'evaluation-replay.npz'
            if not file.exists() or not recording.exists():
                summary.content='This evaluation is still pending.';data=None;loaded=None
            else:
                report=json.loads(file.read_text())
                map_file=a.maps/name/'contact_maps.npz'
                if a.method=='GenDexGrasp' and map_file.exists():
                    with np.load(map_file) as d:map_data={k:d[k] for k in ('points','values')}
                else:map_data=None
                with np.load(recording,allow_pickle=False) as values:data={k:values[k] for k in values.files}
                rows=report['records'];trial_map={f"{r['trial']:02d} · {'success' if r['success'] else ('physics failure' if r['planned'] else 'planning rejected')}":r['trial'] for r in rows}
                choices=list(trial_map);trial.options=choices
                successes=[r for r in rows if r['success']]
                if successes:
                    chosen=max(successes,key=lambda r:sum(x>.5 for x in r.get('hold_contact_fraction_by_region',[])))['trial']
                else:
                    planned=[r for r in rows if r['planned']]
                    chosen=max(planned,key=lambda r:(r['lifted_one_second'],-r['max_slip_m']))['trial'] if planned else 0
                trial.value=next(k for k,v in trial_map.items() if v==chosen)
                slider.max=len(data['body_poses'])-1;slider.value=0
                description='Object starts already held in the air; this measures final-grasp retention.' if mode=='static' else 'Object starts on the table; transit, approach, closure, lift and hold are executed.'
                summary.content=f"**{name} · {report['successes']}/{report['selected_grasps']} physical successes**\n\n{report['planned_trials']} candidates passed planning.\n\n{description}\n\nAssumed mass {report['assumed_mass_kg']:.2f} kg, friction {report['friction']:.1f}; uncalibrated dynamics."
                if a.method=='GenDexGrasp':summary.content+=f"\n\nFeasible contact-map matches: {report['selected_feasible_contact_matches']}/{report['selected_grasps']}. Matched physical successes: {report['feasible_matched_physical_successes']}."
        if data is None:time.sleep(.2);continue
        env=trial_map.get(trial.value,0)
        if selection!=env:
            slider.value=0;selection=env
            if map_data is not None:
                values=map_data['values'][report['records'][env]['map_index']]
                target_cloud.points=map_data['points'];target_cloud.colors=(255*np.stack((values,np.full_like(values,.15),1-values),-1)).astype(np.uint8)
        i=slider.value;row=report['records'][env]
        for name,pose in zip(data['body_names'],data['body_poses'][i,env]):
            if str(name) in handles:handles[str(name)].position=pose[:3];handles[str(name)].wxyz=pose[[6,3,4,5]]
        pose=data['object_poses'][i,env];tool.position=pose[:3];tool.wxyz=pose[[6,3,4,5]]
        stage=str(data['stage_names'][int(data['stage'][i,env])])
        status.content=f"**Selected trial {env}: {'success' if row['success'] else 'failure'}**\n\nTime {i/float(data['fps']):.1f} s · {stage}\n\nPlanning: {row['planning_failure'] or 'passed'}\n\nA selected example is not an aggregate success rate."
        target_cloud.visible=show_map.value and map_data is not None
        if a.method=='GenDexGrasp':
            status.content+=f"\n\nMap {row['map_index']}: MAE {row['contact_map_mae']:.3f}, F1 {row['contact_map_f1']:.3f}.\n\nContact-map match: {'PASS' if row['contact_map_match_passed'] else 'FAIL'} (diagnostic thresholds)."
        if 'forces' in data:
            status.content+='\n\nTool contact forces (N): '+', '.join(f'{n} {x:.2f}' for n,x in zip(report['contact_regions'],data['forces'][i,env]))
        if play.value:slider.value=(i+1)%(slider.max+1)
        time.sleep(1/float(data['fps']))
except KeyboardInterrupt:pass
finally:server.stop()
