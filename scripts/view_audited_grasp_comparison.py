"""Browse actual recorded physics for all five methods, with explicit protocol labels."""
import argparse,json,time
from pathlib import Path
import numpy as np,trimesh,viser
ROOT=Path(__file__).resolve().parents[1]
METHODS={'DexGraspNet':('dexgraspnet','benchmark-v1'),'GenDexGrasp':('gendexgrasp','benchmark-v2'),
         'DRO-Grasp':('dro-grasp','benchmark-v1'),'GraspIt':('graspit','benchmark-v1'),'DexGrasp-Zero':('dexgrasp-zero','benchmark-v1')}
p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8088)
p.add_argument('--method',choices=list(METHODS),default='DexGraspNet')
p.add_argument('--grasp-only',action='store_true')
p.add_argument('--maps',type=Path,default=ROOT/'artifacts/gendexgrasp/maps-v1')
p.add_argument('--benchmark-root',type=Path,required=True,help='Recorded benchmark folder containing object/static and object/pickup')
p.add_argument('--object',choices=['hammer','screwdriver','drill','clamp','scissors'],default='hammer');a=p.parse_args()
assets=json.loads((ROOT/'artifacts/dexgraspnet/assets/manifest.json').read_text());by_name={x['name']:x for x in assets}
server=viser.ViserServer(host='127.0.0.1',port=a.port);server.gui.add_markdown('# UR5e + PSYONIC · grasp comparison\n\nRecorded Isaac/PhysX trajectories.')
method=server.gui.add_dropdown('Method',options=[a.method] if a.benchmark_root else list(METHODS),initial_value=a.method)
object_select=server.gui.add_dropdown('Object',options=list(by_name),initial_value=a.object)
protocol=server.gui.add_dropdown('Protocol',options=['Airborne initialized grasp','Tabletop pickup'],initial_value='Airborne initialized grasp')
trial=server.gui.add_dropdown('Trial',options=['pending'],initial_value='pending');frame=server.gui.add_slider('Frame',min=0,max=1,step=1,initial_value=0)
play=server.gui.add_checkbox('Play recording',initial_value=True);show_map=server.gui.add_checkbox('Show requested contact map',initial_value=False,visible=False)
summary=server.gui.add_markdown('');details=server.gui.add_markdown('')
server.scene.add_grid('/ground',width=2,height=2,cell_size=.1);table=trimesh.creation.box(extents=(.70,.85,.04));table.visual.vertex_colors=[110,75,40,255]
server.scene.add_mesh_trimesh('/table',table,position=(.55,-.03,.38));handles={}
for asset in json.loads((ROOT/'artifacts/dexgraspnet/benchmark-v1/hammer/static/viewer/assets.json').read_text()):
    handles[asset['body']]=server.scene.add_frame('/robot/'+asset['body'],show_axes=False)
    server.scene.add_mesh_trimesh('/robot/'+asset['body']+'/mesh',trimesh.load(asset['mesh'],force='mesh'))
tool=server.scene.add_frame('/tool',show_axes=False);meshes={name:server.scene.add_mesh_trimesh('/tool/'+name,trimesh.load(asset['visual'],force='mesh'),visible=False) for name,asset in by_name.items()}
cloud=server.scene.add_point_cloud('/tool/requested_map',points=np.zeros((1,3),np.float32),colors=np.zeros((1,3),np.uint8),point_size=.002,visible=False)
@server.on_client_connect
def camera(client):client.camera.position=(.95,-.55,.9);client.camera.look_at=(.53,0,.57)
loaded=None;data=None;selected=None;previous_method=None;map_data=None
print(f'Five-method recorded results: http://127.0.0.1:{a.port}',flush=True)
try:
    while True:
        name=object_select.value;current=method.value;native=current=='DexGrasp-Zero'
        if current!=previous_method:
            previous_method=current;protocol.options=['Airborne initialized grasp'] if a.grasp_only else ['Native policy pickup · near-object start'] if native else ['Airborne initialized grasp','Tabletop pickup'];protocol.value=protocol.options[0]
        mode='static' if protocol.value.startswith('Airborne') else 'pickup';key=(current,name,mode)
        if key!=loaded:
            loaded=key;data=None;selected=None;tool.visible=False
            for handle in handles.values():handle.visible=False
            for n,mesh in meshes.items():mesh.visible=n==name
            cloud.visible=False;show_map.visible=current=='GenDexGrasp'
            family,run=METHODS[current];directory=(a.benchmark_root/name/mode) if a.benchmark_root else ROOT/'artifacts'/family/run/name/mode;file=directory/'evaluation.json';recording=directory/'evaluation-replay.npz'
            if not file.exists() or not recording.exists():
                summary.content=f'**{current} · {name}: evaluation pending.**';details.content='';loaded=None
            else:
                report=json.loads(file.read_text());data={k:v for k,v in np.load(recording,allow_pickle=False).items()};rows=report['records']
                choices={f"{r['trial']:02d} · {'physical success' if r['success'] else 'physics failure' if r['planned'] else 'rejected'}":r['trial'] for r in rows};trial.options=list(choices)
                successes=[r for r in rows if r['success']];planned=[r for r in rows if r['planned']]
                chosen=max(successes,key=lambda r:sum(x>.5 for x in r['hold_contact_fraction_by_region']))['trial'] if successes else max(planned,key=lambda r:r['lifted_one_second'])['trial'] if planned else 0
                trial.value=next(k for k,v in choices.items() if v==chosen);frame.max=max(1,len(data['body_poses'])-1);frame.value=0;frame.disabled=len(data['body_poses'])<2
                description='Object initialized already grasped in the air; 10-second retention, not acquisition.' if mode=='static' else 'Object starts on the table; shared approach/closure/lift/hold routine.'
                if native:description=('Separate active-policy transfer group:10s fixed-object closure,2s released settling,10s active retention. Object unconstrained during scored retention; wrist/finger actor active. Not native RaiSim reproduction.' if report['protocol']=='native_airborne_retention' else 'Separate frozen-policy transfer group: UR5e/coupling adapters, active actor and lift guidance. Not native RaiSim reproduction.')
                summary.content=f"**{current} · {name}: {report['successes']}/{report['selected_grasps']} physical successes**\n\n{report['planned_trials']} candidates/episodes executable.\n\n{description}\n\nMass {report['assumed_mass_kg']:.2f}kg, friction {report['friction']:.1f}; assumed dynamics."
                if current=='GenDexGrasp':summary.content+=f"\n\nFeasible target-map matches: {report['selected_feasible_contact_matches']}/{report['selected_grasps']}. Matched physical successes: {report['feasible_matched_physical_successes']}. These use our declared diagnostic thresholds."
                if current=='DRO-Grasp':summary.content+='\n\nAbility adaptation trained on a small non-tool dataset; see comparison report for counts and held-out split.'
                mapfile=a.maps/name/'contact_maps.npz';map_data=dict(np.load(mapfile)) if current=='GenDexGrasp' else None
                tool.visible=True
                for handle in handles.values():handle.visible=True
        if data is None:time.sleep(.2);continue
        env=choices.get(trial.value,0);row=report['records'][env]
        if selected!=env:
            frame.value=0;selected=env
            if map_data is not None:
                v=map_data['values'][row['map_index']];cloud.points=map_data['points'];cloud.colors=(255*np.stack((v,np.full_like(v,.15),1-v),-1)).astype(np.uint8)
        i=min(frame.value,len(data['body_poses'])-1)
        for body,pose in zip(data['body_names'],data['body_poses'][i,env]):
            if str(body) in handles:handles[str(body)].position=pose[:3];handles[str(body)].wxyz=pose[[6,3,4,5]]
        pose=data['object_poses'][i,env];tool.position=pose[:3];tool.wxyz=pose[[6,3,4,5]];cloud.visible=show_map.value and map_data is not None
        phase=str(data['stage_names'][int(data['stage'][i,env])]);details.content=f"**Trial {env}: {'physical success' if row['success'] else 'failure'}**\n\n{i/float(data['fps']):.1f}s · {phase}\n\nPlanning: {row['planning_failure'] or 'passed'}\n\nOne selected example does not replace the aggregate result."
        if current=='GenDexGrasp':details.content+=f"\n\nTarget fit: MAE {row['contact_map_mae']:.3f}, F1 {row['contact_map_f1']:.3f}; {'PASS' if row['contact_map_match_feasible'] else 'FAIL'} (declared diagnostic)."
        if 'forces' in data:details.content+='\n\nContacts (N): '+', '.join(f'{n} {f:.2f}' for n,f in zip(report['contact_regions'],data['forces'][i,env]))
        if play.value and len(data['body_poses'])>1:frame.value=(i+1)%len(data['body_poses'])
        time.sleep(1/float(data['fps']))
except KeyboardInterrupt:pass
finally:server.stop()
