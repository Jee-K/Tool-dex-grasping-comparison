"""View exported UR5e/right PSYONIC recorded physics; no simulation control."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import trimesh
import viser

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/native-grasp'
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8083)
p.add_argument('--base',type=Path,default=BASE)
p.add_argument('--frame',type=int,default=0,help='Initial recorded frame for inspection.')
p.add_argument('--play',action='store_true',help='Play the recording automatically.')
args=p.parse_args();BASE=args.base.resolve()
server=viser.ViserServer(host='127.0.0.1',port=args.port)
header=server.gui.add_markdown('# UR5e + right PSYONIC Ability\n\nRecorded physics. No camera input to the policy.')
slider=server.gui.add_slider('Frame',min=0,max=1,step=1,initial_value=0)
play=server.gui.add_checkbox('Play recording',initial_value=args.play)
status=server.gui.add_markdown('Loading')
server.scene.add_grid('/ground',width=2,height=2,cell_size=.1)
handles={}
for a in json.loads((BASE/'viewer/assets.json').read_text()):
    handles[a['body']]=server.scene.add_frame('/robot/'+a['body'],show_axes=False)
    mesh=trimesh.load(a['mesh'],force='mesh')
    server.scene.add_mesh_trimesh('/robot/'+a['body']+'/mesh',mesh)
spec=json.loads((BASE/'task-spec.json').read_text());pos=np.array(spec['tool_position_m'])
tool=server.scene.add_frame('/hammer',show_axes=False)
server.scene.add_mesh_trimesh('/hammer/mesh',trimesh.load(spec.get('object_visual_mesh',ROOT/'vendor/simtoolreal/assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer.obj'),force='mesh'))
if spec.get('scene')=='tabletop':
    mesh=trimesh.creation.box(extents=spec['table_size_m']);mesh.visual.vertex_colors=[110,75,40,255]
    center=np.array(spec['table_center_m']);server.scene.add_mesh_trimesh('/table/top',mesh,position=center)
    for i,(dx,dy) in enumerate(((-.31,-.385),(-.31,.385),(.31,-.385),(.31,.385))):
        mesh=trimesh.creation.box(extents=(.04,.04,.36));mesh.visual.vertex_colors=[55,60,65,255]
        server.scene.add_mesh_trimesh('/table/leg_'+str(i),mesh,position=(center[0]+dx,center[1]+dy,.18))
else:
    for name,offset,size in [('head',[0,.12,-.1145],[.07,.035,.2]),('tail',[0,-.045,-.1095],[.025,.014,.2])]:
        mesh=trimesh.creation.box(extents=size);mesh.visual.vertex_colors=[100,75,45,255]
        server.scene.add_mesh_trimesh('/fixture/'+name,mesh,position=pos+offset)
goal=server.scene.add_icosphere('/goal',radius=.01,color=(40,190,70))
goal_head=server.scene.add_icosphere('/goal_head',radius=.008,color=(50,110,240))
@server.on_client_connect
def camera(client):
    client.camera.position=(1.15,-1.2,1.05);client.camera.look_at=(.35,0,.4)
mtime=None;data=None
print(f'UR5e/Ability recorded viewer: http://127.0.0.1:{args.port}',flush=True)
try:
    while True:
        path=BASE/'viewer/replay.npz'
        if path.stat().st_mtime!=mtime:
            if data is not None:data.close()
            data=np.load(path,allow_pickle=False);mtime=path.stat().st_mtime
            slider.max=len(data['body_poses'])-1;slider.value=max(0,min(args.frame,slider.max))
            header.content='# UR5e + right PSYONIC Ability\n\n'+str(data['label'])+'\n\nNo camera input. Hardware parameters remain approximate.'
        i=slider.value
        for name,pose in zip(data['body_names'],data['body_poses'][i]):
            if str(name) in handles:
                handles[str(name)].position=pose[:3];handles[str(name)].wxyz=pose[[6,3,4,5]]
        pose=data['object_poses'][i];tool.position=pose[:3];tool.wxyz=pose[[6,3,4,5]]
        goal.visible='goals' in data
        if 'goals' in data:goal.position=data['goals'][i]
        goal_head.visible='goal_quaternions' in data and 'goals' in data
        if goal_head.visible:
            q=data['goal_quaternions'][i];v=np.array([.12,0.,0.])
            t=2*np.cross(q[:3],v);goal_head.position=data['goals'][i]+v+q[3]*t+np.cross(q[:3],t)
        status.content=f'Frame {i}/{slider.max} · tool z {pose[2]:.3f} m\n\nRecorded trajectory, not a live controller.'
        if 'forces' in data:
            values=data['forces'][i]
            status.content+='\n\nHammer contact forces (N): '+', '.join(f'{name} {float(force):.2f}' for name,force in zip(('thumb','index','middle','ring','pinky','palm'),values))
        if 'stage' in data:
            names=data['stage_names'] if 'stage_names' in data else ('pickup','upright','swing','loaded hold')
            status.content+='\n\nStage: '+str(names[int(data['stage'][i])])
        if 'external_force' in data:
            status.content+=f'\n\nApplied test force: {np.linalg.norm(data["external_force"][i]):.2f} N'
        if 'external_torque' in data:
            status.content+=f' · torque: {np.linalg.norm(data["external_torque"][i]):.3f} Nm'
        if 'recovery_mode' in data and int(data['recovery_mode'][i]):
            status.content+=' · recovery: '+('policy','raise/open','return home')[int(data['recovery_mode'][i])]
        if 'tracking_angle_error' in data:
            status.content+=f' · orientation error {np.rad2deg(data["tracking_angle_error"][i]):.1f}°'
        if play.value:slider.value=(i+1)%(slider.max+1)
        time.sleep(1/float(data['fps']))
except KeyboardInterrupt:pass
finally:server.stop()
