"""Inspect recorded KUKA/right-PSYONIC physics from the retargeting experiment."""
import argparse
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import viser
from viser.extras import ViserUrdf

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--report',type=Path,default=ROOT/'artifacts/simtoolreal-psyonic/retargeted-hammer/report.json')
parser.add_argument('--port',type=int,default=8082)
args=parser.parse_args()
fallback=ROOT/'artifacts/simtoolreal-psyonic/static-check/report.json'
data=json.loads((args.report if args.report.exists() else fallback).read_text())
server=viser.ViserServer(host='127.0.0.1',port=args.port)
server.gui.add_markdown('# KUKA iiwa14 + RIGHT PSYONIC Ability\n\nFrozen SimToolReal hand-retargeting experiment.\n\n**Recorded Isaac Sim physics**, not a live controller. No training or camera input.\n\nGreen hammer is the requested tool pose.')
slider=server.gui.add_slider('Frame',min=0,max=max(1,len(data['rollout'])-1),step=1,initial_value=0)
play=server.gui.add_checkbox('Play recording',initial_value=False)
status=server.gui.add_markdown('Starting pose inspection')
server.scene.add_grid('/ground',width=2,height=2,cell_size=.1)
server.scene.add_frame('/robot',position=(0,.8,0),show_axes=False)
# Render every measured physics DOF, including actual follower-joint deflection.
# This copy is for visualization only; physics uses software follower targets.
asset=ROOT/'artifacts/simtoolreal-psyonic/kuka_psyonic_right_large.urdf'
tree=ET.parse(asset)
for joint in tree.getroot().findall('joint'):
    mimic=joint.find('mimic')
    if mimic is not None:joint.remove(mimic)
visual=asset.with_name('visualization_only.urdf');tree.write(visual)
robot=ViserUrdf(server,visual,root_node_name='/robot')
indices=[data['physical_joint_names'].index(name) for name in robot.get_actuated_joint_names()]
server.scene.add_frame('/table',position=(0,0,.38),show_axes=False)
ViserUrdf(server,ROOT/'vendor/simtoolreal/assets/urdf/table_narrow.urdf',root_node_name='/table')
obj=server.scene.add_frame('/object',show_axes=False)
goal=server.scene.add_frame('/goal',show_axes=False)
tool=ROOT/'vendor/simtoolreal/assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer.urdf'
ViserUrdf(server,tool,root_node_name='/object')
ViserUrdf(server,tool,root_node_name='/goal',mesh_color_override=(0,255,0))

@server.on_client_connect
def camera(client):
    client.camera.position=(.65,-1.3,1.1)
    client.camera.look_at=(0.,.3,.6)

loaded=args.report if args.report.exists() else fallback
mtime=(str(loaded),loaded.stat().st_mtime)
print(f'Retargeting viewer: http://127.0.0.1:{args.port}',flush=True)
try:
    while True:
        current=args.report if args.report.exists() else fallback
        stamp=(str(current),current.stat().st_mtime)
        if stamp!=mtime:
            try:
                fresh=json.loads(current.read_text())
                if fresh['rollout']:
                    data=fresh;mtime=stamp
                    slider.max=max(1,len(data['rollout'])-1);slider.value=0
            except json.JSONDecodeError:pass
        index=min(slider.value,len(data['rollout'])-1)
        state=data['rollout'][index]
        robot.update_cfg(np.array(state['physical_joint_position_rad'])[indices])
        for handle,key in ((obj,'object_pose_world_xyzw'),(goal,'goal_pose_world_xyzw')):
            pose=np.array(state[key]);handle.position=pose[:3];handle.wxyz=pose[[6,3,4,5]]
        status.content=f"Recorded step {state['step']} · goal {state['goal_index']}/{data['total_goals']}\n\nTip projection RMS: {1000*state['forward_tip_rms_m']:.1f} mm\n\nGrasp success has not been validated."
        if play.value:slider.value=(index+1)%len(data['rollout'])
        time.sleep(1/30)
except KeyboardInterrupt:pass
finally:server.stop()
