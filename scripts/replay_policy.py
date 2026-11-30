"""View a recorded released-policy rollout without launching a simulator."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import viser
from viser.extras import ViserUrdf

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("recording", type=Path)
parser.add_argument("--port", type=int, default=8081)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
source = root / "vendor/simtoolreal"
sys.path.insert(0, str(source))
from dextoolbench.objects import NAME_TO_OBJECT

data = np.load(args.recording, allow_pickle=False)
object_name = str(data["object_name"])
frames = len(data["joint_positions"])
server = viser.ViserServer(host="127.0.0.1", port=args.port)
server.gui.add_markdown(
    f"# Released SimToolReal policy replay\n"
    f"**Robot:** KUKA iiwa + left SHARPA\n\n"
    f"**Tool/task:** {object_name} / {str(data['task_name'])}\n\n"
    "Recorded inference; no training. Green mesh is the goal pose."
)
slider = server.gui.add_slider("Frame", min=0, max=frames - 1, step=1, initial_value=0)
playing = server.gui.add_checkbox("Play", initial_value=True)
status = server.gui.add_markdown("")
server.scene.add_grid("/ground", width=2, height=2, cell_size=0.1)
server.scene.add_frame("/robot", position=(0, 0.8, 0), show_axes=False)
robot = ViserUrdf(
    server, source / "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf",
    root_node_name="/robot",
)
server.scene.add_frame("/table", position=(0, 0, 0.38), show_axes=False)
ViserUrdf(server, source / "assets/urdf/table_narrow.urdf", root_node_name="/table")
object_frame = server.scene.add_frame("/object", show_axes=False)
ViserUrdf(server, NAME_TO_OBJECT[object_name].urdf_path, root_node_name="/object")
goal_frame = server.scene.add_frame("/goal", show_axes=False)
ViserUrdf(server, NAME_TO_OBJECT[object_name].urdf_path, root_node_name="/goal", mesh_color_override=(0, 255, 0))

@server.on_client_connect
def camera(client: viser.ClientHandle):
    client.camera.position = (0.5, -1.3, 1.0)
    client.camera.look_at = (0, 0.35, 0.55)

print(f"Replay: http://127.0.0.1:{args.port} ({frames} frames)", flush=True)
try:
    while True:
        index = slider.value
        robot.update_cfg(data["joint_positions"][index])
        for handle, key in ((object_frame, "object_poses"), (goal_frame, "goal_poses")):
            pose = data[key][index]
            handle.position = pose[:3]
            handle.wxyz = pose[[6, 3, 4, 5]]
        status.content = f"Episode {int(data['episodes'][index]) + 1}, step {int(data['steps'][index])}"
        time.sleep(1.0 / float(data["fps"]))
        if playing.value:
            slider.value = (index + 1) % frames
except KeyboardInterrupt:
    pass
finally:
    server.stop()
