"""Exercise the running UR5e/PSYONIC simulation API, without a learned policy."""
import argparse
import io
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=8090)
parser.add_argument("--output", type=Path, default=Path("artifacts/robot-interface"))
args = parser.parse_args()
base = f"http://127.0.0.1:{args.port}"


def request(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as response:
        return response.read()


def state():
    return json.loads(request("/state"))


def wait_for(predicate, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = state()
            if value.get("ready") and predicate(value):
                return value
        except urllib.error.URLError:
            pass
        time.sleep(0.25)
    raise TimeoutError("Simulation did not reach the required observation")


initial = wait_for(lambda s: s["simulation_step"] >= 120, timeout=180)
schema = json.loads(request("/schema"))
assert len(schema["positions"]) == 12
action = {key: schema[key] for key in ("robot", "action_type", "units", "joint_names", "positions")}
for bad in (
    {**action, "positions": [0.0] * 29},
    {**action, "units": "degrees"},
    {**action, "joint_names": list(reversed(action["joint_names"]))},
    {**action, "positions": [100.0] * 12},
):
    try:
        request("/action", bad)
    except urllib.error.HTTPError as error:
        assert error.code == 400
    else:
        raise AssertionError("Invalid action was accepted")

action["positions"] = list(action["positions"])
action["positions"][5] += 0.08
action["positions"][6:11] = [0.35] * 5
action["positions"][11] = -0.2
request("/action", action)
moved = wait_for(lambda s: s["accepted_action_count"] > initial["accepted_action_count"] and np.max(np.abs(np.array(s["target_position_rad"]) - action["positions"])) < 0.001)
moved = wait_for(lambda s: s["simulation_step"] >= moved["simulation_step"] + 120)
assert moved["joint_position_rad"][6] > initial["joint_position_rad"][6] + 0.15
assert moved["joint_position_rad"][5] > initial["joint_position_rad"][5] + 0.04
assert not moved["learned_policy_connected"]
assert len(moved["contact_forces_world_N"]) == 7
for tool in moved["tools"].values():
    assert 0.14 < tool["pose_world_m_xyzw"][2] < 0.20
assert moved["camera"]["valid_depth_fraction"] > 0.05
assert moved["camera"]["scene_point_count"] > 100
args.output.mkdir(parents=True, exist_ok=True)
rgb = request("/rgb.png")
sensor_bytes = request("/sensors.npz")
arrays = np.load(io.BytesIO(sensor_bytes))
assert arrays["rgb"].shape == (240, 320, 3)
assert arrays["depth_m"].shape == (240, 320)
assert np.isfinite(arrays["scene_pointcloud_world_xyz_rgb"]).all()
(args.output / "rgb.png").write_bytes(rgb)
(args.output / "sensors.npz").write_bytes(sensor_bytes)
request("/reset", {})
reset = wait_for(lambda s: s["simulation_step"] > moved["simulation_step"] + 120 and np.max(np.abs(np.array(s["target_position_rad"]) - schema["positions"])) < 0.001)
assert np.max(np.abs(np.array(reset["joint_position_rad"][:6]) - schema["positions"][:6])) < 0.02
assert reset["joint_position_rad"][6] < 0.1
report = {"passed": True, "training_run": False, "learned_policy_connected": False,
          "checks": ["12-motor contract", "reject incompatible actions", "arm and hand motion", "reset", "tool stability", "seven force sensors", "RGB/depth/point cloud"],
          "schema": schema, "initial": initial, "moved": moved, "reset": reset}
(args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
print("PASS: " + ", ".join(report["checks"]), flush=True)
print(f"Saved observations and report: {args.output}", flush=True)
