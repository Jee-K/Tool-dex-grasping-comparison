"""Check official right-hand MJCF import and GPU forward kinematics.

This is an asset import check, not a validated coupled hand controller.
The manufacturer's PIP coupling lives in its Python controller, not the MJCF.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import newton
import numpy as np
import warp as wp

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--size", required=True, choices=("large", "small"))
args = parser.parse_args()
project = Path(__file__).resolve().parents[1]
assets = project / "vendor/ability-hand-api/python/ah_simulators/mujoco_xml"
source = assets / "hands" / f"abh_right_{args.size}.xml"
root = ET.parse(source).getroot()
root.find("compiler").set("meshdir", str(assets / "assets"))
wp.init()
builder = newton.ModelBuilder()
builder.add_mjcf(
    ET.tostring(root, encoding="unicode"),
    floating=False,
    visual_classes=("visual_ah",),
    collider_classes=("collisions_ah",),
)
model = builder.finalize(device="cuda:0")
state = model.state()
newton.eval_fk(model, model.joint_q, model.joint_qd, state)
wp.synchronize()
assert model.body_count > 0
assert np.isfinite(state.body_q.numpy()).all()
print(json.dumps({
    "hand": f"PSYONIC right {args.size}", "source": str(source),
    "device": str(model.device), "bodies": model.body_count,
    "joint_dofs": model.joint_dof_count, "shapes": model.shape_count,
    "import_and_forward_kinematics": "passed",
    "coupled_controller_validated": False,
}, indent=2))
