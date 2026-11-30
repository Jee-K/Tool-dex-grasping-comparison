"""Load released DexGrasp-Zero Ability weights and test inference, without simulation control."""
from pathlib import Path
import hashlib
import json
import sys
import types

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor/DexGrasp-Zero"
package = types.ModuleType("dexgrasp_zero")
package.__path__ = [str(SOURCE)]
sys.modules["dexgrasp_zero"] = package
from dexgrasp_zero.helper.constants import get_data_dict, HandType
from dexgrasp_zero.helper.urdf_parser import URDFGraphParser
from dexgrasp_zero.helper.graph_data_builder import GraphDataBuilder
from dexgrasp_zero.algo.ppo.model_factory import build_model_from_config

torch.set_num_threads(4)
data = get_data_dict(TRAIN_ABILITY=True)
parser = URDFGraphParser()
parser.parse_urdf(str(SOURCE / "rsc/ability_hand/ability_hand_right_envusing.urdf"), HandType.ABILITY.value)
cfg = yaml.safe_load((SOURCE / "model/multi_hand/model_gnn_cfg_L10_v4.yaml").read_text())
builder = GraphDataBuilder(parser, data, 16, version=cfg["version"])
model = build_model_from_config(cfg, builder, data_dict=data).eval()
path = SOURCE / "model/multi_hand/full_2700_r.pt"
checkpoint = torch.load(path, map_location="cpu", weights_only=True)
print("Checkpoint keys:", list(checkpoint), flush=True)
model.load_state_dict(checkpoint["actor_architecture_state_dict"], strict=True)
model = model.cuda()
obs = torch.zeros((1, 184), device="cuda")
with torch.inference_mode():
    action = model(obs, HandType.ABILITY.value)
assert action.shape == (1, 16) and torch.isfinite(action).all()
report = {"checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
          "strict_weights_loaded": True, "input_shape": list(obs.shape), "output_shape": list(action.shape),
          "finite_output": True, "synthetic_probe_action": action.cpu().tolist(),
          "connected_to_robot": False, "training_run": False}
out = ROOT / "artifacts/dexgrasp-zero"
out.mkdir(parents=True, exist_ok=True)
(out / "inference-probe.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
