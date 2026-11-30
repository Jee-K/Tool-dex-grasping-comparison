"""Inference-only loader for the released DexGrasp-Zero Ability actor."""
from pathlib import Path
import sys
import types

import torch
import yaml

SOURCE = Path(__file__).resolve().parents[1] / "vendor/DexGrasp-Zero"
WEIGHTS = SOURCE / "model/multi_hand/full_2700_r.pt"


def load_actor(device):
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
    actor = build_model_from_config(cfg, builder, data_dict=data)
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    actor.load_state_dict(checkpoint["actor_architecture_state_dict"], strict=True)
    # Upstream eval feeds raw concatenated observations; its observe() does not
    # call the normalization helper, despite loading mean/variance CSV files.
    return actor.to(device).eval(), HandType.ABILITY.value
