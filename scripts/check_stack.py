"""Report installed versions and verify a CUDA tensor operation."""
import importlib.metadata
import json

import torch
import warp as wp

versions = {
    name: importlib.metadata.version(name)
    for name in ("isaaclab", "isaacsim", "newton", "warp-lang", "torch", "rsl-rl-lib")
}
assert torch.cuda.is_available(), "CUDA is unavailable"
matrix = torch.eye(32, device="cuda")
assert torch.equal(matrix @ matrix, matrix)
wp.init()
assert wp.get_device("cuda:0").is_cuda
print(json.dumps({"versions": versions, "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "cuda_check": "passed"}, indent=2))
