"""Check joint-order independence, command rejection, rate limiting, and linkage targets."""
import torch
from robot_interface import ACTION_NAMES, COUPLINGS, JointCommandAdapter

names = list(ACTION_NAMES) + list(COUPLINGS)
names = list(reversed(names))  # Deliberately different from physics-engine joint ordering.
limits = torch.tensor([[[-2.0, 2.0] for _ in names]])
initial = torch.zeros((1, len(names)))
for pip in COUPLINGS:
    i = names.index(pip)
    limits[:, i] = torch.tensor([0.766, 2.61])
    initial[:, i] = 0.77
adapter = JointCommandAdapter(names, limits, initial)
payload = adapter.schema()
payload['positions'] = [0.2] * 12
adapter.accept(payload)
target = adapter.step(0.01)
assert abs(target[0, names.index('shoulder_pan_joint')].item() - 0.0035) < 1e-6
assert abs(target[0, names.index('index_mcp')].item() - 0.01) < 1e-6
for _ in range(100):
    target = adapter.step(0.01)
for pip, mcp in COUPLINGS.items():
    assert abs(target[0, names.index(pip)].item() - (0.72349796 + 1.05851325 * 0.2)) < 1e-5
assert torch.allclose(target[:, adapter.indices], torch.full((1, 12), 0.2))
for changed in (
    {'positions': [0.0] * 29}, {'positions': [float('nan')] * 12},
    {'robot': 'kuka_sharpa'}, {'units': 'degrees'},
    {'joint_names': list(reversed(ACTION_NAMES))}, {'positions': [100.0] * 12},
):
    invalid = payload | changed
    try:
        adapter.validate(invalid)
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError(f'Invalid command accepted: {changed.keys()}')
adapter.reset()
assert torch.equal(adapter.last_target, initial)
print('PASS: named joint mapping, rate limits, linkage targets, reset, and six invalid action contracts')
