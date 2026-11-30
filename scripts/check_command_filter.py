"""Regression: finger collisions must not freeze an otherwise valid arm command."""
import json
from pathlib import Path

import torch

from filter_robot_commands import filter_commands
from robot_interface import ACTION_NAMES, COUPLINGS, JointCommandAdapter
from robot_collision import RobotCollisionChecker

# Constraint fixture also tests that two individually valid motors cannot
# introduce a collision together when their commands are combined.
names = list(reversed(list(ACTION_NAMES) + list(COUPLINGS)))
initial = torch.zeros(1, 16)
limits = torch.tensor([[[-3., 3.] for _ in names]])
for pip in COUPLINGS:
    initial[0, names.index(pip)] = 0.77
    limits[0, names.index(pip)] = torch.tensor([0.766, 2.61])
adapter = JointCommandAdapter(names, limits, initial)


class Constraints:
    def check(self, joint_names, values):
        q = dict(zip(joint_names, values))
        if q['middle_mcp'] > 0.005:
            return [{'bodies': ['ability_hand', 'middle_int_dist']}]
        if q['ring_mcp'] + q['pinky_mcp'] > 0.015:
            return [{'bodies': ['ring_int_dist', 'pinky_int_dist']}]
        return []


request = adapter.requested.clone()
request[0, 0] = 0.003
request[0, 6:10] = 0.01
filtered, report = filter_commands(adapter, Constraints(), request, 0.01)
assert abs(float(filtered[0, 0]) - 0.003) < 1e-6
assert filtered[0, 7] == 0 and filtered[0, 6] > 0
assert not Constraints().check(names, adapter.preview(filtered, 0.01)[0].tolist())
assert {x['group'] for x in report['rejected_groups']} == {'middle_mcp', 'pinky_mcp'}
before = adapter.last_target.clone()
expected = adapter.preview(filtered, 0.01)
assert torch.equal(adapter.last_target, before), 'Preview changed controller state'
adapter.requested = filtered
assert torch.equal(adapter.step(0.01), expected), 'Checked and applied targets differ'

# Reproduce the real palm/middle-finger collision using the saved previous run.
root = Path(__file__).resolve().parents[1]
state = json.loads((root / 'artifacts/dexgrasp-zero/native-validation-before-command-filter-fix.json').read_text())['final_state']
names = state['simulated_joint_names']
initial = torch.tensor([state['simulated_joint_position_rad']], dtype=torch.float32)
limits = torch.tensor([[[-6.283, 6.283] for _ in names]])
for name in ACTION_NAMES[6:]:
    limits[0, names.index(name)] = torch.tensor([-2.09, 0.] if name == 'thumb_cmc' else [0., 1.91 if name == 'thumb_mcp' else 1.74])
for pip in COUPLINGS:
    limits[0, names.index(pip)] = torch.tensor([0.766, 2.61])
adapter = JointCommandAdapter(names, limits, initial)
checker = RobotCollisionChecker()
held = adapter.preview(adapter.requested, .01)
assert not checker.check(names, held[0].numpy()), 'Saved starting target is no longer clear'
adapter.last_target = held
request = held[:, adapter.indices].clone()
request[0, 0] += 0.001
request[0, 7] = 1.739
assert checker.check(names, adapter.preview(request, .01)[0].numpy()), 'Real regression did not reproduce the blocked request'
filtered, report = filter_commands(adapter, checker, request, .01)
assert float(filtered[0, 0]) != float(held[0, adapter.indices[0]]), 'Valid arm motion was frozen'
assert any(x['group'] == 'middle_mcp' for x in report['rejected_groups'])
assert not checker.check(names, adapter.preview(filtered, .01)[0].numpy())
print('PASS: real finger/palm regression preserves arm motion; coupled group combinations checked; preview equals application')
