"""Audit coupled finger closing against physical shapes and visible-mesh hulls."""
import json
from pathlib import Path

import numpy as np

from robot_collision import RobotCollisionChecker

root = Path(__file__).resolve().parents[1]
state = json.loads((root / 'artifacts/dexgrasp-zero/held-pose-validation.json').read_text())['state']
names = state['simulated_joint_names']
initial = np.array(state['simulated_joint_position_rad'])
physical = RobotCollisionChecker(conservative_visual=False)
visual = RobotCollisionChecker(conservative_visual=True)
results = {}
for finger in ('index', 'middle', 'ring', 'pinky'):
    records = []
    for mcp in np.linspace(.01, 1.739, 175):
        candidate = initial.copy()
        candidate[names.index(finger + '_mcp')] = mcp
        candidate[names.index(finger + '_pip')] = np.clip(.72349796 + 1.05851325 * mcp, .767, 2.609)
        records.append({'mcp_rad': float(mcp), 'pip_rad': float(candidate[names.index(finger + '_pip')]),
                        'physical_shape_collisions': physical.check(names, candidate),
                        'visible_hull_collisions': visual.check(names, candidate)})
    results[finger] = {'first_physical_collision': next((r for r in records if r['physical_shape_collisions']), None),
                       'first_visible_collision': next((r for r in records if r['visible_hull_collisions']), None), 'sweep': records}
destination = root / 'artifacts/dexgrasp-zero/hand-geometry-audit.json'
destination.write_text(json.dumps({'training_run': False, 'linkage': 'manufacturer linear MCP/PIP approximation', 'results': results}, indent=2) + '\n')
for finger, result in results.items():
    print(finger, {key: None if result[key] is None else result[key]['mcp_rad'] for key in ('first_physical_collision', 'first_visible_collision')})
print('Saved', destination)
