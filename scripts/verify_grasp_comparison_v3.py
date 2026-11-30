"""Check the scored v3 matrix and report valid partial progress or missing evidence."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from grasp_robustness_protocol import conditions

PROJECT = Path(__file__).resolve().parents[1]
METHODS = {'dgn-free':'DexGraspNet','graspit-auto':'GraspIt','gendex-stock':'GenDexGrasp',
           'dexfuncgrasp':'DexFuncGrasp','dexzero-active':'DexGrasp-Zero'}
VERSION = 'contact90-pose-window100ms-v3'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_file(base, active, method, seed, tool, load):
    path = base / 'evaluation.json'
    data = json.loads(path.read_text())
    assert data['object'] == tool and data['method'] == method and data['seed'] == seed
    assert data['initially_airborne'] and not data['end_to_end_pickup']
    assert data['protocol'] == ('native_airborne_retention' if active else 'static')
    assert data['retention_criterion_version'] == VERSION
    spec = data['execution_parameters']
    assert spec['control_profile'] == 'calibrated' and spec['hand_motor_effort_limit_nm'] == {'fingers':.75,'thumb_mcp':.7,'thumb_cmc':.7}
    records = data['records']
    assert len(records) == data['selected_grasps'] == 32
    assert {r['trial'] for r in records} == set(range(32)) and len({r['grasp_index'] for r in records}) == 32
    assert data['successes'] == sum(r['success'] for r in records)
    assert data['planned_trials'] == sum(r['planned'] for r in records)
    for r in records:
        if r['success']:
            assert r['planned'] and r['clearance_passed'] and r['final_stable_frames'] >= 60
    with np.load(base / 'evaluation-replay.npz') as replay:
        for k in ['object_poses','body_poses','forces','joint_positions']:
            v = replay[k]
            assert v.shape[1] == 32 and np.isfinite(v).all()
    held = {r['trial']:r for r in records if r['success']}
    if not held:
        return 0
    lr = json.loads((load / 'evaluation.json').read_text())
    assert lr['baseline_report_sha256'] == digest(path) and lr['tested_grasps'] == len(held)
    assert not lr['smoke'] and lr['wrench_calibration']['passed'] and lr['active_policy'] == active
    assert lr['conditions'] == 18 and lr['protocol']['criterion_version'] == VERSION and lr['protocol']['control_profile'] == 'calibrated'
    expected = {(t,c['name']) for t in held for c in conditions()}
    rows = lr['records']
    assert {(x['source_trial'],x['condition']) for x in rows} == expected and len(rows) == len(expected)
    with np.load(load / 'evaluation-replay.npz') as replay:
        force, torque = replay['external_force'], replay['external_torque']
        assert np.isfinite(force).all() and np.isfinite(torque).all()
        assert list(replay['conditions']) == [x['condition'] for x in rows]
        assert list(replay['source_trials']) == [x['source_trial'] for x in rows]
        for i,x in enumerate(rows):
            assert x['grasp_index'] == held[x['source_trial']]['grasp_index']
            if x['success']:
                assert x['settled'] and x['hold_frames'] == 600 and x['contact_frames'] >= 540 and x['final_stable_frames'] >= 60
                assert x['maximum_slip_m'] <= .010001 and x['maximum_rotation_slip_degrees'] <= 15.001
                at_force = np.linalg.norm(force[:, i] - x['peak_force_n'], axis=-1) < .0001
                at_torque = np.linalg.norm(torque[:, i] - x['peak_torque_nm'], axis=-1) < .0001
                assert (at_force & at_torque).sum() >= 95
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true')
    a = parser.parse_args()
    o = a.output
    protocol = json.loads((o/'protocol.json').read_text())
    manifest = json.loads((o/'candidates/manifest.json').read_text())
    missing, corrupt = [], []
    complete = load_trials = 0
    assert digest(Path(protocol['tool_manifest'])) == protocol['tool_manifest_sha256']
    assert json.loads((o/'controls/calibrated-profile-readback.json').read_text())['passed']
    for variant, method in METHODS.items():
        for tool in protocol['tools']:
            if variant != 'dexzero-active':
                staged = o/'candidates'/variant/tool/'grasps.npz'
                if staged.exists():
                    info = manifest[variant]['tools'][tool]
                    assert digest(staged) == info['sha256'] == digest(Path(info['source']))
                else:
                    missing.append(f'candidates/{variant}/{tool}')
            for seed in protocol['physics_reset_seeds']:
                loc = Path(variant)/str(seed)/tool
                try:
                    load_trials += check_file(o/'physics'/loc/'static', variant == 'dexzero-active', method, seed, tool, o/'loads'/loc)
                    complete += 1
                except FileNotFoundError as e:
                    missing.append(str(e.filename))
                except (AssertionError,KeyError,ValueError) as e:
                    import traceback
                    corrupt.append(dict(case=str(loc),error=traceback.format_exc()))
    result = dict(complete_cases=complete, expected_cases=len(METHODS)*len(protocol['tools'])*len(protocol['physics_reset_seeds']),
                  load_trials=load_trials, missing=missing, invalid=corrupt, passed=not missing and not corrupt,
                  scope='Physics data integrity only; native reproduction and tool-function interpretation require separate qualification.')
    tmp=o/'verification.pending.json'
    tmp.write_text(json.dumps(result, indent=2)); tmp.replace(o/'verification.json')
    print(complete, 'verified cases;', load_trials, 'load trials;', len(missing),'missing;', len(corrupt),'invalid')
    if corrupt or (missing and not a.allow_partial):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
