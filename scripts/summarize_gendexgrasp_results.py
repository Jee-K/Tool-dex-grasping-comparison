"""Audit the completed shared benchmark and preserve an honest method comparison."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=ROOT/'artifacts/gendexgrasp/benchmark-v2');p.add_argument('--generation',type=Path,default=ROOT/'artifacts/gendexgrasp/generation-v2');a=p.parse_args()
BASE = a.base.resolve()
if BASE==(ROOT/'artifacts/gendexgrasp/benchmark-v1').resolve():raise ValueError('Historical v1 artifacts are preserved; choose another output')
OLD = ROOT / 'artifacts/dexgraspnet/benchmark-v1'
GEN = a.generation.resolve()
MAPS = ROOT / 'artifacts/gendexgrasp/maps-v1'


def read(path):
    return json.loads(path.read_text())


def distribution(values):
    values = np.asarray(values)
    return dict(min=float(values.min()), median=float(np.median(values)), max=float(values.max()))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


rows, details, audits = [], [], []
assets = read(ROOT / 'artifacts/dexgraspnet/assets/manifest.json')
for asset in assets:
    name = asset['name']
    g = np.load(GEN / name / 'grasps.npz')
    particles = np.load(GEN / name / 'all-particles.npz')
    maps = np.load(MAPS / name / 'contact_maps.npz')
    generation = read(GEN / name / 'generation.json')
    n = len(g['energy'])
    assert n == 32 and particles['q'].shape == (32, 32, 15)
    assert np.isfinite(particles['q']).all() and np.isfinite(particles['energy']).all()
    assert (particles['q'][..., 9:14] >= -1e-6).all() and (particles['q'][..., 9:14] <= 1.400001).all()
    assert (particles['q'][..., 14] >= -2.090001).all() and (particles['q'][..., 14] <= 1e-6).all()
    assert (g['motors'][:, :5] >= -1e-6).all() and (g['motors'][:, :5] <= 1.400001).all()
    assert (g['motors'][:, 5] >= -2.090001).all() and (g['motors'][:, 5] <= 1e-6).all()
    active = g['target_has_high_contacts']
    selected_match = active & (g['contact_map_mae'] <= .10) & (g['contact_map_f1'] >= .5)
    assert np.array_equal(selected_match, g['contact_map_match_passed'])
    assert np.array_equal(selected_match & g['hand_geometry_feasible'], g['contact_map_match_feasible'])
    sensitivity = []
    for threshold in (.10, .15, .20):
        selected = active & (g['contact_map_mae'] <= threshold) & (g['contact_map_f1'] >= .5)
        raw = active[:, None] & (particles['fit_mae'] <= threshold) & (particles['fit_f1'] >= .5)
        sensitivity.append(dict(mae_max=threshold, f1_min=.5,
                                 selected_matched=int(selected.sum()),
                                 selected_feasible_matched=int((selected & g['hand_geometry_feasible']).sum()),
                                 maps_with_any_feasible_match=int((raw & particles['feasible']).any(1).sum())))
    row = dict(object=name, selected=n, raw_particles=int(particles['energy'].size),
               hand_feasible=int(g['hand_geometry_feasible'].sum()),
               table_clear=int((g['table_clearance'] >= -.0005).sum()),
               selected_map_matches=int(selected_match.sum()),
               selected_feasible_map_matches=int(g['contact_map_match_feasible'].sum()),
               maps_with_any_feasible_match=int((particles['matched'] & particles['feasible']).any(1).sum()),
               selected_at_flexion_cap=int((g['motors'][:, :5] >= 1.39999).any(1).sum()),
               empty_contact_targets=int((~active).sum()),
               saturated_contact_targets=int((maps['values'] >= .99999).all(1).sum()))
    detail = dict(object=name, selected_mae=distribution(g['contact_map_mae']),
                  selected_f1=distribution(g['contact_map_f1']), threshold_sensitivity=sensitivity,
                  optimizer_seconds=generation['seconds'],
                  failed_match_interpretation='Failed local fit in 100 Adam steps; not proof of mathematical unreachability',
                  retained_airborne_candidates=[])
    for protocol in ('static', 'pickup'):
        r = read(BASE / name / protocol / 'evaluation.json')
        old = read(OLD / name / protocol / 'evaluation.json')
        assert len(r['records']) == r['selected_grasps'] == n
        assert r['successes'] == sum(x['success'] for x in r['records'])
        assert r['planned_trials'] == sum(x['planned'] for x in r['records'])
        for field in ('assumed_mass_kg', 'friction', 'closure_preload_rad', 'hold_seconds',
                      'lift_distance_m', 'initial_airborne_offset_m', 'seed', 'contact_regions',
                      'initially_airborne', 'end_to_end_pickup'):
            assert r[field] == old[field], (name, protocol, field)
        assert r['asset'] == old['asset'] == asset
        task = read(BASE / name / protocol / 'task-spec.json')
        old_task = read(OLD / name / protocol / 'task-spec.json')
        assert {k: v for k, v in task.items() if k != 'controller'} == {
            k: v for k, v in old_task.items() if k != 'controller'}
        unchanged_sources = {}
        for source in ('native_grasp_task.py', 'dexgraspnet_planning.py', 'ur5_kinematics.py'):
            current_path = BASE / name / protocol / 'sources' / source
            old_path = OLD / name / protocol / 'sources' / source
            if current_path.exists() and old_path.exists():
                assert sha(current_path) == sha(old_path), source
                unchanged_sources[source] = sha(current_path)
        assert sha(BASE / name / protocol / 'ur5e_ability.xml') == sha(OLD / name / protocol / 'ur5e_ability.xml')
        for record in r['records']:
            i = record['grasp_index']
            for key in ('contact_map_match_passed', 'contact_map_match_feasible', 'hand_geometry_feasible'):
                assert bool(record[key]) == bool(g[key][i])
            if record['success']:
                assert record['planned'] and record['hold_frames'] >= 599
                assert record['contact_frames'] >= 540 and record['final_stable_frames'] >= 60
                assert record['max_slip_m'] <= .010001 and record['max_rotation_slip_degrees'] <= 15.0001
                if protocol == 'static':
                    detail['retained_airborne_candidates'].append(dict(
                        trial=record['trial'], grasp_index=i, map_index=record['map_index'],
                        table_clearance_mm=float(g['table_clearance'][i] * 1000),
                        mae=record['contact_map_mae'], f1=record['contact_map_f1'],
                        map_match=record['contact_map_match_feasible'],
                        hold_contact_fraction_by_region=record['hold_contact_fraction_by_region']))
        matched = sum(x['success'] and x['contact_map_match_feasible'] for x in r['records'])
        assert matched == r['feasible_matched_physical_successes']
        row.update({protocol + '_successes': r['successes'], protocol + '_planned': r['planned_trials'],
                    protocol + '_matched_successes': matched,
                    'dexgraspnet_' + protocol + '_successes': old['successes'],
                    'dexgraspnet_' + protocol + '_planned': old['planned_trials']})
        detail[protocol + '_failures'] = dict(collections.Counter(
            x['planning_failure'] if not x['planned'] else ('physical_failure' if not x['success'] else 'success')
            for x in r['records']))
        audits.append(dict(object=name, protocol=protocol, selected=n, planned=r['planned_trials'],
                           successes=r['successes'], shared_protocol_checked=True,
                           unchanged_source_sha256=unchanged_sources,
                           max_imported_fk_position_error_m=r['imported_fk_validation']['max_link_position_error_m']))
    rows.append(row)
    details.append(detail)

result = dict(method='Frozen GenDexGrasp SqrtFullRobots + constrained PSYONIC adapter',
              neural_training=False, rows=rows,
              map_fit_criterion=dict(mae_max=.10, high_contact_threshold=.5, f1_min=.5,
                                     nonempty_target=True, official_success_criterion=False),
              interpretation='Physical retention and contact-map fit are separate outcomes',
              limitations=[
                  '100-step local fitting failures do not prove contact-map unreachability',
                  'Ability is absent from training hands; hammer/drill object-family overlap exists',
                  'Different optimization budgets and table objectives: pipeline comparison, not a causal prior ablation',
                  'Ground-truth geometry/pose, assumed masses/friction, uncalibrated hand dynamics',
                  'Shared conservative flexion cap 1.4rad; XML ranges allow finger MCP 1.74rad and thumb MCP 1.91rad',
                  'Airborne final-grasp retention is not tabletop pickup or functional tool use'])
(BASE / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
(BASE / 'failure-analysis.json').write_text(json.dumps(details, indent=2) + '\n')
(BASE / 'protocol-audit.json').write_text(json.dumps(audits, indent=2) + '\n')
with (BASE / 'comparison.csv').open('w') as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
lines = ['GenDexGrasp vs preserved DexGraspNet: UR5e + right-large PSYONIC', '',
         'Frozen released SqrtFullRobots weights; no neural training or PPO.',
         'Same five physical-scale tools and common physics/robot/control protocols.',
         '32 selected candidates/tool. Rejections remain in every denominator.', '',
         'Object       DGN air/32  GenDex air/32  DGN pickup/32  GenDex pickup/32  GenDex fit+air/32']
for row in rows:
    lines.append(f"{row['object']:12s} {row['dexgraspnet_static_successes']:2d}          "
                 f"{row['static_successes']:2d}             {row['dexgraspnet_pickup_successes']:2d}             "
                 f"{row['pickup_successes']:2d}                {row['static_matched_successes']:2d}")
lines += ['', 'All-selected totals (160 candidates/method):',
          f"  Airborne retention: DexGraspNet {sum(r['dexgraspnet_static_successes'] for r in rows)}/160; "
          f"GenDexGrasp {sum(r['static_successes'] for r in rows)}/160.",
          f"  Tabletop pickup: DexGraspNet {sum(r['dexgraspnet_pickup_successes'] for r in rows)}/160; "
          f"GenDexGrasp {sum(r['pickup_successes'] for r in rows)}/160.",
          f"  GenDex selected feasible map matches: {sum(r['selected_feasible_map_matches'] for r in rows)}/160.",
          f"  Maps with any feasible match among 32 particles: {sum(r['maps_with_any_feasible_match'] for r in rows)}/160.", '',
          'Map fit is a separate, declared diagnostic: MAE<=.10 and F1>=.5 for a',
          'nonempty target at contact threshold .5. It is not an official success',
          'criterion. Physical successes do not turn failed fits into matched maps.',
          'See failure-analysis.json for MAE/F1 distributions and threshold sensitivity.', '',
          'Airborne tests initialize the final grasp 15cm above the table: gravity on,',
          'uniform closing preload, 2s settling then 10s hold. Tabletop pickup uses',
          'the same collision-checked generic approach, closure, 12cm lift and hold.',
          'No online learned regrasp or functional tool-use controller was added.', '',
          'Generation: 32 maps x 32 starts x 100 Adam steps/tool, lr .005. The released',
          'contact loss and gradients were verified; hard operational motor limits and',
          'coupled PIP FK are enforced. Feasible selection retains failed cases.',
          'DexGraspNet used 32 starts x 6000 updates/tool and a soft table penalty.',
          'GenDex has no table loss. Budgets differ; this compares adapted pipelines,',
          'not a causal ablation isolating the learned contact prior.', '',
          'Training-family overlap: hammer and YCB power drill; exact mesh identity',
          'unverified. Ability is absent from the documented training hands.',
          'Scissors maps saturate everywhere; empty-contact maps also remain visible.',
          'Failed local fits do not prove that a map is mathematically unreachable.', '',
          'Shared operational limits cap all five flexion commands at 1.4rad. The',
          'manufacturer XML allows finger MCP 1.74rad and thumb MCP 1.91rad. This',
          'cap is inherited from the existing environment and used',
          'by BOTH methods; no claim about full hardware-range reachability follows.', '',
          'Retained-candidate table clearance and contact regions are recorded in',
          'failure-analysis.json. Air holds are not demonstrated acquisitions.', '',
          'Protocol and success-record audit: protocol-audit.json.',
          'Reproduction/adaptation details: GENDEXGRASP.txt.',
          'Recorded-physics viewer (start manually): ./view-gendexgrasp.sh']
diagnostic = ROOT / 'artifacts/gendexgrasp/budget-diagnostic/report.json'
if diagnostic.exists() and GEN.name=='generation-v1':
    budget = read(diagnostic)
    start, end = budget['history']
    lines += ['', 'Separate numerical-budget diagnostic (one hammer map, 32 particles):',
              f"  Its own 100->300-step trajectory: best-energy MAE {start['best_energy_particle_mae']:.4f}"
              f"->{end['best_energy_particle_mae']:.4f}; strict map matches "
              f"{start['contact_matches']}->{end['contact_matches']}.",
              '  Primary batch trajectory not reproduced; primary results unchanged.',
              '  No extra physical trials; this does not prove longer fitting cannot help.']
(BASE / 'RESULTS.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
