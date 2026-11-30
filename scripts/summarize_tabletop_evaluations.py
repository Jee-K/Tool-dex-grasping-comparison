"""Compare completed evaluations and measured replay outcomes without simulation."""
import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('evaluations', nargs='+', type=Path)
p.add_argument('--output', required=True, type=Path)
args = p.parse_args()
rows = []
for directory in args.evaluations:
    report = json.loads((directory / 'evaluation.json').read_text())
    count = report['completed_episodes']
    rate = report['retained_grasp_success_rate']
    row = dict(directory=str(directory), seed=report['seed'], episodes=count,
               successes=report.get('successful_episodes', round(count * rate)),
               success_rate=rate, checkpoint=report['initialization_checkpoint'],
               episode_seconds=report['task_configuration']['episode_length_s'])
    replay = directory / 'evaluation-replay.npz'
    if replay.exists():
        with np.load(replay, allow_pickle=False) as data:
            if 'success_flags' in data:
                length = int(data['episode_length_steps']) // 4
                peaks, successes, final_errors, final_speeds, final_contacts = [], [], [], [], []
                for start in range(0, len(data['heights']) - length + 1, length):
                    end = start + length
                    peaks.extend(data['heights'][start:end].max(axis=0).tolist())
                    successes.extend(data['success_flags'][start:end].any(axis=0).tolist())
                    final_errors.extend(np.linalg.norm(data['goals'][end-1] - data['object_poses'][end-1, :, :3], axis=-1).tolist())
                    final_speeds.extend(np.linalg.norm(data['linear_velocities'][end-1], axis=-1).tolist())
                    final_contacts.extend((data['contact_forces'][end-1] > .05).all(axis=-1).tolist())
                peaks, successes = np.asarray(peaks), np.asarray(successes)
                row['replay_diagnostics'] = dict(
                    sampled_episodes=len(peaks),
                    ever_rose_8cm=int((peaks >= .08).sum()),
                    never_rose_8cm=int((peaks < .08).sum()),
                    rose_8cm_without_recorded_success=int(((peaks >= .08) & ~successes).sum()),
                    recorded_successes=int(successes.sum()),
                    median_final_goal_error_m=float(np.median(final_errors)),
                    final_contact_fraction=float(np.mean(final_contacts)),
                    median_final_speed_m_s=float(np.median(final_speeds)),
                    note='Replay is sampled at 15 Hz; authoritative success counts come from the 60 Hz runtime evaluation.')
    rows.append(row)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps({'evaluations': rows}, indent=2) + '\n')
for row in rows:
    print(f"{row['directory']}: {row['successes']}/{row['episodes']} ({100*row['success_rate']:.2f}%), seed={row['seed']}")
