"""Small separate budget diagnostic; never overwrites the primary benchmark."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from gendexgrasp_psyonic import PsyonicCMapAdam, fit_metrics

ROOT = Path(__file__).resolve().parents[1]
base = ROOT / 'artifacts/gendexgrasp'
out = base / 'budget-diagnostic'
out.mkdir(exist_ok=True)
torch.set_num_threads(2); torch.manual_seed(71); np.random.seed(71)
maps = np.load(base / 'maps-v1/hammer/contact_maps.npz')
reference = np.load(base / 'generation-v1/hammer/all-particles.npz')
goal = torch.tensor(np.c_[maps['points'], maps['normals'], maps['values'][0]], dtype=torch.float32, device='cuda:0')
optimizer = PsyonicCMapAdam('psyonic', num_particles=32, learning_rate=.005, init_rand_scale=.5, device='cuda:0')
optimizer.reset(goal, 'hammer-map0-budget', 'align_dist')
history = []; started = time.monotonic()
for iteration in range(1, 301):
    optimizer.step()
    if iteration in (100, 300):
        with torch.no_grad():
            fit = fit_metrics(optimizer)
            energy = optimizer.compute_energy().detach().cpu().numpy()
            best = int(energy.argmin())
            row = dict(iteration=iteration, min_energy=float(energy[best]),
                       best_energy_particle_mae=float(fit['mae'][best]),
                       best_energy_particle_f1=float(fit['f1'][best]),
                       best_any_particle_mae=float(fit['mae'].min()),
                       best_any_particle_f1=float(fit['f1'].max()),
                       contact_matches=int(fit['match_passed'].sum()),
                       seconds=time.monotonic() - started)
            if iteration == 100:
                difference=float(np.abs(optimizer.q_current.detach().cpu().numpy() - reference['q'][0]).max())
                row['max_parameter_difference_from_primary_map0'] = difference
                row['same_100_step_parameters_as_primary'] = difference < .001
            history.append(row)
            np.savez_compressed(out / f'hammer-map0-{iteration}.npz',
                                q=optimizer.q_current.detach().cpu().numpy(), energy=energy,
                                mae=fit['mae'].cpu().numpy(), f1=fit['f1'].cpu().numpy())
            print(row, flush=True)
report = dict(object='hammer', map_index=0, particles=32, history=history,
              primary_results_overwritten=False, neural_training=False,
              physical_evaluation=False,
              note='Separate 32-particle trajectory; changing the primary batch shape does not reproduce its 100-step parameters. Compare 100 vs300 only within this diagnostic. Not extra benchmark trials; fit alone is not collision feasibility or physical success.')
(out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
