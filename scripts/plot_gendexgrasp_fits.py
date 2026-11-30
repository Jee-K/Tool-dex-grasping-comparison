"""Show fixed map 0 for every object, including poor fits without cherry-picking."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
base = ROOT / 'artifacts/gendexgrasp'
p=argparse.ArgumentParser();p.add_argument('--generation',type=Path,default=base/'generation-v2');p.add_argument('--output',type=Path,default=base/'benchmark-v2/contact-fit-gallery.png');a=p.parse_args()
fig = plt.figure(figsize=(9, 15), layout='constrained')
for row, name in enumerate(('hammer', 'screwdriver', 'drill', 'clamp', 'scissors')):
    maps = np.load(base / 'maps-v1' / name / 'contact_maps.npz')
    grasps = np.load(a.generation / name / 'grasps.npz')
    index = int(np.flatnonzero(grasps['map_index'] == 0)[0])
    points = maps['points']
    for col, (title, values) in enumerate((('Requested', maps['values'][0]),
                                          ('Fitted', grasps['predicted_contact'][index]))):
        ax = fig.add_subplot(5, 2, row * 2 + col + 1, projection='3d')
        scatter = ax.scatter(*points.T, c=values, cmap='turbo', vmin=0, vmax=1, s=3, depthshade=False)
        bound = max(float(np.abs(points).max()) * 1.05, .04)
        ax.set(xlim=(-bound, bound), ylim=(-bound, bound), zlim=(-bound, bound))
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(25, -60)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        label = f'{name} · {title}'
        if col:
            label += f"\nMAE {grasps['contact_map_mae'][index]:.3f}, F1 {grasps['contact_map_f1'][index]:.3f}"
        ax.set_title(label, fontsize=11)
fig.suptitle('GenDexGrasp contact-map matching · fixed latent sample 0\nRequested and fitted contact are separate from physical success', fontsize=14)
fig.colorbar(scatter, ax=fig.axes, shrink=.3, label='Contact value')
a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output, dpi=160)
print(a.output)
