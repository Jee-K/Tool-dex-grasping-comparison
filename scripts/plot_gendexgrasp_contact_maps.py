"""Plot fixed latent samples0-3, without selecting visually favorable maps."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1];base=ROOT/'artifacts/gendexgrasp/maps-v1'
names=['hammer','screwdriver','drill','clamp','scissors']
fig=plt.figure(figsize=(12,14),layout='constrained')
for row,name in enumerate(names):
    d=np.load(base/name/'contact_maps.npz');points=d['points']
    for col in range(4):
        ax=fig.add_subplot(5,4,row*4+col+1,projection='3d')
        scatter=ax.scatter(*points.T,c=d['values'][col],cmap='turbo',vmin=0,vmax=1,s=2,depthshade=False)
        ax.set(xlim=(-.13,.13),ylim=(-.13,.13),zlim=(-.13,.13));ax.set_box_aspect((1,1,1));ax.view_init(25,-60)
        ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
        ax.set_title(f'{name} · latent {col}',fontsize=10)
fig.suptitle('Released GenDexGrasp contact maps · fixed samples 0–3\nOfficial sharp_lift preprocessing; original physical scale',fontsize=14)
fig.colorbar(scatter,ax=fig.axes,shrink=.4,label='Requested contact value')
fig.savefig(base/'contact-map-gallery.png',dpi=160)
print(base/'contact-map-gallery.png')
