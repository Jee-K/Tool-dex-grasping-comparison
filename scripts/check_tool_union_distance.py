"""Independent convex-union containment audit of the replacement object SDF."""
import json
from pathlib import Path
import numpy as np,torch,trimesh
from dexgraspnet_geometry import ConvexUnionDistance
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/experiment-audit-v1';torch.set_num_threads(2)
rows=[];rng=np.random.default_rng(71)
for asset in json.loads((ROOT/'artifacts/dexgraspnet/assets/manifest.json').read_text()):
    mesh=trimesh.load(asset['collision'],force='mesh');lo,hi=mesh.bounds;points=rng.uniform(lo-.005,hi+.005,(10000,3))
    inside=np.zeros(len(points),dtype=bool);margin=np.full(len(points),np.inf)
    for file in asset['collision_parts']:
        part=trimesh.load(file,force='mesh').convex_hull
        normals=part.face_normals;centers=part.triangles_center
        halfspaces=(points@normals.T-(centers*normals).sum(-1)).max(1)
        inside|=halfspaces<0;margin=np.minimum(margin,abs(halfspaces))
    field=ConvexUnionDistance([trimesh.load(f,force='mesh') for f in asset['collision_parts']],'cpu');distance=field.distance(torch.tensor(points,dtype=torch.float32)).detach().numpy()
    valid=(margin>.0002)&(abs(distance)>.0002);mismatch=(distance>0)!=inside
    row=dict(object=asset['name'],points=len(points),away_from_boundary=int(valid.sum()),
        sign_mismatches=int((valid&mismatch).sum()),inside_points=int((valid&inside).sum()),
        fraction_mismatched=float((valid&mismatch).sum()/valid.sum()),mesh_watertight=mesh.is_watertight,
        mismatch_examples=points[valid&mismatch][:10].tolist())
    rows.append(row);print(row,flush=True)
(OUT/'tool-sdf-audit-fixed.json').write_text(json.dumps(rows,indent=2)+'\n')
