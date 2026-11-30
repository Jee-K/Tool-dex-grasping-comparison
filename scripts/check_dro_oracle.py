"""Exact ground-truth distances must reconstruct known feasible coupled grasps."""
import json
from pathlib import Path
import numpy as np,torch,trimesh
from dro_psyonic import AbilityDRO,multilateration,compute_link_pose,ROOT
from dro_reconstruction import reconstruct
torch.set_num_threads(2);torch.manual_seed(71);np.random.seed(71)
out=ROOT/'artifacts/experiment-audit-v1/dro-oracle';out.mkdir(parents=True,exist_ok=True)
labels=np.load(ROOT/'artifacts/dro-grasp/training-v1/training-labels.npz')
hand=AbilityDRO('cpu');q=torch.tensor(labels['q'],dtype=torch.float32)
assets={a['name']:a for a in json.loads((ROOT/'artifacts/dro-grasp/general-assets/manifest.json').read_text())}
obj=torch.tensor(np.stack([trimesh.sample.sample_surface(trimesh.load(assets[str(n)]['visual'],force='mesh'),512,seed=71+i)[0] for i,n in enumerate(labels['objects'])]),dtype=torch.float32)
with torch.no_grad():
    actual=hand.cloud(q);distance=torch.cdist(actual,obj);target=multilateration(distance,obj)
    transforms,rigid=compute_link_pose(hand.links_pc,target,is_train=False)
    initial=hand.initial(n=len(q));report={}
    for name,root in [('original_random_root',None),('predicted_palm_root',transforms['ability_hand'])]:
        pose,energy,trace=reconstruct(hand,initial,rigid,root)
        error=(hand.cloud(pose)-actual).square().mean((1,2)).sqrt().cpu().numpy()
        report[name]=dict(rmse_m=error.tolist(),maximum_rmse_m=float(error.max()),recovered_below_1mm=int((error<.001).sum()),total=len(q),trace=trace)
    report.update(multilateration_max_point_error_m=float((target-actual).norm(dim=-1).max()),
                  per_link_projection_max_point_error_m=float((rigid-actual).norm(dim=-1).max()),
                  passed=report['predicted_palm_root']['recovered_below_1mm']==len(q))
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
