"""Use all legal non-tool planner proposals; physical robustness is the label gate."""
import json,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];A=R/'artifacts/experiment-audit-v1';S=A/'general-quality128-mu08';O=A/'general-legal128-mu08';O.mkdir(exist_ok=True)
assets=json.loads((R/'artifacts/dro-grasp/general-assets/manifest.json').read_text());assert not {'hammer','drill','clamp','screwdriver','scissors'}&{x['name'] for x in assets}
for asset in assets:
 name=asset['name'];src=S/name;out=O/name;out.mkdir(exist_ok=True)
 while not (src/'generation.json').exists():time.sleep(5)
 raw=json.loads((src/'raw-results.json').read_text());data=dict(np.load(src/'grasps.npz'));data['synthesis_valid']=np.array([r['synthesis_valid'] and not r.get('quality_exit_code',0) for r in raw]);data['strict_geometric_valid']=data['synthesis_valid']&(data['maximum_penetration']<=.002)&(data['table_clearance']>=-.0005)
 np.savez_compressed(out/'grasps.npz',**data)
 report=json.loads((src/'generation.json').read_text());report.update(require_positive_epsilon=False,planner_valid_candidates=int(data['synthesis_valid'].sum()),strict_geometric_candidates=int(data['strict_geometric_valid'].sum()),source_generation=str(src),teacher_proposal_policy='All legal native planner outputs, including nonpositive epsilon; analytical epsilon is recorded but not label admission. Labels require shared-physics retention AND six gravity directions AND measured-posture fit. No physical gate relaxed.',not_a_benchmark_variant=True)
 (out/'generation.json').write_text(json.dumps(report,indent=2))
(O/'status.json').write_text(json.dumps(dict(state='complete',objects=12,starts=128,tools_excluded=True,declared_before_new_teacher_physics=True)))
