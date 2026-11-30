"""Write the completed benchmark's denominators, failure stages and observations."""
import collections,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];base=ROOT/'artifacts/dexgraspnet/benchmark-v1'
summary=json.loads((base/'summary.json').read_text());analysis=[]
lines=['DexGraspNet / right-large PSYONIC / UR5e: completed five-tool baseline','',
       '32 optimized candidates per tool; 6000 gradient/annealing updates. No neural training.',
       'All-selected rates include geometry, IK and motion-planning rejections.',
       'Airborne diagnostic initializes the final grasp; it does not demonstrate pickup.','',
       'Object       Air hold successes   Air trials run   Pickup hold successes   Pickup trials run']
for row in summary['rows']:
    tool=row['object'];static=json.loads((base/tool/'static/evaluation.json').read_text());pickup=json.loads((base/tool/'pickup/evaluation.json').read_text())
    grasps=np.load(ROOT/'artifacts/dexgraspnet/generation-v2'/tool/'grasps.npz')
    plans=json.loads((base/tool/'pickup/plans.json').read_text())
    reasons=collections.Counter(x.get('reason','planned') for x in plans)
    retained=[]
    for r in static['records']:
        if r['success']:
            retained.append(dict(trial=r['trial'],grasp_index=r['grasp_index'],
                nominal_table_clearance_mm=1000*float(grasps['table_clearance'][r['grasp_index']]),
                hold_contact_fraction_by_region=r['hold_contact_fraction_by_region'],
                mean_hold_force_n_by_region=r['mean_hold_force_n_by_region']))
    analysis.append(dict(object=tool,pickup_rejections=dict(reasons),retained_airborne_candidates=retained))
    lines.append(f"{tool:12s} {static['successes']:2d}/{static['selected_grasps']:<14d} {static['planned_trials']:2d}/{static['selected_grasps']:<12d} {pickup['successes']:2d}/{pickup['selected_grasps']:<19d} {pickup['planned_trials']:2d}/{pickup['selected_grasps']}")
lines+=['','Observations:',
        '- Eight candidates retained a tool for10s after initialization in the grasp.',
        '- All eight retained candidates require roughly9-20mm of hand clearance below',
        '  the nominal table surface when the corresponding object is lying on it.',
        '- Only four of160 pickup candidates passed geometric/arm/path checks. All',
        '  four executed the pickup routine; none achieved a sustained8cm lift.',
        '- The drill had no final candidate that passed geometry/arm feasibility;',
        '  drill retention was not tested dynamically from an accepted grasp.',
        '- None passed all configured strict geometric proxy thresholds at these',
        '  defaults. Actual physics retention is reported independently.',
        '- A retained hammer candidate (trial14, generated grasp10) maintained',
        '  thumb/index/middle/ring/pinky contact. Palm contact was absent; this is',
        '  a multi-finger reference, not validated functional hammer use.',
        '- Actual wrist tracking at lift onset was approximately1.6-4.0mm and',
        '  0.08-0.52deg for the four executed pickups. The import/FK checks passed.',
        '',
        'Interpretation:',
        'The adapted generic optimizer can produce mechanically stable in-hand',
        'configurations. Stock soft table penalties and generic approach/closure',
        'did not yield successful flat-table acquisition in this small benchmark.',
        'The stable in-hand candidates may be useful references for the existing',
        'pickup-then-regrasp project, which first lifts the handle off the table.',
        'They do not establish a power grasp, trigger access or tool-use capability.',
        '',
        'Limits: five rigid assets, assumed masses/box inertias/friction, uncalibrated',
        'hand actuation, convex approximations and ground-truth object poses. This',
        'is a PSYONIC adaptation, not the official ShadowHand dataset success rate.',
        'The official energy and annealing source files were left unchanged; the',
        'hand/geometry/initialization/execution adapters are local implementations.',
        '',
        'Recorded-physics browser: http://127.0.0.1:8086',
        'Choose Object, Protocol and Trial. Selected successes are labelled.',
        'See DEXGRASPNET.txt for setup, assumptions and reproduction commands.']
(base/'failure-analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
(base/'RESULTS.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
