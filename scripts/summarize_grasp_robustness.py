"""Separate directional survival, wrench survival and prior retention counts."""
import collections,csv,hashlib,json
from pathlib import Path
from grasp_robustness_protocol import METHODS,PROTOCOL,conditions
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/robustness-v1';assets=json.loads((ROOT/'artifacts/dexgraspnet/assets/manifest.json').read_text())
rows=[];missing=[];checks=[];examples=[];failure_phases=collections.Counter()
for method,(family,run) in METHODS.items():
    for asset in assets:
        name=asset['name'];p=OUT/family/name/'evaluation.json'
        if not p.exists():missing.append(str(p));continue
        r=json.loads(p.read_text());assert r['smoke'] is False and r['baseline_selected']==32
        assert r['protocol']==PROTOCOL and r['asset']==asset and r['conditions']==18
        assert hashlib.sha256(Path(r['baseline_report']).read_bytes()).hexdigest()==r['baseline_report_sha256']
        assert len(r['records'])==r['tested_grasps']*18==r['baseline_retained']*18
        if r['tested_grasps']:assert r['wrench_calibration']['passed']
        by_trial=collections.defaultdict(list)
        for record in r['records']:
            by_trial[record['source_trial']].append(record)
            if not record['success']:
                phase='restore/settle' if not record['settled'] else 'ramp' if 0<=record['first_failure_seconds']<3 else 'peak hold' if record['first_failure_seconds']>=3 else 'contact/final stability'
                failure_phases[(method,phase)]+=1
            if record['success']:
                assert record['settled'] and record['hold_frames']==600 and record['contact_frames']>=540 and record['final_stable_frames']>=60
                assert record['maximum_slip_m']<=.010001 and record['maximum_rotation_slip_degrees']<=15.0001
        for trial,records in by_trial.items():
            assert {x['condition'] for x in records}=={x['name'] for x in conditions()}
            examples.append(dict(method=method,object=name,source_trial=trial,passed=sum(x['success'] for x in records),conditions=18,
                failures=[x['condition'] for x in records if not x['success']]))
        row=dict(method=method,object=name,selected=32,prior_retained=r['baseline_retained'],
            control_pass=sum(x['success'] and x['condition']=='gravity_nz' for x in r['records']),
            all_conditions_pass=sum(all(x['success'] for x in records) for records in by_trial.values()))
        for group in ('gravity','pull','twist'):
            row[group+'_all_six_pass']=sum(all(x['success'] for x in records if x['group']==group) for records in by_trial.values())
        rows.append(row);checks.append(dict(method=method,object=name,passed=True,physics_cases=len(r['records'])))
totals=[]
for method in METHODS:
    selected=[x for x in rows if x['method']==method]
    if len(selected)==5:totals.append(dict(method=method,**{k:sum(x[k] for x in selected) for k in selected[0] if k not in ('method','object')}))
original_pickups={}
for method,(family,run) in list(METHODS.items())+[('DexGrasp-Zero',('dexgrasp-zero','benchmark-v1'))]:
    selected=0;successes=0
    for asset in assets:
        d=json.loads((ROOT/'artifacts'/family/run/asset['name']/'pickup/evaluation.json').read_text())
        selected+=d['selected_grasps'];successes+=d['successes']
    assert selected==160 and successes==0
    original_pickups[method]=dict(selected=selected,successes=successes)
report=dict(state='complete' if not missing else 'partial',rows=rows,totals=totals,missing=missing,protocol=PROTOCOL,
    original_pickup_results=original_pickups,
    native_policy=dict(method='DexGrasp-Zero',prior_pickups=0,selected=160,tested_grasps=0,result='No acquired grasps eligible; robustness unmeasured'),
    interpretation='Post-filter of original retained grasps. All-selected denominator160; conditional denominator prior_retained. No new synthesis/training.')
(OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n');(OUT/'audit.json').write_text(json.dumps(checks,indent=2)+'\n')
(OUT/'candidate-results.json').write_text(json.dumps(examples,indent=2)+'\n')
(OUT/'failure-phase-counts.json').write_text(json.dumps([dict(method=m,phase=p,count=n) for (m,p),n in failure_phases.items()],indent=2)+'\n')
with (OUT/'comparison.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['method']);writer.writeheader();writer.writerows(rows)
lines=['Robustness reevaluation: UR5e + right-large PSYONIC',f"State: {report['state']}",'',
    'Fresh final retained state for each of18 independent tests. Fixed original PD targets.',
    'Six tool-gravity directions; six5N pulls; six0.1Nm twists. World-frame COM loads.',
    '2s settle +1s ramp +10s peak. <=1cm/15deg slip, contact>=90%, table clear, stable final1s.',
    'Tool-only gravity equivalence keeps robot still; this is not physical wrist rotation.',
    'Force is removed after a latched failure; no recovery credit or teleportation.','',
    'Method       Prior holds  Down-g control  Six gravity  Six pulls  Six twists  All18/160']
for x in totals:lines.append(f"{x['method']:12s} {x['prior_retained']:11d} {x['control_pass']:14d} {x['gravity_all_six_pass']:12d} {x['pull_all_six_pass']:10d} {x['twist_all_six_pass']:11d} {x['all_conditions_pass']:10d}")
lines+=['','Per-tool results:']
for x in rows:lines.append(json.dumps(x))
lines+=['','DexGrasp-Zero:0/160 prior pickups; no acquired grasps eligible for this robustness screen.',
    'DRO: no prior airborne holds; robustness unmeasured on acquired/retained grasps.',
    'GenDex failed target-map fits remain failed matches regardless of physical survival.',
    'This finite screen is not proof of force closure or usable hammer/drill operation.',
    'Original pickup results remain0/160 for every method. Baselines are preserved.']
(OUT/'RESULTS.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
