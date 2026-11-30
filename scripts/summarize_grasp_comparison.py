"""Audit common protocols and summarize the five-method Ability/UR5e study."""
import collections,csv,hashlib,json,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/comparison-v1';OUT.mkdir(parents=True,exist_ok=True)
METHODS={'DexGraspNet':('dexgraspnet','benchmark-v1'),'GenDexGrasp':('gendexgrasp','benchmark-v2'),
         'DRO-Grasp':('dro-grasp','benchmark-v1'),'GraspIt':('graspit','benchmark-v1'),'DexGrasp-Zero':('dexgrasp-zero','benchmark-v1')}
assets=json.loads((ROOT/'artifacts/dexgraspnet/assets/manifest.json').read_text());rows=[];audits=[];missing=[];failures=[];contacts=[]
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for method,(family,run) in METHODS.items():
    native=method=='DexGrasp-Zero'
    for asset in assets:
        name=asset['name'];row=dict(method=method,group='native_policy_transfer' if native else 'grasp_generator',object=name)
        for protocol in (('pickup',) if native else ('static','pickup')):
            directory=ROOT/'artifacts'/family/run/name/protocol;path=directory/'evaluation.json'
            if not path.exists():missing.append(str(path.relative_to(ROOT)));continue
            r=read(path);assert r['selected_grasps']==len(r['records'])==32
            assert sum(x['planned'] for x in r['records'])==r['planned_trials']
            assert sum(x['success'] for x in r['records'])==r['successes']
            assert r['asset']==asset and r['seed']==81 and r['friction']==.8 and r['assumed_mass_kg']==asset['mass_kg']
            assert r['hold_seconds']==10. and r['lift_distance_m']==(.12 if protocol=='pickup' else 0.)
            if native:
                assert r['control_steps']==1500 and r['controller']['strict_weights_loaded']
                assert 'commanded joint' in r['controller']['arm_control']
                assert r['controller']['retraining'] is False
                assert r['controller']['checkpoint_sha256']==sha(ROOT/'vendor/DexGrasp-Zero/model/multi_hand/full_2700_r.pt')
            if not native:
                old=read(ROOT/'artifacts/dexgraspnet/benchmark-v1'/name/protocol/'evaluation.json')
                for field in ('closure_preload_rad','initial_airborne_offset_m','contact_regions','initially_airborne','end_to_end_pickup'):
                    assert r[field]==old[field],(method,name,protocol,field)
                for source in ('native_grasp_task.py','dexgraspnet_planning.py','ur5_kinematics.py'):
                    assert sha(directory/'sources'/source)==sha(ROOT/'artifacts/dexgraspnet/benchmark-v1'/name/protocol/'sources'/source)
            for record in r['records']:
                if record['success']:
                    assert record['planned'] and record['hold_frames']>=599 and record['contact_frames']>=540 and record['final_stable_frames']>=60
                    assert record['max_slip_m']<=.010001 and record['max_rotation_slip_degrees']<=15.0001
            assert sha(directory/'ur5e_ability.xml')==sha(ROOT/'artifacts/dexgraspnet/benchmark-v1'/name/protocol/'ur5e_ability.xml')
            row.update({protocol+'_selected':32,protocol+'_executed':r['planned_trials'],protocol+'_successes':r['successes'],protocol+'_lifted':r['lift_successes']})
            persistent=[
                [name for name,fraction in zip(r['contact_regions'],x['hold_contact_fraction_by_region']) if fraction>=.8]
                for x in r['records'] if x['success']]
            row[protocol+'_retained_with_palm_contact']=sum('palm' in names for names in persistent)
            row[protocol+'_retained_with_three_contact_regions']=sum(len(names)>=3 for names in persistent)
            contacts.append(dict(method=method,object=name,protocol=protocol,
                persistent_contact_fraction_threshold=.8,
                combinations=dict(collections.Counter('+'.join(names) for names in persistent)),
                interpretation='Descriptive contacts among retained grasps; not force closure, load resistance or functional tool readiness'))
            if method=='GenDexGrasp':
                matched=sum(x['success'] and x['contact_map_match_feasible'] for x in r['records'])
                assert matched==r['feasible_matched_physical_successes'];row[protocol+'_feasible_matched_successes']=matched
                row['feasible_target_matches']=r['selected_feasible_contact_matches']
            failures.append(dict(method=method,object=name,protocol=protocol,counts=dict(collections.Counter(
                x['planning_failure'] if not x['planned'] else 'success' if x['success'] else 'physical_failure' for x in r['records']))))
            audits.append(dict(method=method,object=name,protocol=protocol,passed=True,selected=32,successes=r['successes'],
                               imported_fk_max_error_m=r['imported_fk_validation']['max_link_position_error_m']))
        rows.append(row)
totals=[]
for method in METHODS:
    selected=[r for r in rows if r['method']==method];row=dict(method=method,group=selected[0]['group'])
    for protocol in ('static','pickup'):
        if all(protocol+'_successes' in r for r in selected):
            row.update({protocol+'_selected':sum(r[protocol+'_selected'] for r in selected),protocol+'_successes':sum(r[protocol+'_successes'] for r in selected),protocol+'_executed':sum(r[protocol+'_executed'] for r in selected)})
            for suffix in ('retained_with_palm_contact','retained_with_three_contact_regions'):
                row[protocol+'_'+suffix]=sum(r[protocol+'_'+suffix] for r in selected)
    if method=='GenDexGrasp':
        for protocol in ('static','pickup'):
            if all(protocol+'_feasible_matched_successes' in r for r in selected):row[protocol+'_feasible_matched_successes']=sum(r[protocol+'_feasible_matched_successes'] for r in selected)
    totals.append(row)
baseline_checks=ROOT/'artifacts/comparison-v1/preserved-baselines-sha256.json'
if baseline_checks.exists():
    for file,digest in read(baseline_checks).items():assert sha(ROOT/file)==digest,('Preserved baseline changed',file)
data_file=ROOT/'artifacts/dro-grasp/training-v1/dataset.json';data=read(data_file) if data_file.exists() else None
training_file=ROOT/'artifacts/dro-grasp/training-v1/status.json';training=read(training_file) if training_file.exists() else None
adaptation_audit={}
if training and training['state']=='complete':
    assert training['smoke'] is False and training['epochs']==200 and training['pretrain_epochs']==100
    assert data['tools_in_training'] is False and data['smoke'] is False
    assert data['train_grasps']==19 and data['validation_grasps']==28
    history=read(ROOT/'artifacts/dro-grasp/training-v1/history.json')
    assert [r['epoch'] for r in history]==list(range(1,201))
    best=min(history,key=lambda r:r['validation_prior_distance_mae'])
    digest=sha(ROOT/'artifacts/dro-grasp/training-v1/best.pt')
    verified=[]
    for asset in assets:
        path=ROOT/'artifacts/dro-grasp/generation-v1'/asset['name']/'generation.json'
        if path.exists():
            generation=read(path)
            assert generation['checkpoint_sha256']==digest and generation['training_epoch']==best['epoch']
            assert generation['candidates']==32 and generation['dataset']==data
            verified.append(asset['name'])
    adaptation_audit=dict(passed=True,best_epoch=best['epoch'],checkpoint_sha256=digest,
        verified_generation_tools=verified,training_tools_excluded=True,
        checkpoint_selection='Lowest fixed-prior MAE across all28 held-out non-tool grasps; no test-tool outcomes')
(OUT/'adaptation-audit.json').write_text(json.dumps(adaptation_audit,indent=2)+'\n')
report=dict(state='complete' if not missing else 'partial',rows=rows,totals=totals,missing=missing,dro_dataset=data,dro_training=training,
            dro_adaptation_audit=adaptation_audit,
            scope='Four grasp generators with common execution, plus a separately reported frozen native-policy transfer',
            correction='GenDexGrasp historical benchmark-v1 used reversed initial pad direction; final comparison uses corrected +Y benchmark-v2',
            caveats=['32 candidates/tool with all rejections retained; exploration budgets differ',
                     'Ability operational flexion cap1.4rad retained; not full manufacturer range',
                     'DRO is a small-data Ability adaptation, not a full-scale reproduction',
                     'Native policy has documented RaiSim-to-PhysX, wrist, coupling, control-rate and initialization differences',
                     'GenDex target-map fit and physical retention are separate; failed matches remain failures',
                     'Nominal masses/friction, rigid tool meshes and ground-truth geometry; no functional tool operation'])
(OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n');(OUT/'protocol-audit.json').write_text(json.dumps(audits,indent=2)+'\n');(OUT/'failure-analysis.json').write_text(json.dumps(failures,indent=2)+'\n')
(OUT/'contact-patterns.json').write_text(json.dumps(contacts,indent=2)+'\n')
columns=sorted(set().union(*(r.keys() for r in rows)))
with (OUT/'comparison.csv').open('w') as file:
    writer=csv.DictWriter(file,fieldnames=columns);writer.writeheader();writer.writerows(rows)
lines=['UR5e + right-large PSYONIC: five-method grasp comparison',f"State: {report['state']}",'',
       '32 candidates per tool per generator; same five tool assets/physical protocols.',
       'Air hold initializes a calculated grasp15cm above the table: gravity on,',
       'uniform0.12rad closing preload,2s settle +10s hold. It is not pickup.',
       'Table pickup executes collision-checked transit/approach/closure/12cm lift',
       'and10s hold. Geometry, IK and path failures stay in the denominators.','',
       'Method         Air holds/160  Air executed  Table pickups/160  Pickup executed']
for row in totals:
    if row['group']=='native_policy_transfer':continue
    value=lambda key:str(row[key]) if key in row else 'pending'
    lines.append(f"{row['method']:14s} {value('static_successes'):14s} {value('static_executed'):13s} {value('pickup_successes'):18s} {value('pickup_executed')}")
lines+=['','Per-tool physical outcomes (air hold / table pickup, each out of32):']
for row in rows:
    if row['group']=='native_policy_transfer':continue
    lines.append(f"  {row['method']:14s} {row['object']:12s} {row.get('static_successes','pending')} / {row.get('pickup_successes','pending')}")
lines+=['','Pickup outcomes/rejections across tools:']
for method in METHODS:
    combined=collections.Counter()
    for item in failures:
        if item['method']==method and item['protocol']=='pickup':combined.update(item['counts'])
    if combined:lines.append('  '+method+': '+', '.join(f'{reason}={count}' for reason,count in combined.most_common()))
lines+=['','GenDexGrasp target-map fidelity:']
for row in totals:
    if row['method']=='GenDexGrasp':lines.append(f"  Feasible matched physical holds: {row.get('static_feasible_matched_successes','pending')}/160; matched pickups: {row.get('pickup_feasible_matched_successes','pending')}/160.")
lines+=['  Operational fit diagnostic: MAE<=.10,F1>=.5,target>.5 nonempty.',
        '  This is not an official success threshold. Residuals and unmatched maps',
        '  are saved; physical retention does not establish successful map matching.','',
        'Retained air grasps with palm contact for>=80% of hold:']
for row in totals:
    if 'static_retained_with_palm_contact' in row:
        lines.append(f"  {row['method']}: {row['static_retained_with_palm_contact']}/{row['static_successes']} retained grasps.")
lines+=['  Contact spread is descriptive; it is not a force-closure or loaded-grip test.',
        '  Detailed persistent contact combinations: contact-patterns.json.','',
        'Separate group: frozen DexGrasp-Zero native-policy transfer.']
for row in rows:
    if row['group']=='native_policy_transfer':lines.append(f"  {row['object']:12s} {row.get('pickup_successes','pending')}/32 pickups; {row.get('pickup_executed','pending')} initialized.")
lines+=['  Seen Ability actor; no retraining. Near-object upstream initialization,',
        '  UR5e wrist/coupling adapters,60Hz versus source100Hz,12s grasping,',
        ' 3s latched12cm lift guidance,10s hold. Actor remains active throughout.',
        '  This is not the original free-hand RaiSim benchmark.','',
        'DRO adaptation data/training:']
if data:
    lines+= [f"  {data['train_grasps']} retained training grasps; {data['validation_grasps']} retained validation grasps.",
             '  Objects split before training; all five evaluated tool families excluded.',
             '  Actual successful preloaded motor targets and retained relative poses.',
             '  Dataset size is a material limitation; do not infer full DRO capability.']
if training:lines.append('  Training status: '+json.dumps(training))
lines+=['','Generation budgets/ranking: configs/comparison-v1/protocol.json.',
        'Common physical and success-record checks: protocol-audit.json.',
        'All preserved DexGraspNet and historical GenDex results remain unchanged.',
        'GenDex v1 is historical adapter data; reversed pad approach corrected in v2.',
        'All methods use the existing conservative1.4rad finger-flexion cap.',
        'Tool actuation/workpiece interactions and hardware validation are absent.',
        'Replay: ./view-grasp-comparison.sh then http://127.0.0.1:8088.']
(OUT/'RESULTS.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
