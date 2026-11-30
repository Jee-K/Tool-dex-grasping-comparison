"""Comparison v3 (COMPARISON_V3.txt): 5 methods x 5 tools (tape measure replaces scissors), calibrated hand.

Grasp-only: initialized 10 s retention + 18 independent loads; no acquisition/pickup.
Same retention/load protocol and criterion as v2 (contact90-pose-window100ms-v3); only the hand
strength profile (calibrated) and the tool set change. Resume-safe per completed case.
Candidates: hammer/screwdriver/drill/clamp reuse the v2 candidate files (generation is kinematic and
independent of hand strength); tape_measure generated with identical generator settings
(artifacts/grasp-comparison-v3/generation/run_tape_generation.sh). DexFuncGrasp candidates come from
scripts/dexfuncgrasp_ability.py (Shadow->Ability fingertip retargeting).
"""
import argparse, fcntl, hashlib, json, os, shutil, signal, subprocess, time, zipfile
from pathlib import Path
R = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, default=R / 'artifacts/grasp-comparison-v3')
p.add_argument('--seeds', default='81,82,83')
p.add_argument('--check', action='store_true', help='Check inputs and progress without running simulation')
p.add_argument('--status', action='store_true', help='Show the saved run state and comparison table')
a = p.parse_args()
O = a.output.resolve()
if a.status:
    for name in ('status.json', 'RESULTS.txt'):
        path = O / name
        print(path.read_text() if path.exists() else f'{path}: no run data yet')
    raise SystemExit(0)
MANIFEST = R / 'artifacts/tool-assets-v3/manifest.json'; assets = json.loads(MANIFEST.read_text())
TOOLS = [x['name'] for x in assets]; assert TOOLS == ['hammer', 'screwdriver', 'drill', 'clamp', 'tape_measure'], TOOLS
SEEDS = [int(s) for s in a.seeds.split(',')]
PROFILE = 'calibrated'
env = os.environ.copy(); env.update(OMNI_KIT_ACCEPT_EULA='YES', PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python', PYTHONUNBUFFERED='1',
    OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', GRASP_CONTROL_PROFILE=PROFILE, GRASP_HAND_RANGE='legacy',
    CUBLAS_WORKSPACE_CONFIG=':4096:8', TOOL_MANIFEST=str(MANIFEST))
PYTHON = R / '.venv-dexgraspnet/bin/python'; KIT = [R / 'python.sh']; NATIVE_KIT = [R / 'python-dexzero.sh']; KIT_ARGS = ['--kit_args=--disable omni.kit.telemetry']
G = R / 'artifacts/grasp-comparison-v3/generation'
# variant -> (method label, {tool: source grasps.npz})
V2 = R / 'artifacts/grasp-comparison-v2'
SOURCES = {
    'graspit-auto': ('GraspIt', {**{t: R / 'artifacts/experiment-audit-v1/graspit-auto32-mu08-60cpu' / t / 'grasps.npz' for t in TOOLS[:4]}, 'tape_measure': G / 'graspit-auto/tape_measure/grasps.npz'}),
    'dgn-free': ('DexGraspNet', {**{t: V2 / 'dgn-free' / t / 'grasps.npz' for t in TOOLS[:4]}, 'tape_measure': G / 'dgn-free/tape_measure/grasps.npz'}),
    'gendex-stock': ('GenDexGrasp', {**{t: R / 'artifacts/gendexgrasp/generation-v2' / t / 'grasps.npz' for t in TOOLS[:4]}, 'tape_measure': G / 'gendex-stock/tape_measure/grasps.npz'}),
    'dexfuncgrasp': ('DexFuncGrasp', {t: G / 'dexfuncgrasp' / t / 'grasps.npz' for t in TOOLS}),
}
child = None; errors = []; events = json.loads((O / 'events.json').read_text()) if (O / 'events.json').exists() else []


def now(): return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def status(**v):
    v.update(pid=os.getpid(), utc=now(), errors=errors); tmp = O / 'status.pending.json'; tmp.write_text(json.dumps(v, indent=2)); tmp.replace(O / 'status.json')


def stop_child():
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try: child.wait(timeout=10)
        except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL); child.wait()


def interrupt(sig, frame): stop_child(); status(state='stopped', signal=sig); raise SystemExit(128 + sig)
signal.signal(signal.SIGTERM, interrupt); signal.signal(signal.SIGINT, interrupt)


def run(label, cmd, expected, timeout=14400):
    global child
    def ready():
        if not expected.is_file():
            return False
        try:
            data = json.loads(expected.read_text())
            if expected.name != 'evaluation.json':
                return bool(data.get('passed', True))
            if 'baseline_report_sha256' in data:
                baseline = Path(data['baseline_report'])
                if sha(baseline) != data['baseline_report_sha256']:
                    return False
            with zipfile.ZipFile(expected.parent / 'evaluation-replay.npz') as archive:
                return 'object_poses.npy' in archive.namelist() and archive.testzip() is None
        except (FileNotFoundError, ValueError, zipfile.BadZipFile, EOFError):
            return False
    if ready(): return True
    log = O / 'logs' / (label + '.log')
    for attempt in range(1, 4):
        started = time.monotonic()
        status(state='running', stage=label, attempt=attempt, log=str(log)); print('START', label, flush=True)
        with log.open('a') as f:
            f.write('\nCOMMAND ' + json.dumps(list(map(str, cmd))) + '\n'); f.flush()
            attempt_offset = f.tell()
            child = subprocess.Popen(list(map(str, cmd)), cwd=R, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            last = time.monotonic(); size = 0
            while child.poll() is None:
                time.sleep(5); new = log.stat().st_size
                if new != size: size = new; last = time.monotonic()
                with log.open('rb') as reader: reader.seek(max(attempt_offset, new - 6000)); tail = reader.read().decode(errors='replace')
                if '[crash] A crash has occurred' in tail or time.monotonic() - started > timeout or time.monotonic() - last > 1200: stop_child(); break
                status(state='running', stage=label, child_pid=child.pid, log=str(log), elapsed_seconds=round(time.monotonic() - started))
        if child.returncode == 0 and ready():
            events.append(dict(stage=label, seconds=time.monotonic() - started)); (O / 'events.json').write_text(json.dumps(events, indent=2)); return True
    errors.append(dict(stage=label, log=str(log))); summarize(); return False


def stage_candidates(variant):
    """Copy each source grasps.npz into candidates/ (immutable inputs recorded with hashes)."""
    method, srcs = SOURCES[variant]
    record = {}
    for tool, src in srcs.items():
        dest = O / 'candidates' / variant / tool / 'grasps.npz'
        if not src.exists(): raise FileNotFoundError(src)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending = dest.with_suffix('.pending.npz')
            shutil.copy2(src, pending)
            gen = src.parent / 'generation.json'
            if gen.exists(): shutil.copy2(gen, dest.parent / 'generation.json')
            pending.replace(dest)
        record[tool] = dict(source=str(src), sha256=sha(dest), source_sha256=sha(src))
        assert record[tool]['sha256'] == record[tool]['source_sha256'], f'{variant}/{tool}: candidate changed since staging'
    m = O / 'candidates/manifest.json'; d = json.loads(m.read_text()) if m.exists() else {}; d[variant] = dict(method=method, tools=record)
    m.parent.mkdir(parents=True, exist_ok=True); m.write_text(json.dumps(d, indent=2))
    return method


def evaluate(variant, seed):
    method = SOURCES[variant][0]
    for tool in TOOLS:
        source = O / 'candidates' / variant / tool / 'grasps.npz'
        if not source.exists(): continue
        base = O / 'physics' / variant / str(seed) / tool / 'static'
        cmd = KIT + ['scripts/evaluate_dexgraspnet_isaac.py'] + KIT_ARGS + ['--method', method, '--object', tool, '--asset-manifest', MANIFEST,
              '--grasps', source, '--protocol', 'static', '--trials', '32', '--seed', str(seed), '--output', base]
        if not run(f'hold-{variant}-{seed}-{tool}', cmd, base / 'evaluation.json'): continue
        d = json.loads((base / 'evaluation.json').read_text()); dest = O / 'loads' / variant / str(seed) / tool
        if d['successes']:
            run(f'load-{variant}-{seed}-{tool}', KIT + ['scripts/evaluate_grasp_control_ablation.py'] + KIT_ARGS + ['--method', method, '--object', tool,
                '--asset-manifest', MANIFEST, '--baseline', base, '--output', dest, '--profile', PROFILE], dest / 'evaluation.json')
        summarize()


def evaluate_native(seed):
    for tool in TOOLS:
        base = O / 'physics/dexzero-active' / str(seed) / tool / 'static'
        if not run(f'native-active-{seed}-{tool}', NATIVE_KIT + ['scripts/evaluate_dexzero_isaac.py'] + KIT_ARGS + ['--object', tool, '--trials', '32',
                   '--seed', str(seed), '--steps', '1320', '--airborne-grasp-test', '--output', base], base / 'evaluation.json', timeout=3600): continue
        d = json.loads((base / 'evaluation.json').read_text()); dest = O / 'loads/dexzero-active' / str(seed) / tool
        if d['successes']:
            run(f'native-active-load-{seed}-{tool}', NATIVE_KIT + ['scripts/evaluate_grasp_control_ablation.py'] + KIT_ARGS + ['--method', 'DexGrasp-Zero',
                '--object', tool, '--asset-manifest', MANIFEST, '--baseline', base, '--output', dest, '--profile', PROFILE, '--active-policy'], dest / 'evaluation.json', timeout=3600)
        summarize()


VARIANTS = ('graspit-auto', 'dgn-free', 'gendex-stock', 'dexfuncgrasp', 'dexzero-active')


def prepare_inputs():
    if any(not SOURCES[v][1]['tape_measure'].exists() for v in VARIANTS[:3]):
        status(state='preparing', stage='tape-measure-candidates')
        subprocess.run(['bash', G / 'run_tape_generation.sh'], cwd=R, env=env, check=True)
    if any(not path.exists() for path in SOURCES['dexfuncgrasp'][1].values()):
        status(state='preparing', stage='dexfuncgrasp-generation')
        commands = [
            [PYTHON, 'scripts/dexfuncgrasp_ability.py', '--self-check'],
            [R / '.venv-dexfuncgrasp/bin/python', 'scripts/dexfuncgrasp_shadow.py'],
            [PYTHON, 'scripts/dexfuncgrasp_ability.py'],
        ]
        with (O / 'logs/dexfuncgrasp-preparation.log').open('a') as log:
            for command in commands:
                subprocess.run(command, cwd=R, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    for _, sources in SOURCES.values():
        for path in sources.values():
            if not path.is_file():
                raise FileNotFoundError(path)


def preflight():
    import numpy as np
    for variant, (_, sources) in SOURCES.items():
        ready = 0
        for tool, path in sources.items():
            if not path.exists():
                if variant != 'dexfuncgrasp' and tool != 'tape_measure':
                    raise FileNotFoundError(f'Missing frozen v2 input: {path}')
                continue
            with np.load(path, allow_pickle=False) as data:
                for key, shape in {'translation':(3,), 'rotation':(3,3), 'motors':(6,), 'energy':(),
                                   'maximum_penetration':(), 'strict_geometric_valid':()}.items():
                    value = data[key]
                    if value.shape != (len(data['energy']), *shape) or len(value) < 32 or not np.isfinite(value).all():
                        raise ValueError(f'{path}: invalid {key}')
            ready += 1
        print(f'{variant}: {ready}/5 candidate files ready')
    for path in (R/'python.sh', R/'python-dexzero.sh', PYTHON, R/'.venv-dexfuncgrasp/bin/python',
                 R/'vendor/DexGrasp-Zero/model/multi_hand/full_2700_r.pt', R/'artifacts/tabletop-grasp/ur5e_ability.xml'):
        if not path.is_file():
            raise FileNotFoundError(path)
    print('DexGrasp-Zero generates actions online from the released checkpoint.')
    print(f'Output: {O}\n{len(VARIANTS)*len(SEEDS)*len(TOOLS)} scored cases, 32 attempts each, seeds {SEEDS}.')
    print(f"{len(list((O/'physics').glob('*/*/*/static/evaluation.json')))} existing retention reports.")


def acquire_lock(path):
    handle = path.open('a+')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'Another v3 supervisor is running. Check --status. Lock: {path}')
    return handle


def summarize():
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            for tool in TOOLS:
                path = O / 'physics' / variant / str(seed) / tool / 'static/evaluation.json'
                if not path.exists(): continue
                d = json.loads(path.read_text()); load = O / 'loads' / variant / str(seed) / tool / 'evaluation.json'
                lr = json.loads(load.read_text()) if load.exists() else None; by = {}
                if lr:
                    for row in lr['records']: by.setdefault(row['source_trial'], []).append(row)
                def matched(row):
                    if variant == 'gendex-stock':
                        return row['contact_map_match_feasible']
                    if variant == 'dexfuncgrasp':
                        return row['retarget_match']
                    return True
                eligible = {row['trial'] for row in d['records'] if row['success'] and matched(row)}
                qualified_all18 = sum(len(xs) == 18 and all(x['success'] for x in xs)
                                      for trial, xs in by.items() if trial in eligible)
                per_condition = {}
                for xs in by.values():
                    for x in xs: per_condition.setdefault(x['condition'] if 'condition' in x else x.get('name', '?'), []).append(bool(x['success']))
                rows.append(dict(variant=variant, seed=seed, object=tool, selected=d['selected_grasps'], planned=d['planned_trials'], retained=d['successes'],
                    load_evaluation_complete=d['successes'] == 0 or lr is not None, loaded=len(by),
                    all6_gravity=sum(len([x for x in xs if x['group'] == 'gravity']) == 6 and all(x['success'] for x in xs if x['group'] == 'gravity') for xs in by.values()),
                    all18=sum(len(xs) == 18 and all(x['success'] for x in xs) for xs in by.values()),
                    matched_retained=len(eligible), matched_all18=qualified_all18,
                    load_condition_passes={k: sum(v) for k, v in per_condition.items()},
                    group='active_policy_transfer' if variant == 'dexzero-active' else 'fixed_PD_grasp_generator'))
    (O / 'comparison.json').write_text(json.dumps(dict(partial=not (O / 'completion.json').exists(), rows=rows, errors=errors, profile=PROFILE, tools=TOOLS), indent=2))
    text = ['Grasp-only comparison v3 (calibrated hand; tape measure replaces scissors). Live until completion.json exists.',
            'Hand: Kp20, Kd.2, fingers .75Nm, thumb .70Nm, 6.54/9.60 rad/s (PSYONIC manual v2.1 grip/key force). Same retention/load criterion as v2.',
            'Physical scores include unmatched contact maps/retargets. Matching counts follow below. Each cell has 32 attempts; seed repeats reuse static candidates. DexGrasp-Zero uses an active wrist.',
            '', 'variant | seed | ' + ' | '.join(TOOLS) + ' | total   (retained/32 ; all18)']
    for variant in VARIANTS:
        for seed in SEEDS:
            xs = {r['object']: r for r in rows if r['variant'] == variant and r['seed'] == seed}
            if not xs: continue
            cells = [f"{xs[t]['retained']}/{xs[t]['selected']} ; {xs[t]['all18']}{'' if xs[t]['load_evaluation_complete'] else '*'}" if t in xs else '-' for t in TOOLS]
            text.append(f"{variant} | {seed} | " + ' | '.join(cells) + f" | {sum(r['retained'] for r in xs.values())} ; {sum(r['all18'] for r in xs.values())}")
    text += ['', 'Matched and physically successful (counts across available tools; each attempt stays in the denominator):']
    for variant in ('gendex-stock', 'dexfuncgrasp'):
        for seed in SEEDS:
            parts = [r for r in rows if r['variant'] == variant and r['seed'] == seed]
            if parts:
                text.append(f"{variant} | {seed} | matched + retained {sum(r['matched_retained'] for r in parts)}/{sum(r['selected'] for r in parts)} | matched + all18 {sum(r['matched_all18'] for r in parts)}")
    text += ['', '* = load evaluation pending. Physics completion and native-method qualification are reported separately.']
    (O / 'RESULTS.txt').write_text('\n'.join(text) + '\n')


def main():
    protocol = dict(version=3, created_utc=now(), scope='Grasp synthesis, initialized 10 s retention and 18 independent loads; no acquisition',
        controller=dict(profile=PROFILE, kp=20., kd=.2, effort_nm=dict(fingers=.75, thumb_mcp=.70, thumb_cmc=.70), velocity_rad_s=dict(flexion=6.545, thumb_cmc=9.599),
                        preload_rad=.12, motor_range='legacy', calibration='artifacts/hand-strength-calibration-v1'),
        criterion='Unchanged from v2: contact90-pose-window100ms-v3 (1 cm / 15 deg slip, >=90% contact, clearance, final 1 s stable; 10 s peak; 5 N pull, 0.1 Nm twist, gravity x6)',
        tools=TOOLS, tool_manifest=str(MANIFEST), tool_manifest_sha256=sha(MANIFEST), attempts_per_tool=32, physics_reset_seeds=SEEDS,
        candidates='hammer/screwdriver/drill/clamp reuse v2 candidate files; tape_measure generated with identical settings; reset seeds reuse candidates',
        methods=dict(graspit='AUTO epsilon+volume, CONTACT warm start', dexgraspnet='free-space, 6000 it', gendexgrasp='released SqrtFullRobots, sharp_lift preprocessing, 100 fit it',
                     dexfuncgrasp='released CVAE + refinement, full-mesh clouds, fingertip retarget Shadow->Ability', dexgrasp_zero='frozen actor, active wrist, separate group'),
        dro_grasp='Dropped (no released Ability weights).')
    if not (O / 'protocol.json').exists(): (O / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    saved = json.loads((O / 'protocol.json').read_text())
    if saved['physics_reset_seeds'] != SEEDS or saved['tool_manifest_sha256'] != sha(MANIFEST):
        raise ValueError('Existing output has a different protocol. Select a new output directory.')
    prepare_inputs()
    readback = O / 'controls/calibrated-profile-readback.json'
    if not run('calibrated-readback', KIT + ['scripts/check_calibrated_hand_profile.py'] + KIT_ARGS +
               ['--profile', PROFILE, '--output', readback], readback):
        raise RuntimeError('Calibrated PhysX readback failed')
    # Positive control rerun under the calibrated hand: DIAGNOSTIC only (it was preselected under the stronger v2 hand).
    control = O / 'controls/hammerhead-calibrated'
    run('positive-control', KIT + ['scripts/evaluate_grasp_control_ablation.py'] + KIT_ARGS + ['--method', 'GraspIt', '--object', 'hammer',
        '--baseline', R / 'artifacts/experiment-audit-v1/limitedrange-firm-physics/hammer/static', '--output', control, '--profile', PROFILE, '--smoke'], control / 'evaluation.json')
    first, rest = SEEDS[0], SEEDS[1:]
    for variant in ('graspit-auto', 'dgn-free', 'gendex-stock'):
        stage_candidates(variant); evaluate(variant, first)
    evaluate_native(first)
    stage_candidates('dexfuncgrasp'); evaluate('dexfuncgrasp', first)
    for seed in rest:
        for variant in ('graspit-auto', 'dgn-free', 'gendex-stock', 'dexfuncgrasp'): stage_candidates(variant)
        for variant in ('graspit-auto', 'dgn-free', 'gendex-stock', 'dexfuncgrasp'): evaluate(variant, seed)
        evaluate_native(seed)
    summarize()
    if errors:
        status(state='incomplete', reason='one or more evaluations failed')
        raise SystemExit(1)
    status(state='verifying_physics')
    subprocess.run([PYTHON, R / 'scripts/verify_grasp_comparison_v3.py', '--output', O], check=True, env=env)
    subprocess.run([PYTHON, R / 'scripts/tool_grasp_regions_v3.py', '--output', O], check=True, env=env)
    state = 'physics_complete'
    result = dict(state=state, utc=now(), errors=errors, native_validation='see artifacts/validity-v3',
                  scope=f'{len(VARIANTS)*len(SEEDS)*len(TOOLS)} scored physics cases with independent loads for every retained candidate; region labels are geometric proxies')
    pending = O / 'completion.pending.json'
    pending.write_text(json.dumps(result, indent=2)); pending.replace(O / 'completion.json')
    summarize(); status(state=state); print('PHYSICS SUITE FINISHED', flush=True)


preflight()
if a.check:
    raise SystemExit(0)
if O.exists() and any(O.iterdir()) and not (O / 'protocol.json').exists():
    raise SystemExit(f'{O} already contains unrelated data. Supply an empty or existing v3 output directory.')
if (O / 'protocol.json').exists() and json.loads((O / 'protocol.json').read_text()).get('version') != 3:
    raise SystemExit('This output belongs to another experiment.')
gpu_lock = acquire_lock(R / 'artifacts/.grasp-comparison-v3.lock')
O.mkdir(parents=True, exist_ok=True)
lock = acquire_lock(O / '.supervisor.lock')
(O / 'logs').mkdir(exist_ok=True)
try: main()
except SystemExit: raise
except Exception as exc: status(state='failed', error=repr(exc)); summarize(); raise
