"""Run the released ShadowHand optimizer on the metre-scale v3 tools (no retargeting)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'artifacts/validity-v3/dexgraspnet-native'
GEN = NATIVE / 'repo/grasp_generation'

def link(target, source):
    if not target.is_symlink():
        target.symlink_to(source)
    if target.resolve() != source.resolve():
        raise RuntimeError(f'Input changed: {target}')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/native-tool-baselines-v1/dexgraspnet')
    args = parser.parse_args()
    out = args.output.resolve()
    code = out/'generation-code'
    utils = code/'utils'
    utils.mkdir(parents=True, exist_ok=True)
    for path in (GEN/'utils').iterdir():
        if path.name not in ('object_model.py', '__pycache__'):
            link(utils/path.name, path)
    original = (GEN/'utils/object_model.py').read_text()
    sizes = '[0.06, 0.08, 0.1, 0.12, 0.15]'
    if original.count(sizes) != 1:
        raise ValueError('Unknown released scale setting')
    (utils/'object_model.py').write_text(original.replace(sizes, '[1.0]'))
    for name in ('mjcf', 'scripts'):
        link(code/name, GEN/name)
    manifest = ROOT/'artifacts/tool-assets-v3/manifest.json'
    assets = json.loads(manifest.read_text())
    for asset in assets:
        dest = out/'mesh'/asset['name']/'coacd'
        dest.mkdir(parents=True, exist_ok=True)
        link(dest/'decomposed.obj', Path(asset['collision']))
    raw = out/'raw'
    raw.mkdir(exist_ok=True)
    py = NATIVE/'venv/bin/python'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    lib = subprocess.check_output([py, '-c', 'import sysconfig;print(sysconfig.get_config_var("LIBDIR"))'],text=True).strip()
    env['LD_LIBRARY_PATH'] = lib + ':' + env.get('LD_LIBRARY_PATH','')
    names = [a['name'] for a in assets]
    cmd = [py, code/'scripts/generate_grasps.py', '--object_code_list', *names, '--seed', '81',
           '--batch_size_each', '32', '--max_total_batch_size', '160', '--n_iter', '6000',
           '--data_root_path', out/'mesh', '--result_path',raw]
    metadata = dict(hand='released ShadowHand, free wrist', tools=names, seed=81, starts_per_tool=32,
                    iterations=6000, object_scale=1., mesh='same v3 convex collision parts',
                    manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    source_sha256=hashlib.sha256((GEN/'scripts/generate_grasps.py').read_bytes()).hexdigest())
    (out/'generation-inputs.json').write_text(json.dumps(metadata,indent=2))
    subprocess.run(cmd, cwd=code, env=env, check=True)
    subprocess.run([py,'-c','import numpy as n,sys; assert all(len(x)==32 and all(float(r["scale"])==1.0 for r in x) for x in [n.load(f,allow_pickle=True) for f in sys.argv[1:]])',*[raw/(n+'.npy') for n in names]],check=True)

if __name__ == '__main__':
    main()
