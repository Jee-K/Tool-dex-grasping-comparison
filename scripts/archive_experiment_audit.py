"""Archive exact local adapters, upstream compatibility patch, models, and raw result digests."""
import hashlib,json,subprocess,shutil,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/experiment-audit-v1';A=O/'source-archive';A.mkdir(exist_ok=True)
sources={}
for src in sorted((R/'scripts').rglob('*')):
 if src.is_file() and '__pycache__' not in str(src) and src.suffix in ('.py','.cpp','.txt','.sh','.json'):
  dest=A/src.relative_to(R);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);sources[str(src.relative_to(R))]=hashlib.sha256(src.read_bytes()).hexdigest()
for src in list((R/'configs/experiment-audit-v1').rglob('*'))+list(R.glob('*.sh'))+[R/'AGENTS.md',R/'EXPERIMENT_AUDIT.txt',R/'EXPERIMENT_AUDIT_README.txt']:
 if src.is_file():
  dest=A/src.relative_to(R);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);sources[str(src.relative_to(R))]=hashlib.sha256(src.read_bytes()).hexdigest()
patch=subprocess.check_output(['git','-C',str(R/'vendor/graspit'),'diff'],text=True);(A/'graspit-compatibility.patch').write_text(patch)
for name in ('graspit-model-auto','graspit-model-full'):
 if (O/name).exists():shutil.copytree(O/name,A/name,dirs_exist_ok=True)
for name in ('graspit-batch-build','graspit-friction-build','graspit-budget-build'):
 src=O/name/'ability_graspit_batch';dst=A/name;dst.mkdir(exist_ok=True)
 if src.exists():shutil.copy2(src,dst/src.name)
shutil.copy2(R/'vendor/graspit/build/libgraspit.so',A/'libgraspit.so')
results={}
for p in sorted(O.rglob('*')):
 if p.is_file() and not p.is_symlink() and A not in p.parents and 'original-sources' not in p.parts and 'status' not in p.name and p.suffix in ('.json','.npz','.pt'):
  results[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
teacher_roots=[R/'artifacts/dro-grasp'/name for name in ('teacher-physics-v6','teacher-physics-v7')]
links={}
for teacher in teacher_roots:
 if not teacher.exists():continue
 for p in teacher.rglob('*'):
  if p.is_symlink():links[str(p.relative_to(R))]=str(p.resolve())
  elif p.is_file() and p.suffix=='.json':
   results[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
   dst=A/'teacher-admission-records'/teacher.name/p.relative_to(teacher);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
(A/'teacher-replay-links.json').write_text(json.dumps(links,indent=2)+'\n')
upstream={}
for name in ('DexGraspNet','GenDexGrasp','DRO-Grasp','graspit','TorchSDF'):
 folder=R/'vendor'/name
 if (folder/'.git').exists():upstream[name]=subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True).strip()
record=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),source_sha256=sources,result_sha256=results,upstream_commits=upstream,graspit_patch='graspit-compatibility.patch',dynamic_library_sha256=hashlib.sha256((A/'libgraspit.so').read_bytes()).hexdigest())
(A/'manifest.json').write_text(json.dumps(record,indent=2)+'\n');print(dict(sources=len(sources),results=len(results),upstream=upstream))
