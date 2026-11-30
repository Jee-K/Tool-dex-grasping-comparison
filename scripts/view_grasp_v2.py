"""Select recorded grasp-only v2 evidence without opening a browser."""
import argparse,os,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/grasp-comparison-v2'
variants={'dgn-table-control':'DexGraspNet','dgn-free':'DexGraspNet','gendex-stock':'GenDexGrasp','gendex-identity300':'GenDexGrasp','graspit-auto':'GraspIt','dro-root-corrected':'DRO-Grasp','dro-new-data':'DRO-Grasp','dexzero-active':'DexGrasp-Zero'}
p=argparse.ArgumentParser();p.add_argument('--variant',choices=list(variants),default='graspit-auto');p.add_argument('--seed',type=int,default=81);p.add_argument('--object',default='hammer');p.add_argument('--mode',choices=['retention','loads'],default='retention');p.add_argument('--port',type=int,default=8089);p.add_argument('--trial',type=int);a=p.parse_args()
loaded=a.mode=='loads';root=O/('loads' if loaded else 'physics')/a.variant/str(a.seed)
path=root/a.object/('evaluation.json' if loaded else 'static/evaluation.json')
if not path.exists():raise SystemExit('Recording not available yet; check '+str(O/'RESULTS.txt'))
script=R/'scripts'/('view_audited_grasp_robustness.py' if loaded else 'view_audited_grasp_comparison.py')
args=[sys.executable,str(script),'--method',variants[a.variant],'--object',a.object,'--benchmark-root',str(root),'--port',str(a.port)]
if loaded:
 if a.trial is not None:args+=['--trial',str(a.trial)]
else:
 args+=['--grasp-only']
 if a.variant=='gendex-identity300':args+=['--maps',str(O/'gendex-identity-maps')]
os.execv(sys.executable,args)
