"""Standalone results figure; explicit all-selected and retained denominators."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/robustness-v1'
r=json.loads((OUT/'comparison.json').read_text());assert r['state']=='complete'
totals=r['totals'];fig,axes=plt.subplots(1,2,figsize=(12,5.5))
names=[x['method'].replace('DRO-Grasp','D(R,O) pilot') for x in totals]
x=np.arange(4)
axes[0].bar(x-.18,[t['prior_retained']/160*100 for t in totals],width=.36,color='#a6b8c8',label='Prior one-orientation holds')
axes[0].bar(x+.18,[t['all_conditions_pass']/160*100 for t in totals],width=.36,color='#347f74',label='Passed all18 load conditions')
axes[0].set_ylabel('Fraction of all160 selected candidates (%)');axes[0].set_ylim(0,100)
axes[0].set_xticks(x,names,rotation=15,ha='right');axes[0].legend(fontsize=8)
for i,t in enumerate(totals):
    axes[0].text(i-.18,t['prior_retained']/160*100+2,str(t['prior_retained'])+'/160',ha='center',fontsize=8)
    axes[0].text(i+.18,t['all_conditions_pass']/160*100+2,str(t['all_conditions_pass'])+'/160',ha='center',fontsize=8)
keys=['control_pass','gravity_all_six_pass','pull_all_six_pass','twist_all_six_pass','all_conditions_pass']
labels=['Down-g\ncontrol','All six\ngravity','All six\n5N pulls','All six\n0.1Nm twists','All18']
colors=['#4676ae','#c48e34','#41967d']
for j,t in enumerate(t for t in totals if t['prior_retained']):
    xx=np.arange(5)+(j-1)*.24;values=[t[k]/t['prior_retained']*100 for k in keys]
    axes[1].bar(xx,values,width=.23,label=f"{t['method']} (n={t['prior_retained']})",color=colors[j])
axes[1].set_xticks(range(5),labels);axes[1].set_ylim(0,110)
axes[1].set_ylabel('Fraction of previously retained grasps (%)');axes[1].legend(fontsize=8)
for ax in axes:
    ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
fig.suptitle('UR5e + PSYONIC · robustness reevaluation · five tools')
fig.text(.02,.055,'Fresh starts per condition;2s settle +1s ramp +10s peak; slip<=1cm/15deg, contact and clearance required.',fontsize=9)
fig.text(.02,.02,'Gravity direction is tool-only loading with a stationary arm. DRO/native policy have no eligible grasps. No new tabletop pickups.',fontsize=9)
fig.tight_layout(rect=(0,.13,1,.93));fig.savefig(OUT/'comparison.png',dpi=180);fig.savefig(OUT/'comparison.pdf')
from grasp_robustness_protocol import METHODS,conditions
tests=conditions();matrix=np.full((4,18),np.nan);counts=np.zeros((4,18),int);denominators=[]
for i,(method,(family,run)) in enumerate(METHODS.items()):
    denominator=0
    for p in (OUT/family).glob('*/evaluation.json'):
        d=json.loads(p.read_text());denominator+=d['baseline_retained']
        for j,c in enumerate(tests):counts[i,j]+=sum(x['success'] and x['condition']==c['name'] for x in d['records'])
    denominators.append(denominator)
    if denominator:matrix[i]=counts[i]/denominator
fig,ax=plt.subplots(figsize=(15,4.5));cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#dddddd')
im=ax.imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=1,cmap=cmap,aspect='auto')
ax.set_xticks(range(18),[c['name'] for c in tests],rotation=45,ha='right')
ax.set_yticks(range(4),[f'{name} (n={n})' for name,n in zip(METHODS,denominators)])
for i in range(4):
    for j in range(18):
        text='N/A' if not denominators[i] else f'{counts[i,j]}/{denominators[i]}'
        ax.text(j,i,text,ha='center',va='center',fontsize=8,color='black' if not denominators[i] or matrix[i,j]>.55 else 'white')
ax.set_title('Per-condition survival among previously retained grasps · fresh starts each test')
fig.colorbar(im,ax=ax,label='Survival fraction');fig.tight_layout();fig.savefig(OUT/'condition-survival.png',dpi=180)
