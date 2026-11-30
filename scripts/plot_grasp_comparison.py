"""Standalone comparison figure from audited final records."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
out=root/'artifacts/comparison-v1'
report=json.loads((out/'comparison.json').read_text())
assert report['state']=='complete'
generators=[r for r in report['totals'] if r['group']=='grasp_generator']
native=[r for r in report['rows'] if r['group']=='native_policy_transfer']
names=[r['method'].replace('DRO-Grasp','D(R,O)\nAbility pilot') for r in generators]
colors=['#4676ae','#ca8b31','#8c68a7','#409680']
fig,axes=plt.subplots(1,3,figsize=(14,5),gridspec_kw={'width_ratios':[1.25,1.25,1.3]})
for ax,protocol,title in zip(axes[:2],('static','pickup'),('Initialized airborne retention','Actual tabletop pickup')):
    values=[r[protocol+'_successes'] for r in generators]
    ax.bar(range(4),[v/160*100 for v in values],color=colors,width=.65)
    ax.set_xticks(range(4),names,rotation=15,ha='right')
    ax.set_ylim(0,100);ax.set_ylabel('Successes (%)');ax.set_title(title)
    for i,v in enumerate(values):ax.text(i,v/160*100+2,f'{v}/160',ha='center',fontsize=10)
axes[2].bar(range(5),[r['pickup_successes']/32*100 for r in native],color='#777f8d',hatch='//',width=.65)
axes[2].set_xticks(range(5),[r['object'] for r in native],rotation=25,ha='right')
axes[2].set_ylim(0,100);axes[2].set_ylabel('Successes (%)');axes[2].set_title('Separate frozen-policy transfer\nDexGrasp-Zero pickup')
for i,row in enumerate(native):axes[2].text(i,row['pickup_successes']/32*100+2,f"{row['pickup_successes']}/32",ha='center',fontsize=9)
for ax in axes:
    ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
fig.suptitle('UR5e + right-large PSYONIC · five construction/workshop tools',fontsize=14)
data=report['dro_dataset']
fig.text(.02,.045,'All candidate/planning failures count. Airborne retention starts already grasped; it does not demonstrate acquisition.',fontsize=9)
fig.text(.02,.012,f"D(R,O): {data['train_grasps']} non-tool training grasps, {data['validation_grasps']} held-out validation grasps; small-data adaptation. Native-policy control/initialization differs.",fontsize=9)
fig.tight_layout(rect=(0,.11,1,.91))
fig.savefig(out/'comparison.png',dpi=180)
fig.savefig(out/'comparison.pdf')
print(out/'comparison.png')
history=json.loads((root/'artifacts/dro-grasp/training-v1/history.json').read_text())
baseline=json.loads((root/'artifacts/dro-grasp/training-v1/baseline-validation.json').read_text())
fig,ax=plt.subplots(figsize=(8,4.5))
ax.semilogy([0]+[r['epoch'] for r in history],
    [baseline['validation_prior_distance_mae']]+[r['validation_prior_distance_mae'] for r in history],
    color='#4676ae',label='Held-out objects · fixed prior · all28 examples')
ax.semilogy([r['epoch'] for r in history],[r['loss_terms'][0] for r in history],
    color='#ca8b31',label='Training objects · sampled posterior · distance term')
best=min(history,key=lambda r:r['validation_prior_distance_mae'])
ax.scatter([best['epoch']],[best['validation_prior_distance_mae']],color='#4676ae',zorder=3)
ax.set(xlabel='Main-training epoch',ylabel='Mean absolute distance error (m)',
    title=f"D(R,O) Ability pilot · selected epoch{best['epoch']} ·19 training grasps")
ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.text(.02,.025,'Validation selects the checkpoint using non-tool objects. Distance accuracy is not physical grasp success.',fontsize=8)
fig.tight_layout(rect=(0,.06,1,1));fig.savefig(out/'dro-training.png',dpi=180)
