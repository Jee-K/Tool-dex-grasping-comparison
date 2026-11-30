"""Audit the native benchmark's attempt and load denominators and export per-tool results."""
import csv
import io
import json
from pathlib import Path
from grasp_robustness_protocol import conditions

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/native-tool-baselines-v1'
ORDER=['hammer','drill','clamp','tape_measure','screwdriver']
METHODS={
    'dexfuncgrasp':('DexFuncGrasp','modified ShadowHand','hand only'),
    'dexgraspnet':('DexGraspNet','ShadowHand','hand only'),
    'gendexgrasp':('GenDexGrasp','released ShadowHand URDF','hand only'),
    'dro':('D(R,O) Grasp','left Allegro','hand only'),
    'simtoolreal':('SimToolReal','left Sharpa','KUKA iiwa14'),
    'graspit-kinematic':('GraspIt!','Barrett','hand only'),
    'dexgrasp-zero':('DexGrasp-Zero','right PSYONIC Ability','hand only, active floating wrist')
}
def write(path,content):
    temp=path.with_suffix('.tmp');temp.write_text(content);temp.replace(path)
def main():
    rows=[];parts=[]
    conds={c['name'] for c in conditions()}
    for key,(name,hand,arm) in METHODS.items():
        for tool in ORDER:
            base=OUT/'physics'/key/'81'/tool
            row=dict(method=name,hand=hand,arm=arm,tool=tool,status='pending',attempts=None,held_10s=None,passed_all18=None,
                     eligible_load_conditions=None,passed_conditions=None,normal_gravity_control_passed=None,
                     unresolved_holds=None,unresolved_all18=None)
            rows.append(row)
            if not (base/'loads.json').exists():
                if key=='dexgrasp-zero':
                    row['status']='RaiSim license unavailable'
                continue
            d=json.loads((base/'loads.json').read_text())
            h=json.loads((base/'retention.json').read_text())
            s=d['summary'];holds=h['trials'];loads=d['conditions']
            assert len(holds)==s['attempts']==32 and {r['trial'] for r in holds}==set(range(32))
            retained={r['trial'] for r in holds if r['success'] is True}
            assert len(retained)==h['retained']==s['retained']
            assert len(loads)==18*len(retained)==s['load_trials']
            grouped={i:[] for i in retained}
            for r in loads:grouped[r['trial']].append(r)
            assert all(len(b)==18 and {r['condition'] for r in b}==conds for b in grouped.values())
            winners={i for i,b in grouped.items() if all(r['success'] is True for r in b)}
            missing=sum(r['success'] is None for r in holds)
            assert missing==s.get('unresolved_hold',0)
            assert len(winners)==s['all18'] and winners==set(s['all18_indices'])
            censored=s.get('unresolved_all18',0)>0 or missing>0
            row.update(status='native dynamics unresolved' if censored else 'complete',attempts=32,
                       held_10s=None if missing else len(retained),passed_all18=None if censored else len(winners),
                       eligible_load_conditions=len(loads),passed_conditions=sum(r['success'] is True for r in loads),
                       normal_gravity_control_passed=sum(r['condition']=='gravity_nz' and r['success'] is True for r in loads),
                       unresolved_holds=missing,unresolved_all18=s.get('unresolved_all18',0))
            parts.append(dict(method=name,tool=tool,confirmed_holds=len(retained),confirmed_all18=len(winners),
                              hold_failures=32-len(retained)-missing,unresolved_holds=missing,total_loads=len(loads)))
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    write(OUT/'comparison.csv',buf.getvalue());write(OUT/'verification.json',json.dumps(parts,indent=2))
    for key,(name,_,_) in METHODS.items():
        r=[x for x in rows if x['method']==name]
        if all(x['status']=='complete' for x in r):
            print(name,[(x['held_10s'],x['passed_all18']) for x in r], 'total',sum(x['held_10s'] for x in r),sum(x['passed_all18'] for x in r))
        else:print(name, [(x['status'],x['unresolved_holds']) for x in r])
if __name__=='__main__':main()
