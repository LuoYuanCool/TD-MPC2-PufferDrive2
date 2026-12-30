"""Paired fixed-checkpoint comparisons by traffic mode and initial geometry."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from summary11 import bootstrap

keys = ['map_id', 'scenario_id', 'track_id']
root = Path(sys.argv[1])
rows, paired = [], []


def scores(y, p):
    incident = np.isin(y, (1, 2))
    n1 = int(incident.sum())
    n0 = len(y)-n1
    ranks = pd.Series(p).rank().to_numpy()
    auc = (ranks[incident].sum() - n1*(n1+1)/2)/(n0*n1) if n0*n1 else np.nan
    return dict(mean=p.mean(), bias=(p-incident).mean(), brier=((p-incident)**2).mean(), auc=auc)


def compare(k, split):
    a,b = [pd.read_csv(root/g/'eval'/str(k)/(split+'.csv'), dtype={'scenario_id':str})
           .set_index(keys,verify_integrity=True).sort_index() for g in 'AB']
    assert a.index.equals(b.index) and a[['initial_distance','bearing_deg']].equals(b[['initial_distance','bearing_deg']])
    d,angle = a.initial_distance, a.bearing_deg.abs()
    for group,mask in {'all': d.ge(0), 'short_large': (d>=2)&(d<100)&(angle>=25),
                      'under30_45': (d>=2)&(d<30)&(angle>=45),
                      'short_small': (d>=2)&(d<100)&(angle<25), 'long': d>=100}.items():
        if not mask.any():
            continue
        base = dict(step=k,split=split,group=group,n=int(mask.sum()))
        for arm,q in zip('AB',(a[mask],b[mask])):
            y=q.outcome.to_numpy()
            safe,hit,off,late=np.bincount(y,minlength=4)
            metrics = dict(safe=safe,collision=hit,offroad=off,timeout=late,safe_rate=safe/len(q),
                           incident_rate=(hit+off)/len(q),timeout_rate=late/len(q),
                           sat_steer=q.sat_steer.sum()/q.steps.sum(),goal_pred=q.goal.mean())
            for col in ('risk','p0'):
                metrics.update({col+'_'+key:v for key,v in scores(y,q[col].to_numpy()).items()})
            rows.append(dict(**base,arm=arm,**metrics))
        y,z = a.outcome[mask].to_numpy(), b.outcome[mask].to_numpy()
        safe = np.column_stack([y==0,z==0]).astype(int)
        draw=bootstrap(safe, a.index.get_level_values('scenario_id')[mask].to_numpy())
        lo,hi = np.quantile(draw[:,1]-draw[:,0],[.025,.975])
        paired.append(dict(**base,gained=int(((z==0)&(y!=0)).sum()),lost=int(((z!=0)&(y==0)).sum()),
                           delta=(z==0).mean()-(y==0).mean(),lo=lo,hi=hi,
                           incident_to_timeout=int((np.isin(y,[1,2])&(z==3)).sum()),
                           timeout_to_incident=int((np.isin(z,[1,2])&(y==3)).sum()),
                           incident_to_safe=int((np.isin(y,[1,2])&(z==0)).sum()),
                           timeout_to_safe=int(((y==3)&(z==0)).sum()),
                           delta_risk_brier=rows[-1]['risk_brier']-rows[-2]['risk_brier']))


for split in ['self','test','replication','self_all']:
    compare(300000,split)
for k in range(50000,300001,50000):
    for split in ['devself','dev']:
        compare(k,split)
pd.DataFrame(rows).to_csv(root/'scores.csv',index=False)
delta = pd.DataFrame(paired)
delta.to_csv(root/'paired.csv',index=False)
print(delta.loc[delta.step.eq(300000)].to_string(index=False))
