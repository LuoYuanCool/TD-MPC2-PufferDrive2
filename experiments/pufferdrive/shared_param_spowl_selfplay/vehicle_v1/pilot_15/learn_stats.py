"""Map-clustered train-side mechanism contrasts on selected segments only."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent/'out'
rng=np.random.default_rng(15010)
def read(p):
    return pd.read_csv(str(p)+'.csv')
def interval(x):
    return np.percentile(x[rng.integers(len(x),size=(5000,len(x)))].mean(1)*100,[2.5,97.5])
def samples(name):
    path=out/name
    data=read(path/'chosen').set_index('map_id')
    p=read(path/'prefix')
    p['arm']='A'
    p['method']='exact'
    auto=p[p.k==0].copy()
    auto['method']='auto'
    free=p[p.k==p['T']].copy()
    free['method']='free'
    allrows=pd.concat([p,auto,free]+[read(path/f'{a}_learn') for a in 'BCDE'])
    rows=[]
    for arm,t in allrows.groupby('arm'):
        for mid,group in t.groupby('map_id'):
            d=data.loc[mid]
            row={k:d[k] for k in ['scenario_id','track_id','start','T','teacher','orig','allfail','hand','initial_distance','bearing_deg']}
            row.update(parent=name,arm=arm,map_id=mid)
            exact=group[group.method=='exact'].set_index('k').y
            for mode in ['auto','free']:
                q=group[group.method==mode].iloc[0]
                row[mode]=int(q.y)
                if mode=='auto':
                    row['entered']=int(q.end>d.start)
                    row['gap']=q.goal_vector_gap if arm!='A' else 0.
                    row['speed_gap']=q.speed_gap if arm!='A' else 0.
            for k in [1,3,6,10,15]:
                row['k'+str(k)]=exact.loc[k] if k<=d['T'] else np.nan
            row.update(entry=exact.loc[0],full=exact.loc[d['T']],half=exact.loc[d['T']//2])
            rows.append(row)
    return pd.DataFrame(rows)
parents=sys.argv[1:]
allrows=pd.concat([samples(p) for p in parents])
allrows.to_csv(out/'learn_maps.csv',index=False)
scores=[];pairs=[]
panels=[(p,allrows[allrows.parent==p]) for p in parents]+[('pooled',allrows)]
for name,t in panels:
    subsets={'all':t.start>=0,'t0':t.start==0,'later':t.start>0,'handoff':t.hand==1,'completed':t.hand==0,
          'allfail':t.allfail==1,'turn':(t.initial_distance<100)&(t.bearing_deg.abs()>=25),
          'long':t.initial_distance>=100,'timeout':t.orig==3,'incident':t.orig.isin([1,2])}
    for group,mask in subsets.items():
        x=t[mask]
        if not len(x):continue
        for arm,a in x.groupby('arm'):
            values=dict(parent=name,group=group,arm=arm,maps=a.map_id.nunique(),n=len(a),
                        entered=a.entered.sum(),gap=a.gap.median(),speed_gap=a.speed_gap.median())
            for k in ['auto','entry','free','full','k1','k3','k6','k10','k15','half']:
                values[k]=(a[k]==0).sum()
                values[k+'_n']=a[k].notna().sum()
            for y in [1,2,3]:values['auto'+str(y)]=a.auto.eq(y).sum()
            for e,f in [('entry','auto'),('full','entry'),('full','free')]:
                values[e+'_'+f+'_gain']=((a[e]==0)&(a[f]!=0)).sum()
                values[e+'_'+f+'_loss']=((a[e]!=0)&(a[f]==0)).sum()
            scores.append(values)
        for k in ['auto','entry','free','full','half']:
            v=(x.pivot(index=['map_id','parent'],columns='arm',values=k)==0).astype(int)
            for lhs,rhs in ['BA','DA','CB','DB','DC','DE']:
                d=v[lhs]-v[rhs]
                m=d.groupby(level=0).mean().to_numpy()
                lo,hi=interval(m)
                pairs.append(dict(parent=name,group=group,metric=k,comparison=lhs+'-'+rhs,maps=len(m),n=len(d),
                       rescued=sum(d>0),lost=sum(d<0),net=d.sum(),pp=m.mean()*100,lo=lo,hi=hi))
pd.DataFrame(scores).to_csv(out/'learn_scores.csv',index=False)
pd.DataFrame(pairs).to_csv(out/'learn_pairs.csv',index=False)
