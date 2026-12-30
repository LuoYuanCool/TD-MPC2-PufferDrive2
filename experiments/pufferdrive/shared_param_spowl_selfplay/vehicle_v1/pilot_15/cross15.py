"""Fixed I909 teachers, vary only the downstream parent. Estimated separately from discovery."""
import numpy as np
import pandas as pd
from pathlib import Path
out=Path(__file__).resolve().parent/'out'
parents=['I909','I910','I911']
p=None
for name in parents:
    t=pd.read_csv(out/'I909'/('prefix.csv' if name=='I909' else name+'.csv')).set_index(['map_id','scenario_id','track_id','k'])
    if p is None:p=t[['T','teacher','orig']].copy()
    assert t.index.equals(p.index)
    p[name]=t.y.eq(0).astype(int)
    p[name+'_y']=t.y
    p[name+'_d']=p[name].groupby('map_id').diff()
p.to_csv(out/'cross_prefix.csv')
p=p.reset_index()
outcomes=[]
rng=np.random.default_rng(15007)
def summarize(key,names,x):
    z=x.groupby(p.map_id.loc[x.index]).mean().to_numpy()
    lo,hi=np.percentile(z[rng.integers(len(z),size=(5000,len(z)))].mean(1),[2.5,97.5])
    outcomes.append(dict(metric=key,models=names,maps=len(z),n=len(x),count=x.sum(),rate=x.mean(),map_mean=z.mean(),lo=lo,hi=hi))
for names in [parents[:2],parents[::2],parents]:
    label='/'.join(names)
    for key,sub in [('start',p.k==0),('end',p.k==p['T']),('interior',(p.k>0)&(p.k<p['T'])),('all',p.k>=0)]:
        summarize(key,label,p.loc[sub,names].nunique(axis=1)>1)
    d=p.loc[p.k>0,[name+'_d' for name in names]]
    diff=d.nunique(axis=1)>1
    summarize('different_delta',label,diff)
    summarize('any_nonzero',label,d.abs().max(axis=1)>0)
    summarize('opposite_delta',label,(d.max(axis=1)==1)&(d.min(axis=1)==-1))
    summarize('unanimous_positive',label,d.min(axis=1)==1)
pd.DataFrame(outcomes).to_csv(out/'cross_rates.csv',index=False)
a=pd.concat([pd.read_csv(out/name/'mean.csv').assign(parent=name) for name in parents],ignore_index=True)
a['failed']=a.avg_y.ne(0)
a['conflict']=a.accel_opposite.astype(bool)|a.steer_opposite.astype(bool)
rows=[]
for name,t in [('pooled',a)]+list(a.groupby('parent')):
    for sub,x in [('all',t),('opposite',t[t.conflict]),('accel',t[t.accel_opposite==1]),('steer',t[t.steer_opposite==1])]:
        rows.append(dict(parent=name,subset=sub,maps=x.map_id.nunique(),states=len(x.drop_duplicates(['parent','map_id','start'])),n=len(x),
                     lost=x.failed.sum(),loss_maps=x.loc[x.failed,'map_id'].nunique(),acc_gap=(x.avg_acc-x.a0).abs().mean(),
                     steer_gap=(x.avg_steer-x.s0).abs().mean()))
pd.DataFrame(rows).to_csv(out/'mean_summary.csv',index=False)
