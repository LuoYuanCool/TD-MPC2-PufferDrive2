from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent/'out'
rng=np.random.default_rng(15012)
def ci(x):
    x=np.asarray(x)
    return np.percentile(np.hstack([x[rng.integers(len(x),size=(100,len(x)))].mean(1) for _ in range(50)]),[2.5,97.5])
p=pd.concat([pd.read_csv(out/n/'phase.csv') for n in ['I909','I910','I911']])
rows=[]
for (width,group),s in pd.concat([p.assign(group=p.phase),p.assign(group='threat_'+p.threat.astype(str))]).groupby(['width','group']):
    x=s.groupby('map_id').positive.mean()
    lo,hi=ci(x)
    rows.append(dict(width=width,group=group,n=len(s),positive=s.positive.sum(),maps=len(x),mean=x.mean(),lo=lo,hi=hi))
pd.DataFrame(rows).to_csv(out/'phase.csv',index=False)
folder=out/'I909/keep'
keys=['map_id','scenario_id','track_id','y','chosen']
a=pd.read_csv(folder/'D.csv').set_index(keys)
b=pd.read_csv(folder/'detached.csv').set_index(keys)
assert a.index.equals(b.index)
v=a.reset_index()[keys]
v['D']=a.new_y.values
v['off']=b.new_y.values
scores=[]
for group,mask in [('all',v.y>=0),('chosen',v.chosen==1),('other_fail',(v.chosen==0)&(v.y!=0)),('old_success',v.y==0)]:
    t=v[mask]
    for new,ref in [('D','y'),('off','y'),('off','D')]:
        gain=t[new].eq(0)&t[ref].ne(0)
        lost=t[new].ne(0)&t[ref].eq(0)
        d=gain.astype(int)-lost.astype(int)
        risk=t[new].isin([1,2]).astype(int)-t[ref].isin([1,2]).astype(int)
        lo,hi=ci(d)
        l2,h2=ci(risk)
        scores.append(dict(group=group,n=len(t),arm=new,ref=ref,safe=t[new].eq(0).sum(),collision=t[new].eq(1).sum(),
                     road=t[new].eq(2).sum(),timeout=t[new].eq(3).sum(),gained=gain.sum(),lost=lost.sum(),net=d.sum(),
                     pp=d.mean()*100,lo=lo*100,hi=hi*100,risk_pp=risk.mean()*100,risk_lo=l2*100,risk_hi=h2*100))
pd.DataFrame(scores).to_csv(out/'keep_pairs.csv',index=False)
with np.load(folder.parent/'pred.npz') as q,np.load(folder.parent/'plan.npz') as plan:
    mask=np.arange(40)<plan['n'][:,None]
    e=lambda a:np.abs(q['target']-a).mean(-1)
    rows=[]
    for tag,m in [('key',mask&(plan['credit']>0)),('full',mask),('first',mask&(np.arange(40)==0))]:
        diff=e(np.load(folder/'pred.npy'))-e(q['D'])
        good=m.any(1)
        delta=(diff*m).sum(1)[good]/m[good].sum(1)
        lo,hi=ci(delta)
        rows.append(dict(subset=tag,n=len(delta),delta=delta.mean(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(out/'keep_fit.csv',index=False)
