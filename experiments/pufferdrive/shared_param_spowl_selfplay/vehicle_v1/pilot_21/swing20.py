"""Exploratory fixed-map trajectories. Separate from the preregistered endpoints."""
import numpy as np
from cohorts17 import read,key,write
from locate import root
ref=list(map(key,read(root/'eval/rosters/dev.csv')))
assert len(set(ref))==len(ref)==768
out=[];base=[]
for a in ['D','H']:
    Y=[]
    for k in range(50000,140001,10000):
        rows=read(root/'dev'/a/f'{k}.csv')
        assert list(map(key,rows))==ref
        y=np.array([int(r['y']) for r in rows])
        ok=y==0;cr=(y==1)|(y==2)
        t=dict(arm=a,k=k,safe=ok.sum(),accident=cr.sum(),timeout=(y==3).sum(),gained='',lost='',lost_crash='',delta='')
        if Y:
            prev=Y[-1]==0
            t.update(gained=(ok&~prev).sum(),lost=(~ok&prev).sum(),lost_crash=(cr&prev).sum(),delta=ok.sum()-prev.sum())
        Y.append(y);out.append(t)
    y=np.stack(Y,1)
    for j in [0,5]:
        v=y[:,j:];ok=v==0;cr=np.isin(v,[1,2])
        downs=ok[:,:-1]&~ok[:,1:]
        ups=~ok[:,:-1]&ok[:,1:]
        lost=(y[:,5]==0)&(y[:,7]!=0)
        base.append(dict(arm=a,start=50000+j*10000,end=140000,
            avg_abs=np.abs(np.diff(ok.sum(0))).mean(),avg_abs_crash=np.abs(np.diff(cr.sum(0))).mean(),
            passed=ok.all(1).sum(),switches=(downs|ups).sum(),distinct_flip=(downs|ups).any(1).sum(),
            previous_success=ok[:,:-1].sum(),drops=downs.sum(),drops_crash=(downs&cr[:,1:]).sum(),
            loss_100_120=lost.sum(),back_by140=(lost&ok[:,-1]).sum(),drops_perc=100*downs.sum()/ok[:,:-1].sum()))
write(root/'extra_50_140.csv',out)
write(root/'extra_50_140_summary.csv',base)
for r in base:print(r)
