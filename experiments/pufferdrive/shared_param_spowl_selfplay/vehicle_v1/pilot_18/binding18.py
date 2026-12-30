"""Attribute actual step reductions to recorded limit violations, without another policy update."""
import torch
from pathlib import Path
from pilot_09_policy_keep.core09 import get,table
ROOT=Path(__file__).resolve().parent/'formal'
names=['mae_u','mae_s','p6','v6','yaw6','abs_bias']
rows=[]
for arm in 'CD':
    for block in range(1,10):
        v=get(ROOT/arm/f'moves{block}.pt')
        _,raw,cap,_=v.unbind(1)
        active=(raw>cap).any(1)
        n=active.sum(1)
        data=dict(arm=arm,block=block,reduced=int((n>0).sum()),multiple=int((n>1).sum()),
                  longitudinal_only=int(((n>0)&~active[:,[1,2,4,5]].any(1)).sum()),
                  steering_or_bias=int(active[:,[1,5]].any(1).sum()))
        for i,k in enumerate(names):
            data[k]=int(active[:,i].sum())
            data[k+'_alone']=int((active[:,i]&(n==1)).sum())
        rows.append(data)
table(ROOT/'binding.csv',rows)
for arm in 'CD':
    print(arm,{k:sum(x[k] for x in rows if x['arm']==arm) for k in rows[0] if k not in ['arm','block']})
