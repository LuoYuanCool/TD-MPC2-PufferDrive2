"""Pair on scene + map + track. Seeds are matched continuations of the existing I models."""
import numpy as np
from results12 import BASE,VEHICLE,read,write,identity,bootstrap

root=BASE.parent/'scene_study'
src=VEHICLE/'pilot_10_retention'
folder=root/'segments'
arms=('parent','mean','top','axis')
seeds=(909,910,911)
scores=[]; deltas=[]
for split in ('train','dev','holdout','replication'):
    for seed in seeds:
        for arm in arms:
            if arm=='parent' and split in ('holdout','replication'):
                path=src/split/f'I{seed}.csv'
            else:
                path=folder/str(seed)/f'{arm}_{split}.csv'
            rows=read(path)
            keys=list(map(identity,rows))
            y=np.array([int(r['outcome']) for r in rows])
            if arm=='parent':
                ref=y
                previous=keys
            assert previous==keys and len(keys)==len(set(keys))
            counts=np.bincount(y,minlength=4)
            scores.append(dict(split=split,seed=seed,arm=arm,n=len(y),safe=counts[0],collision=counts[1],
                offroad=counts[2],timeout=counts[3],safe_pct=100*(y==0).mean(),gained=sum((ref!=0)&(y==0)),
                lost=sum((ref==0)&(y!=0)),delta_pp=100*((y==0).mean()-(ref==0).mean())))
    if split=='train': continue
    meta=read(root/'geometry.csv' if split=='dev' else src/split/'angles.csv')
    keys=list(map(identity,meta))
    a=np.abs([float(r['bearing_deg']) for r in meta])
    d=np.array([float(r['initial_distance']) for r in meta])
    scenes=np.array([k[1] for k in keys])
    table=[]
    for arm in arms:
        runs=[]
        for seed in seeds:
            p=(src/split/f'I{seed}.csv' if arm=='parent' and split!='dev'
               else folder/str(seed)/f'{arm}_{split}.csv')
            x=read(p)
            assert list(map(identity,x))==keys
            runs.append(np.array([int(t['outcome']) for t in x]))
        table.append(np.stack(runs,axis=1))
    result=np.stack(table,axis=2)
    paired=[]
    for k,r,v in zip(keys,meta,result):
        paired.append(dict(**r,**{f'{arm}_{s}':v[i,j] for i,s in enumerate(seeds) for j,arm in enumerate(arms)}))
    write(folder/f'paired_{split}.csv',paired)
    for name,m in [('all',d>=0),('short_large',(d<100)&(a>=25)),('short_small',(d<100)&(a<25)),('long',d>=100)]:
        # Average the matched seeds within each scenario before resampling scenes.
        vals=result[m]
        per_scene=(vals==0).mean(1)
        # summary11.bootstrap counts integer outcomes, so sum all three seeds and divide after resampling.
        boot=bootstrap((vals==0).sum(1),scenes[m])/len(seeds)
        for j,arm in enumerate(arms):
            diff=100*(per_scene[:,j]-per_scene[:,0])
            lo,hi=np.percentile(100*(boot[:,j]-boot[:,0]),[2.5,97.5])
            delta=np.bincount(vals[:,:,j].ravel(),minlength=4)-np.bincount(vals[:,:,0].ravel(),minlength=4)
            row=dict(split=split,subset=name,arm=arm,n=int(m.sum()),safe_pct=100*per_scene[:,j].mean(),
                delta_pp=diff.mean(),low95=lo,high95=hi,delta_collision=delta[1],delta_offroad=delta[2],
                delta_timeout=delta[3],gained=sum(((vals[:,:,0]!=0)&(vals[:,:,j]==0)).ravel()),
                lost=sum(((vals[:,:,0]==0)&(vals[:,:,j]!=0)).ravel()),
                solved_from_all_failed=sum((vals[:,:,0]!=0).all(1)&(vals[:,:,j]==0).any(1)),
                lost_from_all_safe=sum((vals[:,:,0]==0).all(1)&(vals[:,:,j]!=0).any(1)))
            deltas.append(row)
            if name=='all':
                print(split,arm,'safe by seed',(vals[:,:,j]==0).sum(0),'%, delta pp, 95% CI',np.round([row['safe_pct'],diff.mean(),lo,hi],3))
write(folder/'scores.csv',scores)
write(folder/'deltas.csv',deltas)
