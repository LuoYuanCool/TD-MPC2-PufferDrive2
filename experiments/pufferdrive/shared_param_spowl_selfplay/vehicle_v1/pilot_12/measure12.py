"""Cluster resampling by scene, then average paired model seeds. No independent evaluation data."""
import numpy as np
from pathlib import Path
import csv

base=Path(__file__).resolve().parent/'runs/scene_study'


def compare(p,name,ids,left,right,mask):
    _,index=np.unique(ids[mask],return_inverse=True)
    n=np.bincount(index)
    vals=np.stack([left,right])[:,:,mask].mean(1)
    d=np.bincount(index,weights=vals[1]-vals[0])
    rng=np.random.default_rng(20261119)
    samples=[]
    for _ in range(100):
        draws=rng.integers(len(n),size=(200,len(n)))
        samples.extend(d[draws].sum(1)/n[draws].sum(1))
    lo,hi=np.percentile(samples,[2.5,97.5])
    a,b=vals.mean(1)
    print(name,len(index),len(n),*[round(v,5) for v in (a,b,b-a,lo,hi)])
    p.append(dict(metric=name,n=len(index),maps=len(n),reference=a,alternative=b,delta=b-a,low95=lo,high95=hi))


def save(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def advantage():
    dst=base/'advantage'
    rows=[]
    v=[]
    for kind in ('absolute','relative'):
        seeds=[]
        for seed in [909,910,911]:
            with np.load(dst/f'{kind}_{seed}.npz') as data:
                ids=data['mid']
                labels=data['labels']
                x=data['action']
                if v or seeds:
                    assert np.array_equal(ids,ref) and np.array_equal(labels,old) and np.array_equal(x,orig)
                ref,old,orig=ids,labels,x
                y=(labels[:,1]==0).astype(float)-(labels[:,0]==0)
                risk=np.isin(labels[:,1],[1,2]).astype(float)-np.isin(labels[:,0],[1,2])
                p=data['pred']
                seeds.append(np.stack([p[:,0]*y>0,data['direction']*y>0,(p[:,0]-y)**2,p[:,1]*risk>0]))
        v.append(np.stack(seeds))
    a,b=v
    grid=np.isin(x[:,1],[-1,0,1]).all(1)
    turn=np.abs(x[:,1,1]-x[:,0,1])>np.abs(x[:,1,0]-x[:,0,0])
    for name,mask in [('changed',y!=0),('gain',y>0),('loss',y<0),('turn_dominant',(y!=0)&turn),
                      ('grid',(y!=0)&grid),('random',(y!=0)&~grid)]:
        compare(rows,name+'_rank',ids,a[:,0],b[:,0],mask)
        compare(rows,name+'_slope',ids,a[:,1],b[:,1],mask)
    compare(rows,'mse',ids,a[:,2],b[:,2],np.ones(len(y),bool))
    compare(rows,'mse_no_change',ids,a[:,2],b[:,2],y==0)
    compare(rows,'risk_rank',ids,a[:,3],b[:,3],risk!=0)
    save(dst/'score_comparison.csv',rows)


def pool():
    dst=base/'pool'
    rows=[]
    for task in ('distance','event'):
        values=[]
        for kind in ['max','query']:
            seeds=[]
            for seed in [909,910,911]:
                with np.load(dst/f'{task}_{kind}_{seed}.npz') as d:
                    ids=d['mid']
                    target=d['target']
                    if values or seeds:
                        assert np.array_equal(ids,orig) and np.array_equal(target,old) and np.array_equal(d['tick'],tick)
                    orig,old,tick=ids,target,d['tick']
                    if task=='event':
                        pred=d['pred']
                        brier=(1-pred[:,0]-(target!=0))**2
                        edge=(pred[:,2]-(target==2))**2
                        seeds.append(np.stack([d['loss'],brier,edge]))
                    else:seeds.append(d['loss'][None,:])
            values.append(np.stack(seeds))
        a,b=values
        compare(rows,task,ids,a[:,0],b[:,0],np.ones(len(ids),bool))
        if task=='distance':
            compare(rows,'near',ids,a[:,0],b[:,0],target<5)
        else:
            compare(rows,'accident_brier',ids,a[:,1],b[:,1],target>=0)
            compare(rows,'offroad_brier',ids,a[:,2],b[:,2],target>=0)
    save(dst/'pool_comparison.csv',rows)


if __name__=='__main__':
    import sys
    if 'adv' in sys.argv:advantage()
    if 'pool' in sys.argv:pool()
