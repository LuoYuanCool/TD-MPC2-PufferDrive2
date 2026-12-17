"""CPU-only environment. Historical code lives on the project disk, C_v12 data on the data disk."""
from pathlib import Path
import os, sys, json
OUT=Path(__file__).resolve().parent
PROJ=Path('/home/liangshuang/tdmpc2')
EXP=PROJ/'experiments/pufferdrive/shared_param_spowl_selfplay'
sys.path[:0]=[str(OUT.parent),str(PROJ/'tdmpc2'),str(EXP)]
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.nice(0)>=15
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
import inputs
import network,tail
from measure import ap
NBOOT=20000
SEED=1213
GROUPS=[('D1',300000),('D1',100000),('D1',200000)]+[(g,300000) for g in ('B1','B2','D2','B3','D3')]
def save(frame,path):
    temp=path.with_suffix('.partial')
    frame.to_csv(temp,index=False,float_format='%.12g')
    temp.replace(path)
def weights():
    # Same draws for every model. 256 scenes, no independent vehicle/frame sampling.
    rng=np.random.default_rng(SEED)
    j=rng.integers(256,size=(NBOOT,256),dtype=np.int32)
    return np.bincount((j+256*np.arange(NBOOT,dtype=np.int32)[:,None]).ravel(),
                        minlength=NBOOT*256).reshape(NBOOT,256).astype(float)
def aggregate(ix,x):
    return np.bincount(ix,weights=x,minlength=256)
def interval(r,key,point,draw):
    r[key]=point
    r[key+'_low'],r[key+'_high']=np.nanquantile(draw,(.025,.975))
def rank_scores(ix,q,y,w):
    # Collapsed precision at positive ranks including ties, exact cluster-resampled AP.
    keys=np.unique(q[y])
    b=np.searchsorted(keys,q,side='right')
    m=len(keys)
    totals=np.zeros((256,m+1))
    np.add.at(totals,(ix,b),1.)
    ranks=totals[:,1:][:,::-1].cumsum(1)
    positive=np.zeros((256,m))
    np.add.at(positive,(ix[y],m-b[y]),1.)
    out=[]
    for i in range(0,len(w),500):
        h=w[i:i+500]
        hits=h@positive
        precision=hits.cumsum(1)/np.maximum(1,h@ranks)
        n=hits.sum(1)
        out.append((hits*precision).sum(1)/np.where(n>0,n,np.nan))
    return np.concatenate(out)
