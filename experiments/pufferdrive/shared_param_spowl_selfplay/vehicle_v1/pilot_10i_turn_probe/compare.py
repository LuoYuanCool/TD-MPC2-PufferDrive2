"""Audit the saved supervised inputs and Actor heads. No optimization or sampling of new actions."""
import csv, sys
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parent
p10=root.parent/'pilot_10_retention'
sys.path.insert(0,str(p10))
from core09 import get,mu
nref=len(get(p10/'data/cache.pt')['ref'])
torch.set_grad_enabled(False)
result=[]
summary=[]
for seed in (909,910,911):
    folder=p10/f'I{seed}'
    net=[get(p10/f'G{seed}/actor.pt')['head']]+[get(folder/f'round{i}.pt')['head'] for i in range(1,7)]
    for j in range(6):
        b=get(folder/f'data{j}.pt')
        a=b['act'].numpy()
        n=len(a)
        # Same order of draws as fit10.update, including the 64 old reference indices.
        count=np.zeros(n,int)
        for step in range(1025+j*256,1025+(j+1)*256):
            rng=np.random.default_rng(seed*100000+step)
            rng.integers(nref,size=64)
            count+=np.bincount(rng.integers(n,size=64),minlength=n)
        raw=np.stack([mu(b['demo'],net[q]).numpy() for q in [j,j+1,6]])
        pred=np.tanh(raw)
        summary.append([seed,j+1,n,int(count.min()),int(count.sum())])
        # Extra successes are appended after ordinary repair examples, ordered by rank per 40 maps.
        extra=b['extra']
        start=n-sum(r['length'] for r in extra if r['selected'])
        for part in range(0,len(extra),40):
            for r in sorted(extra[part:part+40],key=lambda r:r['selected']):
                rank=r['selected']
                if not rank:continue
                mid=r['map_id']
                rng=np.random.default_rng([seed,mid,j//3])
                rng.permutation(3)
                label=rng.uniform(-1,1,(rank,2))[-1].astype(np.float32)
                length=r['length']
                dur=(3,6,10,15)[(rank-1)//3]
                # Teacher release, when present, is the one frame beyond the commanded duration.
                used=min(length,dur)
                idx=slice(start,start+used)
                assert np.all(a[idx]==label)
                rec=dict(seed=seed,stage=j+1,map_id=mid,t=r['t'],duration=dur,frames=used,draws=count[idx].sum(),
                         label_acc=label[0],label_steer=label[1])
                for idx0,(name,val) in enumerate(zip(['before','after','final'],pred)):
                    logit=raw[idx0,idx]*2
                    rec[name+'_bce']=(np.logaddexp(0,logit)-logit*((label+1)/2)).sum()
                    rec[name+'_acc0']=val[start,0]
                    rec[name+'_steer0']=val[start,1]
                    err=val[idx]-label
                    rec[name+'_mae_acc']=abs(err[:,0]).mean()
                    rec[name+'_mae_steer']=abs(err[:,1]).mean()
                    rec[name+'_sse']=(err**2).sum()
                    rec[name+'_first_mae']=abs(err[0]).mean()
                result.append(rec)
                start+=length
        assert start==n
with (root/'fit_exact.csv').open('x',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(result[0]))
    wr.writeheader()
    wr.writerows(result)
print(len(result),'segments; nref, total frames, min appearances, total draws',nref,sum(x[2] for x in summary),min(x[3] for x in summary),sum(x[4] for x in summary))
