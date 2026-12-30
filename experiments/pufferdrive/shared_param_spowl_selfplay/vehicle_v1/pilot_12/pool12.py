"""Paired spatial probes, no policy optimization. Only Pilot08 training-pool snapshots."""
from copy import deepcopy
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from segment12 import s, OUT

DEST=OUT.parent/'pool'
ROOT=s.P08/'data'


def data():
    rows=[]
    for f in sorted(ROOT.glob('base???.npz')):
        with np.load(f) as b:
            x=b['anchors'];end=b['end'];y=b['y']
            step=end[:,None]*np.arange(8)//8
            i,j=np.where(np.diff(step,axis=1,prepend=-1)>0)
            ticks=step[i,j]
            t=x[i,j]
            event=np.where((end[i]-ticks<=10)&np.isin(y[i],[1,2]),y[i],0)
            a=b['anchor_a'][i,j]
            assert np.array_equal(a,b['act'][i,ticks])
            rows.append((b['mid'][i],ticks,t,a,event))
    ids,step,x,a,event=map(np.concatenate,zip(*rows))
    assert set(ids)==s.trainids.union(s.devids)
    dev=np.isin(ids,s.devids)
    # Ego center to the nearest visible ROAD_EDGE line segment, using only the current map tokens.
    dist=[]
    for pos in range(0,len(x),1024):
        road=x[pos:pos+1024,225:1121].reshape(-1,128,7)
        p=road[:,:,:2]*50
        u=road[:,:,4:6]
        half=road[:,:,2]*100
        q=np.sum(p*u,axis=-1).clip(-half,half)
        delta=np.linalg.norm(p-q[:,:,None]*u,axis=-1)
        dist.append(np.where(road[:,:,6]==2,delta,np.inf).min(1))
    return ids,step,x,a,event.astype(np.int64),np.concatenate(dist),dev


def features(net,x,pool):
    ego=net.ego_encoder(x[:,:8])
    partners=net.partner_encoder(x[:,8:225].reshape(-1,31,7)).max(1).values
    r=x[:,225:1121].reshape(-1,128,7)
    typ=(r[:,:,6:]==torch.arange(7,device=x.device)).to(x.dtype)
    roads=net.road_encoder(torch.cat([r[:,:,:6],typ],-1))
    if pool=='max':
        road=roads.max(1).values
    else:
        # Four 16-dimensional heads. No extra weights, same padding convention.
        tokens=roads.reshape(-1,128,4,16)
        logits=(tokens*ego.reshape(-1,1,4,16)).sum(-1)/4
        road=(tokens*logits.softmax(1).unsqueeze(-1)).sum(1).flatten(1)
    return F.relu(net.shared_embedding(torch.cat([ego,road,partners],-1)))


def run(data,device,seed,task,pool,smoke):
    ids,step,obs,act,event,dist,dev=data
    torch.manual_seed(seed)
    net=deepcopy(s.net).requires_grad_(True)
    for layer in net.modules():
        if isinstance(layer,(nn.Linear,nn.LayerNorm)):layer.reset_parameters()
    net=net.to(device)
    geo=task=='distance'
    head=nn.Sequential(nn.Linear(256 if geo else 258,128),nn.Mish(),nn.Linear(128,1 if geo else 3)).to(device)
    pars=[*net.parameters(),*head.parameters()]
    opt=torch.optim.Adam(pars,lr=.0003)
    valid=np.isfinite(dist) if geo else np.ones(len(ids),bool)
    train=np.flatnonzero(~dev&valid)
    test=np.flatnonzero(dev&valid)
    if smoke:train,test=train[:256],test[:256]
    rng=np.random.default_rng(seed)
    x,a,y=[torch.as_tensor(z,device=device) for z in (obs,act,np.log1p(dist) if geo else event)]
    if smoke:
        torch.testing.assert_close(features(net,x[:128],'max'),net.encode_observations(x[:128,:1121]),rtol=0,atol=0)
    def predict(ix):
        v=features(net,x[ix],pool)
        return head(v if geo else torch.cat([v,a[ix]],-1))
    for _ in range(1 if smoke else 8):
        for ix in torch.as_tensor(rng.permutation(train),device=device).split(256):
            v=predict(ix)
            loss=F.mse_loss(v[:,0],y[ix]) if geo else F.cross_entropy(v,y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(pars,20.,error_if_nonfinite=True)
            opt.step()
    with torch.no_grad():
        logits=torch.cat([predict(i) for i in torch.as_tensor(test,device=device).split(256)])
        if geo:
            pred=torch.expm1(logits[:,0])
            error=(pred-torch.as_tensor(dist[test],device=device)).abs()
            score=error.mean()
        else:
            pred=logits.softmax(1)
            error=F.cross_entropy(logits,y[test],reduction='none')
            score=error.mean()
        assert torch.isfinite(score)
        print(seed,task,pool,len(train),len(test),sum(p.numel() for p in pars),float(score),flush=True)
        if not smoke:
            path=DEST/f'{task}_{pool}_{seed}.npz'
            with path.open('xb') as f:
                np.savez_compressed(f,mid=ids[test],tick=step[test],target=dist[test] if geo else event[test],
                                    pred=pred.cpu().numpy(),loss=error.cpu().numpy())


if __name__=='__main__':
    smoke='--smoke' in sys.argv
    device='cuda:0'
    torch.set_float32_matmul_precision('highest')
    DEST.mkdir(exist_ok=True)
    d=data()
    for seed in ([909] if smoke else [909,910,911]):
        for task in ('distance','event'):
            for pool in ('max','query'):
                run(d,device,seed,task,pool,smoke)
