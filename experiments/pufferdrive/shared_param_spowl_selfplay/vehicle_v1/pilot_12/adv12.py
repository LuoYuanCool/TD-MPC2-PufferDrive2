"""Frozen 350K action-value experiment. Only H=1 labels have the same suffix for both actions."""
import numpy as np
import torch
from torch import nn
from segment12 import s,OUT

DEST=OUT.parent/'advantage'


def batches(split):
    d=s.P08/f'data/{split}.npz'
    with np.load(d) as f:
        ix=f['h']==1
        obs=f['x'][ix]
        actions=np.stack([f['actor'][ix],f['plan'][ix]],1)
        labels=np.stack([f['yr'][ix],f['y'][ix]],1)
        mid=f['mid'][ix]
    assert set(mid)<=(s.trainids if split=='train' else set(s.devids))
    z=s.emb(obs)
    # Dimension 0 is safe arrival, dimension 1 any incident, dimension 2 clean timeout.
    y=np.stack([labels==0,np.isin(labels,[1,2]),labels==3],-1)
    assert (y.sum(-1)==1).all()
    a=torch.from_numpy(actions)
    assert (s.pi(z,s.m)-a[:,0]).abs().mean()<1.e-4
    return z,a,torch.from_numpy(y).float(),mid,labels


def diff(t):
    return t[:,1]-t[:,0]


def run(seed,kind,train,dev):
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(546,256),nn.Mish(),nn.Linear(256,256),nn.Mish(),nn.Linear(256,3),nn.Softmax(-1))
    opt=torch.optim.Adam(model.parameters(),lr=.0003)
    z,a,y,_,_=train
    def value(x,u):
        return model(torch.cat([x[:,None].expand(-1,2,-1),u],-1))
    rng=np.random.default_rng(seed)
    for _ in range(8):
        for i in torch.from_numpy(rng.permutation(len(z))).split(256):
            error=value(z[i],a[i])-y[i]
            # Identical models, actions and labels. Only the loss changes.
            loss=(diff(error).square().mean()/2 if kind=='relative' else error.square().mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),20.,error_if_nonfinite=True)
            opt.step()
    saved=DEST/f'{kind}_{seed}.pt'
    assert not saved.exists()
    s.save(saved,dict(state=model.state_dict(),seed=seed,loss=kind,epochs=8))
    model.load_state_dict(s.get(saved)['state'])
    z,a,y,mid,labels=dev
    a=a.clone().requires_grad_()
    pred=value(z,a)
    gradient=torch.autograd.grad(pred[:,0,0].sum(),a)[0][:,0]
    slope=(gradient*diff(a)).sum(1)
    d=diff(pred)
    target=diff(y)
    assert torch.isfinite(d).all() and torch.isfinite(slope).all()
    with (DEST/f'{kind}_{seed}.npz').open('xb') as f:
        np.savez_compressed(f,mid=mid,labels=labels,action=a.detach().numpy(),pred=d.detach().numpy(),
                            grad=gradient.numpy(),direction=slope.detach().numpy())
    q=target[:,0]!=0
    print(seed,kind,'dev',len(mid),'flips',int(q.sum()),'correct',int((target[:,0]*d[:,0]>0).sum()),
          'slope',int((target[:,0]*slope>0).sum()),'MSE',float((target[:,0]-d[:,0]).detach().square().mean()),flush=True)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    train=batches('train')
    dev=batches('dev')
    assert set(train[3]).isdisjoint(dev[3])
    print('train/dev',len(train[0]),len(dev[0]),flush=True)
    for seed in (909,910,911):
        for kind in ('absolute','relative'):
            run(seed,kind,train,dev)
