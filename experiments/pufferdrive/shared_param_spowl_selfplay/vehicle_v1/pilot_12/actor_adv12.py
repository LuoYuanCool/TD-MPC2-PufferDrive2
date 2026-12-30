"""Single offline policy-improvement step from 350K. Fixed score networks, paired sampling."""
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from segment12 import s, P10, evaluate
from adv12 import DEST,batches


def critic(seed,kind):
    net=nn.Sequential(nn.Linear(546,256),nn.Mish(),nn.Linear(256,256),nn.Mish(),nn.Linear(256,3),nn.Softmax(-1))
    net.load_state_dict(s.get(DEST/f'{kind}_{seed}.pt')['state'])
    return net.requires_grad_(False).eval()


def projected_loss(mu,grad):
    # Unit step on a linearized score with quadratic action cost. The target has no policy gradients.
    target=(mu.detach().tanh()+grad).clamp(-1.,1.)
    return F.binary_cross_entropy_with_logits(2*mu,(target+1)/2,reduction='none').sum(1).mean()


def update(z,ref,goal,seed,kind,projected):
    q=critic(seed,kind)
    actor={k:p.clone().requires_grad_(True) for k,p in s.head(s.m).items()}
    opt=torch.optim.Adam(actor.values(),lr=3e-5)
    rng=np.random.default_rng(seed)
    for _ in range(256):
        x=z[rng.integers(len(z),size=64)]
        j=rng.integers(len(ref),size=64)
        mu=s.mu(x,actor)
        action=mu.tanh()
        score=q(torch.cat([x,action],-1))[:,0]
        if projected:
            g=torch.autograd.grad(score.sum(),action)[0]
            improve=projected_loss(mu,g)
        else:
            improve=-score.mean()
        keep=F.binary_cross_entropy_with_logits(2*s.mu(ref[j],actor),(goal[j]+1)/2)
        opt.zero_grad(set_to_none=True)
        ((improve+32*keep)/33).backward()
        nn.utils.clip_grad_norm_(list(actor.values()),1.,error_if_nonfinite=True)
        opt.step()
    return {k:v.detach() for k,v in actor.items()}


def main():
    projected='--projected' in sys.argv
    out=DEST/'projected' if projected else DEST
    out.mkdir(exist_ok=True)
    ids=s.devids
    orig=evaluate(ids,'dev',s.m)
    baseline=np.array([r['outcome'] for r in orig])
    with np.load(s.DEV) as f:np.testing.assert_array_equal(f['baseline'],baseline)
    s.table(out/'base_dev.csv',orig)
    train=batches('train')[0]
    ref=s.get(P10/'data/cache.pt')['ref']
    goal=torch.cat([s.pi(x,s.m) for x in ref.split(512)])
    records=[]
    for seed in (909,910,911):
        for kind in ('absolute','relative'):
            file=out/f'actor_{kind}_{seed}.pt'
            assert not file.exists()
            actor=update(train,ref,goal,seed,kind,projected)
            s.save(file,dict(head=actor,source='350K',seed=seed,updates=256,loss=kind,keep=32,projected=projected))
            actor=s.get(file)['head']
            result=evaluate(ids,'dev',actor)
            assert [r['scenario_id'] for r in orig]==[r['scenario_id'] for r in result]
            y=np.array([r['outcome'] for r in result])
            s.table(out/f'{kind}_{seed}_dev.csv',result)
            q=critic(seed,kind)
            def score(x,u):return q(torch.cat([x,s.pi(x,u)],-1))[:,0]
            gain=torch.cat([score(x,actor)-score(x,s.m) for x in train.split(512)])
            drift=(torch.cat([s.pi(x,actor) for x in ref.split(512)])-goal).abs().mean(0)
            safe,collision,offroad,timeout=s.classifier(y)
            record=dict(seed=seed,kind=kind,safe=safe,collision=collision,offroad=offroad,timeout=timeout,
                        gained=sum((baseline!=0)&(y==0)),lost=sum((baseline==0)&(y!=0)),
                        mean_score_change=float(gain.mean()),accel_mae=float(drift[0]),steer_mae=float(drift[1]))
            records.append(record)
            print(seed,kind,safe,record['gained'],record['lost'],float(gain.mean()),drift.tolist())
    s.table(out/'actor.csv',records)


if __name__=='__main__':
    main()
