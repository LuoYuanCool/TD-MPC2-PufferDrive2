"""Training-only pilot. Same I seed, same verified correction segments, different within-segment reduction."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

P12=Path(__file__).resolve().parent
P10=P12.parent/'pilot_10_retention'
sys.path.insert(0,str(P10))
import sim09 as s
torch.use_deterministic_algorithms(True)
OUT=P12/'runs/scene_study/segments'


def load_segments(seed,w):
    # Replay the final I with the last historically verified action interval, no teacher handoff.
    with (P10/f'transfer/release{seed}.csv').open() as f:
        rows=[{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    chosen=[]; xx=[]; yy=[]
    for j in range(6):
        records={v['map_id']:v for v in s.get(P10/f'I{seed}/data{j}.pt')['extra']}
        group=[r for r in rows if r['stage']==j+1]
        for pos in range(0,len(group),40):
            part=group[pos:pos+40]
            ids=[r['map_id'] for r in part]
            start=np.array([r['t'] for r in part])
            stop=start+np.array([r['duration'] for r in part])
            tape=np.zeros((len(ids),90,2),np.float32)
            for i,mid in enumerate(ids):
                rank=records[mid]['selected']
                rng=np.random.default_rng([seed,mid,j//3])
                rng.permutation(3)
                tape[i,start[i]:stop[i]]=rng.uniform(-1,1,(rank,2))[-1]
            y,end,obs,act=s.drive(ids,w,forced=(tape,start,stop),record=True)
            np.testing.assert_array_equal(y,[r['full'] for r in part])
            for i,r in enumerate(part):
                if r['autonomous'] and not y[i]:
                    span=slice(start[i],min(stop[i],end[i]))
                    xx.append(obs[i,span]);yy.append(act[i,span]);chosen.append(r['map_id'])
    assert len(set(chosen))==len(chosen) and set(chosen)<=s.trainids and set(chosen).isdisjoint(s.devids)
    n=torch.tensor([len(u) for u in xx])
    assert n.min()>=1 and n.max()<=15
    z=torch.nn.utils.rnn.pad_sequence(s.emb(np.concatenate(xx)).split(n.tolist()),batch_first=True)
    a=torch.nn.utils.rnn.pad_sequence([torch.from_numpy(v) for v in yy],batch_first=True)
    return chosen,z,a,n


def fit(seed,z,a,n,ref,goal,arm,keep=32):
    # Reload optimizer independently; Adam updates it in place.
    ck=s.get(P10/f'I{seed}/actor.pt')
    w={k:v.clone().requires_grad_(True) for k,v in ck['head'].items()}
    opt=torch.optim.Adam(w.values(),lr=3e-5)
    opt.load_state_dict(ck['optim'])
    rng=np.random.default_rng(seed)
    cols=torch.arange(z.shape[1])[None,:]
    for _ in range(256):
        i=torch.from_numpy(rng.integers(len(n),size=16))
        j=torch.from_numpy(rng.integers(len(ref),size=64))
        # Bernoulli KL in [-1,1] coordinates. Subtract target entropy before ranking soft targets.
        target=(a[i]+1)/2
        raw=2*s.mu(z[i].flatten(0,1),w).reshape_as(target)
        gap=(F.binary_cross_entropy_with_logits(raw,target,reduction='none')
             +torch.xlogy(target,target)+torch.xlogy(1-target,1-target)).mean(-1)
        valid=cols<n[i,None]
        if arm=='top':
            rank=gap.detach().masked_fill(~valid,-torch.inf).argsort(descending=True).argsort()
            valid=rank<((n[i,None]+1)//2)
        demo=((gap*valid).sum(-1)/valid.sum(-1)).mean()
        anchor=F.binary_cross_entropy_with_logits(2*s.mu(ref[j],w),(goal[j]+1)/2)
        opt.zero_grad(set_to_none=True)
        ((demo+keep*anchor)/33).backward()
        torch.nn.utils.clip_grad_norm_(list(w.values()),1.,error_if_nonfinite=True)
        opt.step()
    return {k:v.detach() for k,v in w.items()}


def evaluate(ids,split,w):
    out=[]
    for j in range(0,len(ids),48):
        part=ids[j:j+48]
        y,end=s.drive(part,w,split)
        for i,u,k in zip(part,y,end):
            r=s.train[i]
            out.append(dict(map_id=i,scenario_id=r['scenario_id'],track_id=r['track_id'],outcome=int(u),steps=int(k)))
    return out


def run(seed):
    root=OUT/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    ck=s.get(P10/f'I{seed}/actor.pt')
    assert ck['seed']==seed and ck['step']==2560
    ref=s.get(P10/'data/cache.pt')['ref']
    goal=torch.cat([s.pi(x,ck['head']) for x in ref.split(512)])
    train,z,a,n=load_segments(seed,ck['head'])
    print(seed,'recoverable training maps',len(train),'frames',int(n.sum()))
    baseline={}
    for arm in ['parent','mean','top']:
        w=ck['head'] if arm=='parent' else fit(seed,z,a,n,ref,goal,arm)
        if arm!='parent':
            s.save(root/f'{arm}.pt',dict(head=w,seed=seed,parent_id=ck['parent_id'],source=f'I{seed}',
              update_steps=256,anchor_weight=32,segment_reduction=arm,train=train))
        raw=s.pi(z.flatten(0,1),w).reshape_as(a)
        err=(raw-a).abs().mean(-1).masked_fill(torch.arange(z.shape[1])[None,:]>=n[:,None],0.)
        print(arm,'MAE, mean worst-frame error',round(float(err.sum()/n.sum()),4),round(float(err.amax(1).mean()),4))
        for split,ids in [('train',train),('dev',s.devids)]:
            rows=evaluate(ids,split,w)
            y=np.array([r['outcome'] for r in rows])
            if arm=='parent':
                if split=='dev':
                    with (P10/f'I{seed}/dev.csv').open() as f:
                        orig=list(csv.DictReader(f))
                    assert [r['scenario_id'] for r in rows]==[r['scenario_id'] for r in orig]
                    np.testing.assert_array_equal(y,[int(r['outcome']) for r in orig])
                baseline[split]=y
            old=baseline[split]
            print(seed,arm,split,s.classifier(y),'gained/lost',sum((y==0)&(old!=0)),sum((y!=0)&(old==0)))
            s.table(root/f'{arm}_{split}.csv',rows)
    s.dump(root/'complete.json',dict(seed=seed,n_train=len(train),n_dev=len(s.devids)))


if __name__=='__main__':
    for seed in (909,910,911):
        if not (OUT/str(seed)/'complete.json').exists():
            run(seed)
