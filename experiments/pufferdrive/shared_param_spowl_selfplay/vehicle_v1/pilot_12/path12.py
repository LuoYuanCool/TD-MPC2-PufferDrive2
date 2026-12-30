"""Internal-only auxiliary prediction. Supervise physical displacements, never supply future inputs."""
import csv
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F

from segment12 import s, P10, OUT, load_segments, evaluate


def capture_train(seed,w):
    # Observe only the already verified training rollouts, up to their first terminal frame.
    tracks={}
    new=s.new
    def watch(ids,split):
        env=new(ids,split)
        assert split=='train'
        for mid,p in zip(ids,env.motion()):
            tracks[mid]=[p[[0,1,4]]]
        step=env.step_all_agents
        def record(a,live):
            out=step(a,live)
            for i in np.flatnonzero(live):
                tracks[ids[i]].append(out['motion'][i,[0,1,4]])
            return out
        env.step_all_agents=record
        return env
    with patch.object(s,'new',watch):
        ids,z,a,n=load_segments(seed,w)
    first={int(r['map_id']):int(r['t']) for r in csv.DictReader((P10/f'transfer/release{seed}.csv').open())}
    target=torch.zeros((*a.shape[:2],4,2))
    for i,mid in enumerate(ids):
        tape=np.stack(tracks[mid])
        frame=first[mid]+np.arange(int(n[i]))
        assert frame[-1]<len(tape)-1
        # After the goal the final pose is absorbing.
        future=np.minimum(frame[:,None]+[1,3,6,10],len(tape)-1)
        delta=tape[future,:2]-tape[frame,None,:2]
        c=np.cos(tape[frame,2]); b=np.sin(tape[frame,2])
        axes=np.stack([c,-b,b,c],1).reshape(-1,2,2)
        target[i,:n[i]]=torch.from_numpy(delta@axes)
    return ids,z,a,n,target


def fit_aux(seed,z,a,n,ref,goal,points,kind):
    ck=s.get(P10/f'I{seed}/actor.pt')
    w={k:v.clone().requires_grad_(True) for k,v in ck['head'].items()}
    opt=torch.optim.Adam(w.values(),lr=3e-5)
    opt.load_state_dict(ck['optim'])
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    aux=torch.nn.Linear(w['_pi.2.weight'].shape[1],6)
    opt.add_param_group(dict(params=aux.parameters(),lr=3e-5))
    cols=torch.arange(z.shape[1])[None,:]
    target=points[:,:,([0,0,0] if kind=='local' else [1,2,3])].flatten(2)
    train=target[cols<n[:,None]]
    target=(target-train.mean(0))/train.std(0)
    assert torch.isfinite(target).all()
    for k in range(256):
        i=torch.from_numpy(rng.integers(len(n),size=16))
        j=torch.from_numpy(rng.integers(len(ref),size=64))
        x=z[i].flatten(0,1)
        for name in ('_pi.0','_pi.1'):
            x=F.mish(s.ln(s.lin(x,w,name),w,name))
        raw=s.lin(x,w,'_pi.2')[:,:2]
        if k==0:
            torch.testing.assert_close(raw,s.mu(z[i].flatten(0,1),w),atol=0,rtol=0)
        bc=F.binary_cross_entropy_with_logits(2*raw.reshape_as(a[i]),(a[i]+1)/2,reduction='none').mean(-1)
        pred=aux(x).reshape_as(target[i])
        mse=(pred-target[i]).square().mean(-1)
        valid=cols<n[i,None]
        demo=(((bc+.1*mse)*valid).sum(-1)/n[i]).mean()
        anchor=F.binary_cross_entropy_with_logits(2*s.mu(ref[j],w),(goal[j]+1)/2)
        opt.zero_grad(set_to_none=True)
        ((demo+32*anchor)/33).backward()
        torch.nn.utils.clip_grad_norm_(list(w.values()),1.,error_if_nonfinite=True)
        opt.step()
    # Do not export the auxiliary head.
    return {k:v.detach() for k,v in w.items()}


def run(seed):
    folder=OUT/str(seed)
    ck=s.get(P10/f'I{seed}/actor.pt')
    ids,z,a,n,points=capture_train(seed,ck['head'])
    ref=s.get(P10/'data/cache.pt')['ref']
    goal=torch.cat([s.pi(x,ck['head']) for x in ref.split(512)])
    for arm in ['local','path']:
        actor=fit_aux(seed,z,a,n,ref,goal,points,arm)
        s.save(folder/f'{arm}.pt',dict(head=actor,seed=seed,parent_id=ck['parent_id'],source=f'I{seed}',
                update_steps=256,anchor_weight=32,auxiliary=arm,train=ids))
        for split,mid in [('train',ids),('dev',s.devids)]:
            rows=evaluate(mid,split,actor)
            before=list(csv.DictReader((folder/f'parent_{split}.csv').open()))
            assert [v['scenario_id'] for v in before]==[v['scenario_id'] for v in rows]
            old=np.array([int(v['outcome']) for v in before])
            y=np.array([v['outcome'] for v in rows])
            s.table(folder/f'{arm}_{split}.csv',rows)
            print(seed,arm,split,s.classifier(y),'gain/loss',sum((old!=0)&(y==0)),sum((old==0)&(y!=0)))


if __name__=='__main__':
    for seed in (909,910,911):
        if not (OUT/str(seed)/'path_dev.csv').exists():
            run(seed)
