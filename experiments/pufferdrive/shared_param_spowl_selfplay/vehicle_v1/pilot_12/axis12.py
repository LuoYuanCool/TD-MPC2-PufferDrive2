"""Only train-map rollouts. Factor the successful segment into longitudinal and lateral treatments."""
import csv
import numpy as np
import torch
from segment12 import P10, OUT, fit, evaluate, s

NAMES=('longitudinal','steering','both')


@torch.no_grad()
def intervene(rows,targets,w):
    n=len(rows)
    ids=[r['map_id'] for r in rows]
    env=s.new(ids,'train')
    live=np.ones(n,bool)
    y=np.full(n,-1)
    tick=np.zeros(n,int)
    left=np.array([r['t'] for r in rows])
    right=left+np.array([r['duration'] for r in rows])
    mask=np.array([[1,0],[0,1],[1,1]],bool)[[r['axis'] for r in rows]]
    states=np.zeros((n,90,544),np.float32)
    actions=np.zeros((n,90,2),np.float32)
    difference=np.zeros((n,90),np.float32)
    try:
        for t in range(90):
            if not live.any():break
            a=np.zeros((n,env.cap,2),np.float32)
            obs=env.actor_observations()[live,0]
            z=s.encode(torch.from_numpy(obs),s.net,s.m)
            a[live,0]=s.pi(z,w).numpy()
            states[live,t]=z.numpy()
            active=live & (left<=t) & (t<right)
            target=np.where(mask[active],targets[active],a[active,0])
            difference[active,t]=np.abs(a[active,0]-target).sum(-1)
            a[active,0]=target
            actions[live,t]=a[live,0]
            out=env.step_all_agents(a,live)
            hit=out['events'][:,0]
            done=live & ((hit>0)|out['terminated'][:,0]|out['truncated'][:,0])
            y[done]=np.where(hit[done]>0,hit[done],np.where(out['reached'][done,0],0,3))
            tick[done]=t+1
            live &= ~done
    finally:
        env.close()
    assert not live.any()
    for i,r in enumerate(rows):
        mid=r['map_id']
        sl=slice(left[i],min(right[i],tick[i]))
        yield mid,(int(y[i]),float(difference[i].sum()),states[i,sl].copy(),actions[i,sl].copy())


def solve(seed):
    ck=s.get(P10/f'I{seed}/actor.pt')
    w=ck['head']
    folder=OUT/str(seed)
    with (P10/f'transfer/release{seed}.csv').open() as f:
        source=[{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)
                if int(r['autonomous']) and not int(r['full'])]
    ids=[r['map_id'] for r in source]
    assert ids==[int(r['map_id']) for r in csv.DictReader((folder/'parent_train.csv').open())]
    samples={i:[] for i in ids}
    for stage in range(6):
        historical={r['map_id']:r for r in s.get(P10/f'I{seed}/data{stage}.pt')['extra']}
        batch=[];targets=[]
        for r in source:
            if r['stage']!=stage+1:continue
            mid=r['map_id']
            rng=np.random.default_rng([seed,mid,stage//3])
            rng.permutation(3)
            a=rng.uniform(-1,1,(historical[mid]['selected'],2))[-1]
            for j in range(3):
                batch.append(dict(**r,axis=j))
                targets.append(a)
        for off in range(0,len(batch),48):
            for i,res in intervene(batch[off:off+48],np.array(targets[off:off+48],np.float32),w):
                samples[i].append(res)
    summary=[]; zs=[]; acts=[]
    for mid,r in zip(ids,source):
        outcomes=samples[mid]
        assert len(outcomes)==3 and outcomes[2][0]==0, (seed,mid,[v[0] for v in outcomes])
        # Prefer one channel if sufficient. Break ties by total deviation from the parent policy.
        j=min((j for j in range(3) if not outcomes[j][0]),key=lambda j:(j==2,outcomes[j][1]))
        zs.append(torch.from_numpy(outcomes[j][2]))
        acts.append(torch.from_numpy(outcomes[j][3]))
        summary.append(dict(**r,long_only=outcomes[0][0],steer_only=outcomes[1][0],
                            selected_axis=NAMES[j],total_deviation=outcomes[j][1]))
    s.table(folder/'axis_choices.csv',summary)
    print(seed,'selected', {k:sum(r['selected_axis']==k for r in summary) for k in NAMES})
    n=torch.tensor([len(x) for x in acts])
    assert n.min()>0
    z=torch.nn.utils.rnn.pad_sequence(zs,batch_first=True)
    a=torch.nn.utils.rnn.pad_sequence(acts,batch_first=True)
    ref=s.get(P10/'data/cache.pt')['ref']
    goal=torch.cat([s.pi(x,w) for x in ref.split(512)])
    actor=fit(seed,z,a,n,ref,goal,'mean')
    s.save(folder/'axis.pt',dict(head=actor,seed=seed,parent_id=ck['parent_id'],source=f'I{seed}',
             update_steps=256,anchor_weight=32,segment_reduction='axis_mean',train=ids))
    for split,mid in [('train',ids),('dev',s.devids)]:
        rows=evaluate(mid,split,actor)
        old=np.array([int(r['outcome']) for r in csv.DictReader((folder/f'parent_{split}.csv').open())])
        y=np.array([r['outcome'] for r in rows])
        print(seed,'axis',split,s.classifier(y),'gained/lost',sum((y==0)&(old!=0)),sum((y!=0)&(old==0)))
        s.table(folder/f'axis_{split}.csv',rows)


if __name__=='__main__':
    for seed in (909,910,911):
        if not (OUT/str(seed)/'axis_dev.csv').exists():
            solve(seed)
