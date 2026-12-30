"""Diagnose imitation versus retention on the verified steering-only training records."""
import csv
import numpy as np
import torch
from segment12 import P10,OUT,s,evaluate,fit
from axis12 import intervene


def diagnose(seed):
    folder=OUT/str(seed)
    ck=s.get(P10/f'I{seed}/actor.pt')
    parent=ck['head']
    ref=s.get(P10/'data/cache.pt')['ref']
    goal=torch.cat([s.pi(x,parent) for x in ref.split(512)])
    with (OUT/'handoff.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if int(r['seed'])==seed and int(r['long_only']) and not int(r['steer_only'])]
    ids=[int(r['map_id']) for r in rows]
    assert set(ids)<=s.trainids and set(ids).isdisjoint(s.devids)
    items=[dict(axis=1,map_id=mid,t=int(r['t']),duration=int(r['duration'])) for r,mid in zip(rows,ids)]
    targets=np.array([[0,r['target_steer']] for r in rows],np.float32)
    samples=list(intervene(items,targets,parent))
    assert [i for i,v in samples]==ids and all(v[0]==0 for i,v in samples)
    n=torch.tensor([len(v[2]) for i,v in samples])
    z=torch.nn.utils.rnn.pad_sequence([torch.from_numpy(v[2]) for i,v in samples],batch_first=True)
    a=torch.nn.utils.rnn.pad_sequence([torch.from_numpy(v[3]) for i,v in samples],batch_first=True)
    valid=torch.arange(z.shape[1])[None,:]<n[:,None]
    for name,weight in [('parent',None),('keep',32),('free',0)]:
        w=parent if weight is None else fit(seed,z,a,n,ref,goal,'mean',keep=weight)
        pred=s.pi(z.flatten(0,1),w).reshape_as(a)
        err=(pred-a).abs()[:,:,1]
        if weight is not None:
            s.save(folder/f'retain_{name}.pt',dict(head=w,seed=seed,source=f'I{seed}',parent_id=ck['parent_id'],
                  update_steps=256,anchor_weight=weight,train=ids))
            dev=evaluate(s.devids,'dev',w)
            s.table(folder/f'retain_{name}_dev.csv',dev)
            before=list(csv.DictReader((folder/'parent_dev.csv').open()))
            assert [v['scenario_id'] for v in before]==[v['scenario_id'] for v in dev]
            old=np.array([int(v['outcome']) for v in before])
            y=np.array([v['outcome'] for v in dev])
            print(seed,name,'dev',s.classifier(y),'gain/loss',sum((old!=0)&(y==0)),sum((old==0)&(y!=0)))
        train=evaluate(ids,'train',w)
        print(seed,name,'train',len(rows),s.classifier([r['outcome'] for r in train]),'steer_mae',round(float(err[valid].mean()),4))
        for i,r in enumerate(rows):
            r[name+'_autonomous']=train[i]['outcome']
            r[name+'_first_turn']=float(pred[i,0,1])
            r[name+'_mae']=float(err[i,valid[i]].mean())
            r['valid_steps']=int(n[i])
    np.testing.assert_array_equal([int(r['autonomous']) for r in rows],[r['parent_autonomous'] for r in rows])
    return rows


if __name__=='__main__':
    dst=OUT/'retain.csv'
    assert not dst.exists()
    s.table(dst,[r for seed in (909,910,911) for r in diagnose(seed)])
