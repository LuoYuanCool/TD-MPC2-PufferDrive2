"""Offline diagnosis. Replay verified train-only prefixes and compare release time."""
import csv
import math
import numpy as np
import torch
from segment12 import P10, OUT, s


@torch.no_grad()
def probe(seed):
    folder=OUT/str(seed)
    old=s.get(P10/f'I{seed}/actor.pt')['head']
    rows=list(csv.DictReader((folder/'axis_choices.csv').open()))
    ids=[int(r['map_id']) for r in rows]
    assert set(ids)<=s.trainids and not set(ids).intersection(s.devids)
    learned={a:s.get(folder/f'{a}.pt')['head'] for a in ['mean','top']}
    for a in learned:
        result=list(csv.DictReader((folder/f'{a}_train.csv').open()))
        assert [int(r['map_id']) for r in result]==ids
        for r,o in zip(rows,result):
            r[a+'_free']=int(o['outcome'])
    ranks=[{u['map_id']:u['selected'] for u in s.get(P10/f'I{seed}/data{j}.pt')['extra']} for j in range(6)]
    for j in range(0,len(rows),40):
        part=rows[j:j+40]
        mid=ids[j:j+40]
        n=len(part)
        env=s.new(mid,'train')
        try:
            for i,(x,y,_,_,yaw) in enumerate(env.motion()):
                gx,gy=env.dump(i)[0,18:20]
                d=math.atan2(gy-y,gx-x)-yaw
                part[i]['bearing_deg']=math.degrees(math.atan2(math.sin(d),math.cos(d)))
                part[i]['initial_distance']=s.train[mid[i]]['initial_distance']
        finally:
            env.close()
        start=np.array([int(r['t']) for r in part])
        end=start+np.array([int(r['duration']) for r in part])
        tape=np.zeros((n,90,2),np.float32)
        for i,r in enumerate(part):
            stage=int(r['stage'])-1
            rank=ranks[stage][mid[i]]
            rng=np.random.default_rng([seed,mid[i],stage//3])
            rng.permutation(3)
            tape[i,start[i]:end[i]]=rng.uniform(-1,1,(rank,2))[-1]
        y,steps,obs,trace=s.drive(mid,old,forced=(tape,start,end),record=True)
        assert (y==0).all() and (steps>start).all()
        # Use the actual entry observations; each row is a matched initial state.
        z=s.emb(obs[np.arange(n),start])
        target=tape[np.arange(n),start]
        for a,w in [('parent',old),*learned.items()]:
            first=s.pi(z,w).numpy()
            for i,r in enumerate(part):
                for k,axis in enumerate(['accel','steer']):
                    r['target_'+axis]=target[i,k]
                    r[a+'_'+axis]=first[i,k]
            if a=='parent':
                continue
            def record(label,actions,left,right):
                y,_=s.drive(mid,w,forced=(actions,left,right))
                for r,u in zip(part,y):
                    r[a+'_'+label]=int(u)
            zero=np.zeros(n,int)
            for k in (0,1,3,6):
                record('prefix'+str(k),trace,zero,np.minimum(start+k,end))
            record('complete',trace,zero,end)
            record('own_entry',tape,start,end)
    return rows


if __name__=='__main__':
    out=OUT/'handoff.csv'
    assert not out.exists()
    all_rows=[]
    for seed in (909,910,911):
        rows=probe(seed)
        print(seed,len(rows),sum(abs(r['bearing_deg'])>=25 for r in rows))
        all_rows.extend(rows)
    s.table(out,all_rows)
