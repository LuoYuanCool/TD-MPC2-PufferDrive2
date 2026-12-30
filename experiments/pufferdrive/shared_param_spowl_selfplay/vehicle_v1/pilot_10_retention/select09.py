"""One-time common-prefix handback test after the shared updates.
Candidate 0 is Pilot08's short demonstration. Other candidates are successful
constant-action corrections in the same stored training branches. We keep the
extra reference step in B and C, and score the rest under the actual warm actor.
"""
from sim09 import *
from collections import defaultdict
BASE=ROOT/'warm/actor.pt'
CFG=load(ROOT/'config.json')
SHARDS=4
BATCH=40
def candidates(shard):
    pool=[]
    for k in range(8+shard,91,SHARDS):
        with np.load(P08/f'data/base{k:03d}.npz') as f:
            tape=dict(zip(map(int,f['mid']),f['act']))
        with np.load(P08/f'data/pairs{k:03d}.npz') as f:
            mid=f['mid'];h=f['h'];plan=f['plan'];win=f['y']==0
            at=np.rint(90*(1-f['x'][:,-2])).astype(int)
            dm=f['demo_mid'];da=f['demo_a'];dx=f['demo_x']
            for m0,t,base,nwins,_ in f['meta']:
                i=int(m0);t=int(t)
                if base==0 or nwins==0:continue
                assert i in trainids and i not in devids
                idx=(mid==i)&win
                acts=sorted(set((int(length),*v) for length,v in zip(at[idx]+h[idx]-t,plan[idx])))
                a=da[dm==i];xx=dx[dm==i]
                assert t==round(float(90*(1-xx[0,-2])))
                first=(len(a)-1,*a[0])
                if first not in acts:
                    # A goal can be reached on the last forced step.
                    first=(len(a),*a[0])
                assert first in acts,(i,t,first,acts)
                acts.remove(first)
                np.random.default_rng(9000+i).shuffle(acts)
                choices=([first]+acts)[:CFG['query_cap']]
                pool.append((i,t,tape[i].copy(),choices))
    return pool
def trial(spec,w,intervene):
    ids=[r[0] for r in spec]
    b=np.asarray([r[1] for r in spec],int)
    tapes=np.stack([r[2] for r in spec])
    stop=b.copy()
    if intervene:
        for j,(_,t,_,(dur,lon,steer)) in enumerate(spec):
            assert dur in (1,3,4,6,7,9,10)
            stop[j]+=dur;tapes[j,t:stop[j]]=(lon,steer)
    return drive(ids,w,forced=(tapes,b*0,stop),record=intervene,teacher_at=stop if intervene else None)
def shard(k):
    ck=get(BASE);w=ck['head']
    assert ck['parent_id']==digest(PARENT) and ck['step']==CFG['warm']
    items=candidates(k);print('shard',k,len(items),'warm',ck['step'])
    rows={};chosen=[];cost=0
    for j in range(0,len(items),BATCH):
        part=items[j:j+BATCH]
        orig,end=trial(part,w,False);cost+=int(end.sum())
        for (i,t,_,cand),y,e in zip(part,orig,end):
            assert e>t
            rows[i]=dict(map_id=i,t=t,before=int(y),available=len(cand),tried=0,selected=0,
                         length=0,first=-1)
    print('control outcomes',classifier([r['before'] for r in rows.values()]))
    for rank in range(CFG['query_cap']):
        jobs=[(i,t,tape,cand[rank]) for i,t,tape,cand in items
              if rows[i]['before'] and not rows[i]['selected'] and len(cand)>rank]
        for j in range(0,len(jobs),BATCH):
            part=jobs[j:j+BATCH]
            y,end,x,a=trial(part,w,True);cost+=int(end.sum())
            for n,(i,t,_,(dur,*_)) in enumerate(part):
                q=rows[i];q['tried']+=1
                if rank==0:q['first']=int(y[n])
                if y[n]!=0:continue
                stop=min(int(end[n]),t+dur+1)
                assert stop>t
                q['selected']=rank+1;q['length']=stop-t
                chosen.append((i,x[n,t:stop].copy(),a[n,t:stop].copy()))
        print('round',rank+1,'queries',len(jobs),'total wins',len(chosen),'steps',cost)
    x=np.concatenate([v[1] for v in chosen]);a=np.concatenate([v[2] for v in chosen])
    mid=np.concatenate([np.full(len(v),i,dtype=np.int64) for i,v,_ in chosen])
    save(ROOT/f'data/part{k}.pt',dict(demo=emb(x),act=torch.from_numpy(a),mid=torch.from_numpy(mid),
          source=digest(BASE),steps=cost,rows=list(rows.values())))
def merge():
    parts=[get(ROOT/f'data/part{k}.pt') for k in range(SHARDS)]
    assert all(p['source']==digest(BASE) for p in parts)
    rows=sorted([r for p in parts for r in p['rows']],key=lambda r:r['map_id'])
    with np.load(TRAIN) as f:assert {r['map_id'] for r in rows}==set(f['demo_mid']) and len(rows)==750
    pool={k:torch.cat([p[k] for p in parts]) for k in ['demo','act','mid']}
    assert set(pool['mid'].tolist())=={r['map_id'] for r in rows if r['selected']}
    assert not set(pool['mid'].tolist()).intersection(devids)
    summary=dict(eligible=len(rows),warm_outcomes=classifier([r['before'] for r in rows]),
       selected_by_rank=np.bincount([r['selected'] for r in rows],minlength=5).tolist(),
       selected_maps=sum(r['selected']>0 for r in rows),demo_frames=len(pool['act']),
       queries=sum(r['tried'] for r in rows),all_steps=sum(p['steps'] for p in parts))
    print(summary)
    save(ROOT/'data/selected.pt',dict(**pool,source=digest(BASE)))
    table(ROOT/'data/selection.csv',rows)
    dump(ROOT/'data/selection.json',summary)
if __name__=='__main__':
    if sys.argv[1]=='merge':merge()
    else:shard(int(sys.argv[1]))
