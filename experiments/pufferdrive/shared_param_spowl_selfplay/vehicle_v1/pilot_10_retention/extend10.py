"""Matched six-round extensions of G. I also queries the 484 unsolved training maps.
J averages I's six post-round heads for a single deterministic actor. No model selection.
"""
from fit10 import *
from time import monotonic

ROUNDS=6

def explore(w,ids,seed,cycle):
    # Only on previously unsolved training maps. The policy runs before and after each action segment.
    # Randomize onset order. Use the same two-dimensional action bounds as the original actor.
    assert set(ids)<=trainids
    wins=[];rows=[];steps=0
    for j in range(0,len(ids),40):
        batch=ids[j:j+40];y,end=drive(batch,w);steps+=int(end.sum())
        plans={};status={}
        for i,u,last in zip(batch,y,end):
            row=dict(map_id=i,before=int(u),tried=0,selected=0)
            status[i]=row; rows.append(row)
            if u==0:continue
            rng=np.random.default_rng([seed,i,cycle])
            ts=rng.permutation([0,int(last)//3,max(0,int(last)-12)])
            plans[i]=[]
            for k,dur in enumerate((3,6,10,15)):
                for start in np.roll(ts,k):
                    t=int(start)
                    # A fresh continuous action on the normalized control square.
                    plans[i].append((t,min(t+dur,90),rng.uniform(-1,1,2)))
        for rank in range(12):
            group=[i for i in plans if not status[i]['selected']]
            if not group:break
            tape=np.zeros((len(group),90,2),np.float32)
            l=np.empty(len(group),int);r=np.empty_like(l)
            for b,i in enumerate(group):
                l[b],r[b],a=plans[i][rank]
                tape[b,l[b]:r[b]]=a
                status[i]['tried']+=1
            y,stop,x,a=drive(group,w,forced=(tape,l,r),teacher_at=r,record=True)
            steps+=int(stop.sum())
            for b,i in enumerate(group):
                if y[b]:continue
                left=l[b];right=min(r[b]+1,stop[b])
                assert left<right
                wins.append((i,x[b,left:right].copy(),a[b,left:right].copy()))
                status[i].update(selected=rank+1,t=int(left),length=int(right-left))
        print('additional maps',j+len(batch),'wins',len(wins),'steps',steps,flush=True)
    return wins,rows,steps

def sample(w,arm,seed,j,sch):
    cycle,third=divmod(j,3)
    rng=np.random.default_rng([seed,100,cycle])
    repair_ids=np.array_split(rng.permutation(sch['repair']),3)[third].tolist()
    unseen=np.setdiff1d(failed,sch['repair'])
    assert len(unseen)==484
    query=np.array_split(rng.permutation(unseen),3)[third].tolist()
    probes=np.array_split(np.random.default_rng(seed+2000).permutation(good),ROUNDS)[j].tolist()
    demos,rows,steps=repair(w,repair_ids,sch['acts'])
    print('verified existing',len(demos),'out of',len(repair_ids))
    newrows=[];cost=extra=0
    if arm=='I':
        more,newrows,cost=explore(w,query,seed,cycle)
        extra=len(more)
        demos.extend(more)
    priority,lost,psteps,nlost=critical(w,probes)
    z,a=encode_pairs(demos)
    r,t=encode_pairs(priority)
    info=dict(arm=arm+str(seed),stage=j+1,step=1024+256*(j+1),checked=len(probes),lost=nlost,
              confirmed=len(lost),repairs=len(demos)-extra,additional=len(newrows),
              extra_wins=extra,extra_queries=sum(v['tried'] for v in newrows),extra_steps=cost,
              demo=len(a),priority=len(t),cost=steps+cost+psteps)
    return dict(demo=z,act=a,priority=r,target=t,rows=rows,extra=newrows,lost=lost,info=info)

def run_long(arm,seed):
    name=arm+str(seed)
    folder=ROOT/name;folder.mkdir(exist_ok=True)
    base=ROOT/f'G{seed}'
    ck=get(base/'actor.pt')
    assert ck['step']==1024 and ck['seed']==seed and ck['parent_id']==pid
    sch,_=schedule(seed)
    pool=[get(base/f'data{j}.pt') for j in range(3)]
    snapshots=[]
    start=monotonic()
    for j in range(ROUNDS):
        cp=folder/f'round{j+1}.pt'
        data=folder/f'data{j}.pt'
        print('starting',name,j+1,'at',round(monotonic()-start,1),flush=True)
        if not data.exists():
            u=sample(ck['head'],arm,seed,j,sch)
            save(data,u)
        else:u=get(data)
        pool.append(u)
        if cp.exists():ck=get(cp)
        else:
            rz,ra=[torch.cat([v[k] for v in pool]) for k in ('priority','target')]
            ck=update(ck,seed,u['demo'],u['act'],rz,ra)
            save(cp,ck)
        snapshots.append(ck['head'])
        info=dict(u['info'],pooled=sum(len(v['target']) for v in pool))
        dump(folder/f'stage{j+1}.json',info);print(info)
    assert ck['step']==2560
    if not (folder/'done.json').exists():finish(name,ck)
    if arm=='I':
        avg='J'+str(seed)
        (ROOT/avg).mkdir(exist_ok=True)
        # No stale optimizer for this inference-only average. Unused log-std rows remain bit-exact.
        weights={k:torch.stack([v[k].double() for v in snapshots]).mean(0).to(t.dtype)
                 for k,t in ck['head'].items()}
        if not (ROOT/avg/'done.json').exists():
            finish(avg,dict(head=weights,parent_id=pid,seed=seed,step=2560,source=name,averaged_rounds=6))

if __name__=='__main__':
    arm=sys.argv[1];assert arm in ('H','I')
    run_long(arm,int(sys.argv[2]))
