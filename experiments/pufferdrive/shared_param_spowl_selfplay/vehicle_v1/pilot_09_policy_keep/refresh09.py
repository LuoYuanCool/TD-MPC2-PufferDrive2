"""Closed-loop refresh with current prefix and continuation. Simulation process only."""
from select09 import *
def schedule():
    acts={}
    for k in range(4):
        for i,t,_,cand in candidates(k):acts[i]=[int(t),[[int(d),float(x),float(y)] for d,x,y in cand]]
    with np.load(TRAIN) as q:success=q['maps'][q['baseline']==0]
    rng=np.random.default_rng(CFG['seed'])
    maps=rng.permutation(sorted(acts)).tolist()
    anchors=rng.choice(success,size=768,replace=False).tolist()
    assert len(maps)==750 and set(maps).isdisjoint(anchors)
    assert set(maps+anchors)<=trainids
    dump(ROOT/'data/rounds.json',dict(acts=acts,repair=maps,probe=anchors))
def repair(w,ids,acts):
    chosen=[];rows={};steps=0
    for j in range(0,len(ids),40):
        part=ids[j:j+40];y,end=drive(part,w)
        steps+=int(end.sum())
        for i,u,v in zip(part,y,end):
            # A failure before the old intervention gets an earlier live decision point.
            t=min(acts[str(i)][0],max(0,int(v)-3))
            rows[i]=dict(map_id=i,t=t,before=int(u),selected=0,tried=0)
    for rank in range(CFG['query_cap']):
        jobs=[i for i in ids if rows[i]['before'] and not rows[i]['selected'] and len(acts[str(i)][1])>rank]
        for j in range(0,len(jobs),40):
            part=jobs[j:j+40];n=len(part)
            tape=np.zeros((n,90,2),np.float32)
            start=np.array([rows[i]['t'] for i in part]);stop=start.copy()
            for b,i in enumerate(part):
                dur,x,y=acts[str(i)][1][rank];stop[b]+=dur
                tape[b,start[b]:stop[b]]=(x,y)
            # The current Actor drives up to the branch on its own. Keep one
            # reference action at release, as in B/C, then score the current Actor.
            y,end,xx,aa=drive(part,w,forced=(tape,start,stop),record=True,teacher_at=stop)
            steps+=int(end.sum())
            for b,i in enumerate(part):
                rows[i]['tried']+=1
                if y[b]:continue
                l=start[b];r=min(stop[b]+1,end[b]);assert r>l
                rows[i]['selected']=rank+1
                chosen.append((i,xx[b,l:r].copy(),aa[b,l:r].copy()))
    return chosen,list(rows.values()),steps
def critical(w,ids):
    # Compare two hand-back times on one reference trajectory. Lower fails,
    # upper safely arrives. Three bisections shrink the verified interval.
    bad=[];lost=[];steps=0
    for j in range(0,len(ids),40):
        part=ids[j:j+40];y,end=drive(part,w);steps+=int(end.sum())
        bad.extend(i for i,u in zip(part,y) if u)
    critical=[]
    for j in range(0,len(bad),40):
        part=bad[j:j+40];y,end,x,a=drive(part,m,record=True)
        steps+=int(end.sum())
        valid=np.where(y==0)[0]
        if not len(valid):continue
        part=[part[k] for k in valid]
        hi=end[valid].copy();lo=hi*0
        tape=a[valid].copy()
        for _ in range(3):
            cut=(hi+lo)//2
            yy,ee=drive(part,w,forced=(tape,lo*0,cut));steps+=int(ee.sum())
            hi=np.where(yy==0,cut,hi);lo=np.where(yy!=0,cut,lo)
        for b,(i,v) in enumerate(zip(part,valid)):
            l=int(lo[b]);r=int(hi[b]);assert 0<=l<r<=end[v]
            critical.append((i,x[v,l:r].copy(),a[v,l:r].copy()))
            lost.append(dict(map_id=i,failed_handoff=l,safe_handoff=r))
    return critical,lost,steps,len(bad)
def create(arm,stage,shard):
    assert arm in ('D','E') and stage in range(3)
    root=ROOT/arm;root.mkdir(exist_ok=True)
    current=BASE if stage==0 else root/f'round{stage}.pt'
    ck=get(current);w=ck['head']
    assert ck['step']==(stage+1)*256 and ck['parent_id']==digest(PARENT)
    sch=load(ROOT/'data/rounds.json')
    group=sch['repair'][stage*250:(stage+1)*250][shard::2]
    keep=sch['probe'][stage*256:(stage+1)*256][shard::2]
    samples,rows,cost=repair(w,group,sch['acts'])
    extra,lost,probe,bad=critical(w,keep)
    print(arm,stage,shard,'wins',len(samples),'critical',len(extra),'probe failures',bad)
    def pair(data):
        if not data:return torch.empty(0,544),torch.empty(0,2)
        return emb(np.concatenate([v[1] for v in data])),torch.from_numpy(np.concatenate([v[2] for v in data]))
    z,a=pair(samples);rz,ra=pair(extra)
    save(root/f'sample{stage}_{shard}.pt',dict(demo=z,act=a,priority=rz,target=ra,rows=rows,lost=lost,
            steps=cost,probe_steps=probe,nlost=bad,source=digest(current)))
if __name__=='__main__':
    if sys.argv[1]=='schedule':schedule()
    else:create(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
