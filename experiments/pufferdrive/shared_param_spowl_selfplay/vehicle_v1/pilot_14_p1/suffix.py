"""Replay a verified tape unchanged after an actual Actor prefix. A success
is a certificate of feasibility. A failure says nothing about other controls."""
from frozen import *
folder=OUT/'handoff'
directory,_=scenarios('dev')
def read(k):
    with k.open() as f:return list(csv.DictReader(f))
refs=read(folder/'refs.csv')
tape=np.load(folder/'refs.npz')['a']
out=[]
all_a=[]
for name in ('I909','D300'):
    data=read(OUT/'womd'/(name+'.csv'))
    orig=np.load(OUT/'womd'/(name+'.npz'))['a']
    ind={r['map_id']:j for j,r in enumerate(data) if r['arm']=='A'}
    idx=np.array([ind[r['map_id']] for r in refs])
    assert all((data[j]['scenario_id'],data[j]['track_id'])==(r['scenario_id'],r['track_id']) for j,r in zip(idx,refs))
    n=len(refs)
    for h in (0,3,10,15):
        a=tape.copy()
        a[:,:h]=orig[idx,:h]
        # Stop at the end of the archived reference. No invented post-tape actions.
        e=environment(refs,directory)
        y=np.full(n,-1)
        end=np.zeros(n,int)
        limit=np.array([int(r['end']) for r in refs])
        try:
            for t in range(90):
                active=(y<0)&(limit>t)
                if not active.any():break
                step=e.step_all_agents(a[:,t,None,:],active)
                hit=step['events'][:,0]
                done=active&((hit>0)|step['terminated'][:,0]|step['truncated'][:,0])
                y[done]=np.where(hit>0,hit,np.where(step['reached'][:,0],0,3))[done]
                end[active]=t+1
        finally:e.close()
        if not h:assert (y==0).all() and np.array_equal(end,limit)
        for i,j in enumerate(idx):
            r=data[j]
            if int(r['end'])<=h:assert (int(r['y']),int(r['end']))==(y[i],end[i])
            out.append(dict(model=name,map_id=r['map_id'],scenario_id=r['scenario_id'],track_id=r['track_id'],source=refs[i]['source'],
                            h=h,old=r['y'],before=r['end'],pre_done=int(int(r['end'])<=h),limit=limit[i],result=y[i],end=end[i]))
        all_a.append(a)
        print(name,h,(y==0).sum(),(y<0).sum(),flush=True)
np.savez_compressed(OUT/'suffix.npz',a=np.concatenate(all_a))
with (OUT/'suffix.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
