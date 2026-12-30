"""Build matched training counterfactuals at the same live state. Never open validation maps."""
import sys,time
from itertools import product
import numpy as np
from sim08 import DATA,run,maps
K=(1,3,4,6,7,9,10)
GRID=np.array(list(product([-1.,0.,1.],repeat=2)),np.float32)
# u -> v means: after u steps compare handing back to the fixed EMA vs holding v-u more.
EDGES=[(0,3),(3,6),(4,7),(6,9),(7,10),(0,1),(3,4),(6,7),(9,10)]

def roll(batch):
    prefix=[];cut=[];ids=[];blocks=[]
    for m,tape,t in batch:
        rng=np.random.default_rng(800000+int(m))
        acts=np.vstack([GRID,rng.uniform(-1,1,size=(3,2)).astype(np.float32)])
        lens=np.r_[0,np.tile(K,len(acts))]
        a=np.zeros((len(lens),90,2),np.float32)
        a[:,:t]=tape[:t]
        a[1:,t:t+10]=np.repeat(acts,len(K),0)[:,None]
        blocks.append((m,t,len(ids),acts,lens))
        prefix.append(a);cut.extend(lens+t);ids.extend([m]*len(lens))
    x,a,y,e=run(ids,(np.concatenate(prefix),np.array(cut)))
    records=[];demos=[];summary=[]
    for m,t,b,acts,lens in blocks:
        jj=np.arange(1,len(lens)).reshape(-1,len(K))+b
        ref={k:idx for k,idx in zip(K,jj.T)}
        ref[0]=np.full(len(acts),b)
        for u,v in EDGES:
            j,l=ref[u],ref[v]
            at=t+u
            if at+v-u>90:continue
            live=(e[j]>at)&(e[l]>at)
            if not live.any():continue
            j,l,plans=j[live],l[live],acts[live]
            # State agreement is essential: each pair compares two choices at the very same prefix.
            assert np.array_equal(x[j,at],x[l,at])
            for r,s,plan in zip(j,l,plans):
                if np.max(np.abs(plan-a[r,at]))<1.e-5 and v-u==1:continue
                records.append((m,v-u,x[r,at],plan,a[r,at],y[s],y[r]))
        wins=np.where(y[b+1:b+len(lens)]==0)[0]+b+1
        if len(wins) and y[b]!=0:
            # One complete, short successful intervention per failed start avoids averaging opposite turns.
            j=min(wins,key=lambda i:(lens[i-b],e[i]))
            end=min(e[j],t+lens[j-b]+1)
            demos.extend((m,obs,action) for obs,action in zip(x[j,t:end],a[j,t:end]))
        summary.append((m,t,int(y[b]),len(wins),int(e[b:b+len(lens)].sum())))
    return records,demos,summary

def build(b):
    src=DATA/f'base{b:03d}.npz'
    with np.load(src) as r:
        inputs=list(zip(r['mid'],r['act'],r['end'],r['y']))
    jobs=[]
    for m,tape,end,y in inputs:
        rng=np.random.default_rng(708000+int(m))
        # Keep failures and a random subset of ordinary successes, including all available angle ranges.
        if not y and rng.random()>=.0625:continue
        t=int(rng.choice([0,0,0,5,10,20]))
        if t>=end:t=0
        jobs.append((m,tape,t))
    rows=[];bc=[];meta=[]
    for start in range(0,len(jobs),2):
        r,d,s=roll(jobs[start:start+2])
        rows.extend(r);bc.extend(d);meta.extend(s)
    mid,h,x,a,ref,y,yr=map(np.asarray,zip(*rows))
    np.savez_compressed(DATA/f'pairs{b:03d}.npz',mid=mid,h=h,x=x,plan=a,actor=ref,y=y,yr=yr,
        demo_mid=np.array([v[0] for v in bc],np.int32),demo_x=np.array([v[1] for v in bc],np.float32).reshape(-1,1126),
        demo_a=np.array([v[2] for v in bc],np.float32).reshape(-1,2),meta=np.array(meta))
    return len(jobs),len(x),len(bc)

if __name__=='__main__':
    start=time.time()
    if sys.argv[1]=='check':
        with np.load(DATA/'base000.npz') as d:
            r,z,s=roll([(m,tape,0) for m,tape in zip(d['mid'][:2],d['act'][:2])])
            print('check',s,len(r),len(z),round(time.time()-start,1))
    else:
        for b in range(int(sys.argv[1]),(len(maps)+95)//96,int(sys.argv[2])):
            if (DATA/f'pairs{b:03d}.npz').exists():continue
            print('batch',b,*build(b),'seconds',round(time.time()-start,1))
