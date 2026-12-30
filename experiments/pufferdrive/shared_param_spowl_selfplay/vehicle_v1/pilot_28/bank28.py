"""Training-only packet buffer. Sample on CPU with stateless per-step RNG."""
import numpy as np
from net28 import *
def window(r,t,n=4):
 return np.minimum(np.arange(t,t+n),r['T']-1)
def transfer(arr,device):
 return torch.as_tensor(np.ascontiguousarray(arr),dtype=torch.float32).to(device,non_blocking=True)
class Data:
 def __init__(self,k,sha):
    p=load(J/f'packets/{k}.pt');assert p['actor']==sha and p['version']==k and p['run']==RUN
    self.k=k;self.na=p['nauto'];self.train=p['train']
    self.N=[];self.R=[];self.K=[]
    self.pair=[];self.rank=[];expired=set();unique=set()
    def append(data):
        self.pair+=data['pair'];self.rank+=data['rank']
        for r in data['new']:
            if r['m'] not in expired and r['T']>r['begin'] and r['origin']>=k-9000:
                getattr(self,r['group']).append(r)
        for r in data['old']:
            if r['m'] not in expired and r['T']>r['begin'] and (r['m'],r.get('stress',False),r.get('begin')) not in unique:
                unique.add((r['m'],r.get('stress',False),r.get('begin')));self.K.append(r)
        expired.update(r['m'] for r in data['train'][:data['nauto']])
    append(p)
    for j in list(range(k-1000,max(-1000,k-10000),-1000))+[k-s for s in (20000,50000,100000,150000,200000) if k>=s]:
        path=J/f'packets/{j}.pool'
        if path.exists():append(load(path))
    atom(J/f'packets/{k}.pool',dict(new=p['new'],old=p['old'],pair=p['pair'],rank=p['rank'],train=[dict(m=r['m']) for r in p['train'][:p['nauto']]],nauto=p['nauto']))
    self.nK=len(self.K)
    print('bank',k,len(self.N),len(self.R),self.nK,len(self.pair),len(self.rank),flush=True)
 def get(self,s,d):
    g=np.random.default_rng(2800000+s)
    ix=np.r_[g.integers(0,self.na,32),g.integers(self.na if len(self.train)>self.na else 0,len(self.train),32)]
    rows=[self.train[i] for i in ix]
    ts=g.integers([r['T']-3 for r in rows])
    slab=np.empty((4,64,1138),'f')
    for i,(r,t) in enumerate(zip(rows,ts)):
        slab[:,i,:1126]=r['x'][t:t+4];slab[:,i,1126:1128]=r['a'][t:t+4];slab[:,i,1128:]=r['q'][t:t+4]
    data=transfer(slab,d)
    real=data[:,:,:1126],data[:3,:,1126:1128],data[:3,:,-1:],data[:3,:,1128:-1]
    # Include current traffic in at least half of every action-response minibatch.
    idx=g.integers(len(self.pair),size=16);idx[:8]%=min(32,len(self.pair))
    pairs=tuple(transfer(np.stack(q),d) for q in zip(*(self.pair[i] for i in idx)))
    rank=None
    if self.rank:
        j=g.integers(len(self.rank),size=min(len(self.rank),8))
        rank=tuple(transfer(np.stack(q),d) for q in zip(*(self.rank[i] for i in j)))
    streams=[];ids=[];lengths=[]
    for grp,pool,n in [('N',self.N,4),('R',self.R,3),('K',self.K,16)]:
        count=min(n,len(pool));lengths.append(count)
        if not count:continue
        for i in g.choice(len(pool),count,replace=False):
            r=pool[i];t=r['begin']
            if g.random()>(.5 if grp!='K' else .15):
                t=int(g.integers(t,max(t+1,r['T']-1)))
            q=window(r,t);streams.append((r['x'][q],r['a'][q],np.arange(t,t+4)<r['T']))
            ids.append((grp,r['m'],int(t),r['origin']))
    teach=tuple(transfer(np.stack(q),d) for q in zip(*streams)) if streams else None
    # Windows with four true observations exclude the outgoing action at episode end.
    # Preserve that event separately; never create a fake subsequent observation.
    ends=[rows[i] for i in (0,1,2,3,32,33,34,35)]
    terminal=tuple(transfer(np.stack(v),d) for v in zip(*[(u['x'][-1],u['a'][-1],u['q'][-1],float(u['y'])) for u in ends]))
    return real,pairs,rank,teach,lengths,ids,terminal
