"""One packet per 1k; immutable C anchors and reproducible per-step sampling."""
from net32 import *
from isolate32 import pool
from collections import Counter,deque
import csv,numpy as np,subprocess
def empty():
    return dict(anchors={},search={},index={},seen=Counter(),uses=Counter())
def schedule(seq,j,limit):
    # Spread <=32 visits per trajectory across all 1000 steps.
    if not len(seq):return []
    n=min(32*len(seq),limit*1000)
    return [seq[i%len(seq)] for i in range((n*j+999)//1000,(n*(j+1)+999)//1000)]
def choose(seq,pos,n):
    return [seq[j%len(seq)] for j in range(pos,pos+min(n,len(seq)))]
def readpack(k,mem,pi):
    path=J/f'packet/{k}.pt';meta=path.with_suffix('.json')
    if pi is not None:
        assert k<350000 and not k%1000
        a=freeze_actor(pi,k)
        if not meta.exists():
            status('train',k,'collecting',actor=a)
            if k:atom(path.with_suffix('.request'),dict(**mem['search'],request=(RUN,k,a)))
            with (J/'logs/sample.log').open('a') as f:
                p=subprocess.run(['bash','cmd32.sh','packet32.py',str(k)],cwd=HOME,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=f,stderr=subprocess.STDOUT)
            p.check_returncode()
    stat=json.loads(meta.read_text())
    assert stat['run']==RUN and stat['sha']==sha(path) and stat['k']==k
    d=load(path);assert d['run']==RUN and d['actor']==stat['actor'] and d['k']==k
    if pi is not None:
        assert a==stat['actor']
        mem.update(search=d['hist'],seen=Counter(),uses=Counter())
        mem['index'][k]=a
        store=mem['anchors']
        for r in d['anchors']:
            key=(r['m'],tuple(r['tracks']))
            # Stable raw reference. Refresh only for verified critical evidence.
            if key in store and not (r['bad_case'] and not store[key]['bad_case'] and r['strong']):
                if r['strong']:store[key]['strong']=True
                continue
            store[key]=r
            if len(store)>4096:store.pop(next(iter(store)))
        for v in d['chosen']:log('enroll.jsonl',v)
        for v in d['follow']:log('follow.jsonl',v)
        log('packets.jsonl',stat)
    return stat,d
class Packet:
 def __init__(self,k,mem,pi=None):
    self.k=k;self.mem=mem
    self.meta,d=readpack(k,mem,pi);self.sha=self.meta['sha']
    self.pairs=[z for z in d['pairs'] if not z[0]['reserved']]
    self.test=[z for z in d['pairs'] if z[0]['reserved'] and z[0]['full']]
    self.pairs.sort(key=lambda z:(not z[0]['full'],z[1][0]['y']==z[1][1]['y']))
    self.sol=d['solutions'];self.auto=d['clean'];self.ce=d['ce']
    self.base=d['base'];assert len(self.base)==96 and set(self.base)<=pool
    rng=np.random.default_rng(32320+k)
    rng.shuffle(self.auto);rng.shuffle(self.sol);rng.shuffle(self.ce)
    self.holds=[[],[]]
    for rec in mem['anchors'].values():
        self.holds[len(rec['roles'])-1].append(rec)
    for bucket in self.holds:
        rng.shuffle(bucket)
        bucket.sort(key=lambda r:(not r['bad_case'],not r['strong']))
        # Repeatedly validated references have twice the sampling weight.
        strong=[r for r in bucket if r['strong']]
        rng.shuffle(strong);bucket.extend(strong)
    self.raw=[];self.single=[]
    exclude={(u['m'],u['i'],u['t']) for u,_ in d['pairs'] if u['reserved']}
    for m,b in self.base.items():
        for i,T in enumerate(b['T']):
            self.raw.extend((m,i,t) for t in range(T))
            self.single.extend((m,i,t) for t in range(T-2) if (m,i,t) not in exclude)
    rng.shuffle(self.raw);rng.shuffle(self.single)
    print('BANK',k,self.meta['winners'],len(self.pairs),len(self.test),len(self.raw),len(mem['anchors']),flush=True)
 def record(self,typ,key):
    ix=(typ,key);self.mem['uses'][ix]+=1
    if self.mem['uses'][ix]==1:self.mem['seen'][typ]+=1
    return self.mem['uses'][ix]-1
 def branches(self,j,test=None):
    pairset=schedule(self.pairs,j,16) if test is None else test
    n=16 if test is None else len(test)
    x=np.zeros((n,2,4,1126),'f');a=np.zeros((n,2,3,2),'f')
    e=np.zeros((n,2,3),np.int64);v=np.zeros((n,2,3),'f');w=np.zeros_like(v);y=np.zeros((n,2),'f')
    def row(u,z,obs,act,ev,goal):
        l=len(act)
        x[u,z,:len(obs)]=obs;a[u,z,:l]=act;e[u,z,:l]=ev;v[u,z,:l]=1
        w[u,z,:len(obs)-1]=1;y[u,z]=goal
    for z,(r,arms) in enumerate(pairset):
        if test is None:self.record('pair',tuple(r['idx']))
        for p,h in enumerate(arms):row(z,p,h['x'],h['a'],h['e'],h['y'])
    if test is None:
        for u,(m,i,t) in enumerate(choose(self.single,16*j,16-len(pairset)),len(pairset)):
            b=self.base[m];end=min(t+4,b['T'][i]);self.record('plain',(m,i,t))
            row(u,0,b['x'][i,t:end],b['a'][i,t:t+3],b['event'][i,t:t+3],b['y'][i]==0)
    return x,a,e,v,w,y
 def behavior(self,j,rng):
    rare=schedule(self.sol,j,8)
    auto=schedule(self.auto,j,8)[:8-len(rare)]
    # Never allow a second trajectory of the same scene to compete with its repair.
    used=set();gs=[]
    for g in rare+auto:
        if g['m'] in used:continue
        gs.append(g);used.add(g['m'])
    R=max([2]+[len(g['v']) for g in gs])
    x=np.zeros((8,R,6,1126),'f');y=np.zeros((8,R,6,2),'f');w=np.zeros((8,R,6,1),'f')
    c=np.zeros(8,'f');fresh=c.copy()
    for u,g in enumerate(gs):
        key=(g['idx'],tuple(g['v']))
        visit=self.record('auto' if g['auto'] else 'teacher',key)
        T=g['w'].shape[1];r=len(g['v']);a,b=g['start'],g['end']
        if g['auto']:t=int(rng.integers(T))
        else:
            t=[a,max(0,a-4),max(a,b-1),min(T-1,b+3),int(rng.integers(a,max(a+1,b)))][visit%5]
        t=min(max(0,t-2),max(0,T-6));s=slice(t,t+6);h=min(T,6)
        x[u,:r,:h]=g['x'][:,s];y[u,:r,:h]=g['a'][:,s];w[u,:r,:h,0]=g['w'][:,s]
        c[u]=g['cf'];fresh[u]=not g['auto']
        if not g['auto']:self.record('window',(key,t))
    return (x,y,w,c,fresh),dict(groups=len(gs),teachers=len(rare),joint=sum(len(q['v'])>1 for q in rare),auto=len(gs)-len(rare))
 def hold(self,j,rng):
    x=np.zeros((8,2,4,1126),'f');ref=np.zeros((8,2,4,2),'f');neg=np.zeros_like(ref)
    valid=np.zeros((8,2,4,1),'f');mask=valid.copy();keys=set()
    for slot in range(8):
        for g in [int(slot<4),int(slot>=4)]:
            seq=self.holds[g]
            if not seq:continue
            idx=(4*j+slot%4)%len(seq)
            for z in range(min(17,len(seq))):
                b=seq[(idx+z)%len(seq)]
                key=(b['k'],b['idx'],tuple(b['roles']))
                if key not in keys:break
            if key not in keys:break
        else:continue
        keys.add(key)
        r=len(b['roles']);n=4//r;T=len(b['t'])
        use=np.flatnonzero(b['ok'].all(0))
        if not len(use):continue
        hit=np.flatnonzero(b['mask'].any(0)&b['ok'].all(0))
        if len(hit):center=int(rng.choice(hit))
        else:center=int(rng.choice(use))
        t=min(max(center-n//2,0),max(0,len(use)-n));ix=use[t:t+n];n=len(ix)
        ix2=(slot,slice(r),slice(n))
        x[ix2]=b['x'][:,ix];ref[ix2]=b['a'][:,ix];neg[ix2]=b['neg'][:,ix]
        valid[ix2]=1;mask[ix2+(0,)]=b['mask'][:,ix]
        self.record('anchor',key)
    return x,ref,neg,valid,mask
 def sample(self,s,dev):
    j=s-1-self.k;assert 0<=j<1000
    rng=np.random.default_rng(3200000+s)
    br=self.branches(j);g,info=self.behavior(j,rng);h=self.hold(j,rng)
    tail=choose(self.raw,32*j,32)
    for key in tail:self.record('tail',key)
    tx=np.stack([self.base[m]['x'][i,t] for m,i,t in tail])
    ty=np.array([self.base[m]['y'][i]==0 for m,i,t in tail],'f')
    def move(data):return tuple(torch.from_numpy(a).to(dev,non_blocking=True) for a in data)
    return move(br+(tx,ty)),move(g),move(h),info
 def finish(self):
    used=self.mem['uses']
    mx={tag:max((n for (kind,key),n in used.items() if kind==tag),default=0) for tag in ('pair','teacher','auto')}
    assert max(mx.values())<=32,mx
    return dict(independent=dict(self.mem['seen']),max_reuse=mx,stored=len(self.mem['anchors']),behavior_bank=len(self.mem['search']['book']))
def features(ag,x,real,a,b0):
    with torch.no_grad():
        z=ag.model.encode(real if b0 else x,None)
        if not b0:
            for j in range(3):z=ag.model.next(z,a[:,j],None)
    return z
def values(ag,z,a,label):
    logits=ag.predictions(z,a,'task_values')
    remain=(90*z[:,-1:]).round()
    allowed=(ag.bins<remain)|(ag.bins>=90)
    assert bool(allowed.gather(1,label[:,None]).all()) and bool((remain>0).all())
    logp=logits.masked_fill(~allowed,-torch.inf).log_softmax(-1)
    ce=-logp.gather(2,label[None,:,None].expand(5,-1,1)).mean(0).squeeze(-1)
    tail=(logp.exp().mean(0)[:,:90]*ag.goal_weights).sum(-1)
    return ce,tail
def from_windows(ag,records,b0=False):
    counts=Counter(r[0] for r in records)
    xs=[];rs=[];acts=[];ys=[];ws=[]
    for mid,uid,windows in records:
        for version,x,r,a,label,plan in windows:
            xs.append(x);rs.append(r);acts.append(a);ys.append(label)
            ws.append(1/(len(counts)*counts[mid]*len(windows)))
    x,r,a,y,w=[v.to(ag.device) for v in (torch.stack(xs),torch.stack(rs),torch.stack(acts),torch.tensor(ys),torch.tensor(ws))]
    z=features(ag,x,r,a,b0)
    ce,_=values(ag,z,a[:,3],y)
    return w@ce

class Ordinary:
    def __init__(self):
        self.q=deque();self.rng=np.random.default_rng(20261223);self.count=Counter()
        self.exclude=set(range(10000))-pool
    def enqueue(self,td,row,flags):
        mid=int(td['map_id'][0])
        if mid in self.exclude:
            self.count['heldout']+=1;return
        x,a,labels,_,_,uid=row
        n=len(a)-3
        if n<=0:self.count['early']+=1;return
        ticks=td['collection_world_step'];windows=[]
        for chunk in np.array_split(np.arange(n),min(4,n)):
            t=int(self.rng.choice(chunk));v=int(ticks[t+3])-10000
            assert int(ticks[t+4])==v+10016 and v>=0
            if flags is not None and ((flags[t+1:len(a)+1]&8)!=0).any():
                self.count['filtered_plan']+=1;continue
            windows.append((v,x[t].clone(),x[t+3].clone(),a[t:t+4].clone(),int(labels[t+3]),0))
        if windows:
            self.q.append((mid,uid,windows))
            self.count.update(clean=len(windows),trajectories=1)

    def loss(self,ag,bank,s):
        rows=[]
        for i in range(min(16,len(self.q))):
            mid,uid,ww=self.q.popleft()
            keep=[v for v in ww if 0<=s-1-v[0]<=2000]
            if keep:rows.append((mid,uid,keep))
        fresh=bank.ce[s-bank.k-1::1000]
        parts=[from_windows(ag,q) for q in (rows,fresh) if q]
        return (ag.cfg.value_coef*.1*sum(parts) if parts else None),len(rows),len(fresh)
