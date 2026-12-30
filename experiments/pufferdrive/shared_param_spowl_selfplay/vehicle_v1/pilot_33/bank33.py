"""Pilot33 disk-backed, versioned trajectories and independent event samplers."""
from net33 import *
from isolate33 import pool
from clock33 import tick
from collections import Counter,deque
import json,csv,numpy as np,subprocess,pickle,zlib
from functools import lru_cache
def empty():
    return dict(old={},new={},feedback={},search={},index={},stats=Counter(),uses=Counter(),order={})
@lru_cache(maxsize=256)
def ref(key):
    k,m,kind=key
    assert m in pool and kind in ('new','old')
    return pickle.loads(zlib.decompress((J/f'packet/{k}.refs/{m}.{kind}').read_bytes()))
def choose(seq,pos,n):
    return [seq[j%len(seq)] for j in range(pos,pos+min(n,len(seq)))]
def readpack(k,mem,pi,dry):
    path=J/f'packet/{k}.pt';meta=path.with_suffix('.json')
    if pi is not None:
        assert k<350000 and not k%1000
        a=digest(pi) if dry else freeze_actor(pi,k)
        if dry:assert meta.is_file()
        if not meta.exists():
            status('train',k,'collecting',actor=a)
            if k:atom(path.with_suffix('.request'),dict(**mem['search'],request=(RUN,k,a)))
            with (J/'logs/sample.log').open('a') as f:
                p=subprocess.run(['bash','cmd33.sh','packet33.py',str(k)],cwd=HOME,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=f,stderr=subprocess.STDOUT)
            p.check_returncode()
    stat=json.loads(meta.read_text())
    assert stat['run']==RUN and stat['sha']==sha(path) and stat['k']==k
    d=load(path);assert d['run']==RUN and d['actor']==stat['actor'] and d['k']==k
    if pi is not None:
        assert a==stat['actor']
        mem.update(search=d['hist'],uses=Counter())
        mem['index'][k]=a
        if dry:return stat,d
        for v in d['chosen']:log('enroll.jsonl',v)
        for v in d['follow']:log('follow.jsonl',v)
        log('packets.jsonl',stat)
    return stat,d
def ingest(d,mem):
    old,new,fb,z=[mem[v] for v in ('old','new','feedback','stats')]
    z.clear()
    for tag in d['revoked']:
        if fb.pop(tag,None) is not None:z['retired_feedback']+=1
    for g in d['feedback']:
        tag=g['m'],g['i'],g['axis'],g['sign'],g['t']
        if tag not in fb:fb[tag]=g
    def validated(m,ids):
        return all(tag in d['verified'] for tag in fb if tag[0]==m and tag[1] in ids)
    for m,h in d['base'].items():
        if m in old:
            old[m]['lost']=len(set(old[m]['passed'])-set(h['passed']))
            old[m]['tested']=h['k']
            if old[m]['lost']:old[m]['repair']=True
        if m in new:
            g=new[m];wanted=g['old']+g['new']
            hit=set(wanted)<=set(h['passed']) and not any(x in (0,3) and y in (1,2) for x,y in zip(g['base_y'],h['y']))
            good=hit and validated(m,wanted)
            g['streak']=g['streak']+1 if good else 0
            if not hit and g['done']:z['reopened']+=1
            g['done']=g['streak']>=2
    for a in d['anchors']:
        m=a['m'];prev=old.get(m)
        stable=all(a['streak'][i]>=2 for i in a['passed']) and validated(m,a['passed'])
        if prev:
            valid=set(prev['passed'])<=set(a['passed']) and not any(x in (0,3) and y in (1,2) for x,y in zip(prev['y'],a['y']))
            if not (stable and valid):continue
            if prev['strong'] and set(a['passed'])==set(prev['passed']) and not prev.get('repair'):continue
            z['replaced']+=1
        old[m]=dict(key=a['key'],passed=a['passed'],y=a['y'],lost=0,strong=stable,visits=0,tested=a['k'])
    for g in d['solutions']:
        m=g['m'];prior=new.get(m)
        if prior and not prior['done'] and prior['pos']<len(prior['blocks']):z['superseded_incomplete']+=1
        new[m]=dict(**g,pos=0,streak=0,done=False,last=-1)
    for store,limit,tag in [(new,2048,'new'),(old,4096,'old')]:
        while len(store)>limit:
            if tag=='new':victim=min(store,key=lambda m:(not store[m]['done'],store[m]['pos']<len(store[m]['blocks']),store[m]['k']))
            else:victim=min(store,key=lambda m:(bool(store[m]['lost']),store[m]['strong'],store[m]['tested']))
            drop=store.pop(victim);z['evicted_'+tag]+=1
            if tag=='new' and not drop['done']:z['evicted_pending']+=1
            if tag=='old':
                for key in [key for key in fb if key[0]==victim]:
                    del fb[key];mem['search']['feedback'].pop(key[:2],None)
                    z['retired_feedback']+=1

def old_frame(r,j):
    T=int(r['T'].max());p=list(map(int,r['critical']))
    center=sorted(p)[len(p)//2]
    a=[0,center-2,T//2-3,2*T//3-2,T-6][j%5]
    return max(0,min(T-6,a))
@torch.no_grad()
def priority(pi,old,fb,ids):
    if not ids:return []
    xs=[];ys=[];cut=[];dev=next(pi.parameters()).device
    for m in ids:
        r=ref(old[m]['key']);t=old_frame(r,old[m]['visits'])
        ii=np.where(r['mask'][:,t:t+6,0]);ij=(ii[0],ii[1]+t)
        xs.append(r['x'][ij]);ys.append(r['a'][ij]);cut.append(len(xs[-1]))
    def predict(x):
        return torch.cat([pi(v).tanh() for v in torch.as_tensor(x,device=dev).split(1024)]).cpu().numpy()
    delta=np.abs(predict(np.concatenate(xs))-np.concatenate(ys))-[.15,.06]
    error=np.maximum(0,np.maximum.reduceat(delta,np.cumsum([0]+cut[:-1]),axis=0).max(-1))
    breach=Counter()
    tests=[g for (m,*_),g in fb.items() if m in ids]
    if tests:
        z=predict(np.stack([g['x'] for g in tests]).reshape(-1,1126)).reshape(-1,2,6,2)
        for g,y in zip(tests,z):
            d=g['a'][1]-g['a'][0];score=float((d*(y[1]-y[0])).sum()/max(1e-9,(d*d).sum()))
            breach[g['m']]=max(breach[g['m']],abs(score-1)-.3)
    scores=dict(zip(ids,error))
    return sorted(ids,key=lambda m:(-old[m]['lost'],-scores[m],-breach[m]))
class Packet:
 def __init__(self,k,mem,pi=None,dry=False):
    self.k=k;self.mem=mem
    self.meta,d=readpack(k,mem,pi,dry)
    self.sha=self.meta['sha'];self.test=[q for q in d['pairs'] if q['reserved']]
    self.pairs=[q for q in d['pairs'] if not q['reserved']]
    self.ce=d['ce'];rng=np.random.default_rng(33320+k)
    rng.shuffle(self.ce);rng.shuffle(self.pairs)
    self.pairs.sort(key=lambda p:(p['axis']=='extra',not p['ok'][1]))
    assert len(d['base'])==96 and set(d['base'])<=pool
    self.old=mem['old'];self.new=mem['new'];self.fb=mem['feedback']
    if pi is not None:
        ingest(d,mem)
        fresh=[m for m,g in self.new.items() if g['k']==k]
        fresh.sort(key=lambda m:not self.new[m]['segment'])
        todo=[m for m,g in self.new.items() if not g['done'] and m not in fresh]
        rng.shuffle(todo);todo.sort(key=lambda m:(self.new[m]['pos']>=len(self.new[m]['blocks']),self.new[m]['last']))
        keys=list(self.old);rng.shuffle(keys)
        # Do not give different labels to the same role of one scene.
        keys=[m for m in keys if m not in self.new or self.new[m]['done'] or set(self.old[m]['passed'])-set(self.new[m]['teach'])]
        candidates=sorted(keys,key=lambda m:-self.old[m]['lost'])[:192]
        prior=priority(pi,self.old,self.fb,candidates)
        feeds=list(self.fb);rng.shuffle(feeds);feeds.sort(key=lambda tag:self.fb[tag]['k']!=k)
        mem['order']=dict(new=fresh+todo,old=keys,important=prior,feedback=feeds)
    self.order=mem['order']
    print('BANK',k,len(self.pairs),len(self.test),len(self.new),len(self.old),len(self.fb),flush=True)
 def note(self,name,m,track,t):
    self.mem['uses'][name,m,track,t]+=1
 def segment(self,r,t,stop):
    slots=[(i,j) for i,roots in enumerate(r['roots']) for j in roots if t<=j<stop]
    if len(slots)>2:
        slots=slots[:1]+[next((u for u in slots if u[0]!=slots[0][0]),slots[-1])]
    return [dict(x=r['x'][i,j:j+4],mask=r['mask'][i,j:j+3],m=r['m'],track=r['tracks'][i],t=j) for i,j in slots]
 def block(self,m,new,s):
    g=(self.new if new else self.old)[m];r=ref(g['key'])
    if new:
        blocks=g['blocks'];n=g['pos']
        if n<len(blocks):t=blocks[n]
        elif n%2==0:t=blocks[-1]
        else:
            def risk(x):
                a=r['a'][:,x:x+6];return np.abs(a[...,1]).max()+np.maximum(0,-a[...,0]).max()
            t=max(blocks,key=risk)
        g['pos']+=1;g['last']=s
    else:
        t=old_frame(r,g['visits'])
        if g['visits']%5==3 and m in self.new:
            # Only the autonomous t=0 reference supplies a retention label at the former release.
            t=max(0,min(r['x'].shape[1]-6,self.new[m]['end']-1))
        g['visits']+=1
    end=min(r['x'].shape[1],t+6)
    mask=r['mask'][:,t:end].copy()
    if not new and m in self.new and not self.new[m]['done']:
        for idx,i in enumerate(r['v']):
            if i in self.new[m]['teach']:mask[idx]=False
        if not mask.any():
            # The eligible role may have terminated before the later synchronized window.
            t=0;end=min(6,r['x'].shape[1]);mask=r['mask'][:,t:end].copy()
            for idx,i in enumerate(r['v']):
                if i in self.new[m]['teach']:mask[idx]=False
    assert mask.any()
    tr=[v for i,v in enumerate(r['tracks']) if mask[i].any()]
    for track in tr:self.note('new' if new else 'old',m,track,(g['key'][0],t))
    group=dict(m=m,k=g['key'][0],t=t,tracks=tr,x=r['x'][:,t:end],y=r['a'][:,t:end],mask=mask)
    return group,self.segment(r,t,end) if new else []
 def sample(self,s):
    b,_,due,j=tick(s);assert b==self.k and due
    order=self.order
    result={name:[] for name in ['new','old','resp','pairs','seg']}
    for m in choose(order['new'],j*2,2):
        g,a=self.block(m,True,s);result['new'].append(g);result['seg'].extend(a)
        for h in a:self.note('seg',m,h['track'],h['t'])
    prior=choose(order['important'],j,1)
    old=prior+[m for m in choose(order['old'],j,3) if m not in prior][:1]
    for m in old:result['old'].append(self.block(m,False,s)[0])
    for tag in choose(order['feedback'],j,1):
        g=self.fb[tag];result['resp'].append(g);self.note('resp',g['m'],g['track'],(g['t'],g['k'],g['sign']))
    for p in choose(self.pairs,j*2,2):
        self.note('pairs',p['m'],p['track'],tuple(p['ids']));result['pairs'].append(p)
    return result
 def finish(self):
    coverage={}
    for kind in ('new','old','resp','pairs','seg'):
        v=[(m,track,t,n) for (a,m,track,t),n in self.mem['uses'].items() if kind==a]
        coverage[kind]=dict(scenes=len(set(u[0] for u in v)),vehicles=len(set(u[:2] for u in v)),blocks=len(v),
                 uses=sum(u[3] for u in v),max_reuse=max([u[3] for u in v] or [0]))
    return dict(coverage=coverage,turnover=dict(self.mem['stats']),held=len(self.old),strong=sum(g['strong'] for g in self.old.values()),
        pending=sum(not g['done'] for g in self.new.values()),unseen_blocks=sum(max(0,len(g['blocks'])-g['pos']) for g in self.new.values() if not g['done']),
        feedback_store=len(self.fb))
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
