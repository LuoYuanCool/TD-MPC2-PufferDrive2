"""Pilot34 disk-backed, versioned trajectories and independent event samplers."""
from net34 import *
from isolate34 import pool
from clock34 import tick
from collections import Counter,deque
import json,csv,numpy as np,subprocess,pickle,zlib
from functools import lru_cache
def empty():
    return dict(old={},new={},feedback={},search={},index={},stats=Counter(),uses=Counter(),order={},response=[],w=.05,rms={},gate={},cumulative=[0.,0.])
@lru_cache(maxsize=600)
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
                p=subprocess.run(['bash','cmd34.sh','packet34.py',str(k)],cwd=HOME,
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
def ingest(mem,d):
    k=d['k']
    for z in d['anchors']:
        m=z['m']
        for i in z['passed']:
            if (m,i) not in mem['old'] or z['streak'][i]==2:mem['old'][m,i]=z['key']
    for m,z in d['base'].items():
        old=mem['new'].get(m)
        if old and all(z['y'][i]==0 for i in old['new']):del mem['new'][m]
    for z in d['solutions']:mem['new'][z['m']]=z
    if d['response']:
        mem['response']=(mem['response']+[k])[-8:]
    mem['gate']=dict(used=False,k=k,refs=d['drift'],decisions=[])
    mem['order']={}
def rowid(b):return tuple(b['ids'])+(b['m'],b['t'],*b['cars'])
@lru_cache(maxsize=8)
def responses(k):return load(J/f'packet/{k}.pt')['response']
class Packet:
 def __init__(self,k,mem,pi=None,dry=False):
    self.mem=mem;self.k=k;self.stat,self.d=readpack(k,mem,pi,dry)
    self.sha=self.stat['sha']
    if pi is not None:ingest(mem,self.d)
    self.ce=self.d['ce']
    self.device=torch.device('cuda')
    self.drift=mem['gate']['refs']
    self.dx=self.drift['x'].to(self.device);self.du=self.drift['u'].to(self.device)
    self.new=sorted(mem['new']);self.old=sorted(mem['old'])
    self.resp=[(v,i) for v in mem['response'] for i in range(len(responses(v)))]
    self.fresh_old=[q for q in self.old if mem['old'][q][0]==k];self.fresh_new=[m for m in self.new if mem['new'][m]['k']==k]
    self.sources={};self.pairs={};self.held=[]
    for v in [k,k-1000]:
        if v<0:continue
        pack=self.d if v==k else load(J/f'packet/{v}.pt')
        gen,sig=get_actor(v)
        assert sig==pack['actor']==mem['index'][v]
        self.sources[v]=gen.to(self.device).requires_grad_(False)
        self.pairs[v]=[q for q in pack['pairs'] if not q['reserved']]
        if v==k:self.held=[q for q in pack['pairs'] if q['reserved']]
    self.strata={}
    for v,ls in self.pairs.items():
        for c in ('flip','incident','tie'):
            self.strata[v,c]=[i for i,p in enumerate(ls) if p['kind']==c]
    self.used=mem['uses']
    self.g=mem['order']
    self.cached=None
    for v in self.sources:assert len(self.pairs[v])>=8
 def select(self,s):
    # One immutable group for eight steps. Draw unique controls within each step.
    rng=np.random.default_rng(340000000+s)
    def choose(seq,n):
        if not seq:return []
        return [seq[i] for i in rng.choice(len(seq),min(n,len(seq)),replace=False)]
    def diverse(seq,fresh,n):
        x=choose(fresh,n//2)
        return (x+[i for i in choose(seq,n) if i not in x])[:n]
    new=diverse(self.new,self.fresh_new,12)
    old=diverse(self.old,self.fresh_old,24)
    resp=diverse(self.resp,[q for q in self.resp if q[0]==self.k],16)
    draws=[[] for _ in range(8)]
    n=8//len(self.sources)
    for v in self.sources:
        strata={c:rng.permutation(self.strata[v,c]).tolist() for c in ('flip','incident','tie')}
        rest=rng.permutation(len(self.pairs[v])).tolist()
        for f in range(8):
            selected=[]
            for j,c in enumerate(['flip','incident','tie','flip']*(n//4)):
                ls=strata[c]
                for a in [ls,rest]:
                    if not a:continue
                    pos=(f*(n//2)+j//3 if c=='flip' else f*(n//4)+j//4) if a is ls else f*n+j
                    val=next((a[(pos+l)%len(a)] for l in range(len(a)) if a[(pos+l)%len(a)] not in selected),None)
                    if val is not None:selected.append(val);break
            draws[f].extend((v,i) for i in selected)
    self.g.update(start=s,new=new,old=old,resp=resp,pairs=draws)
    self.cached=None
 def candidates(self,s):
    g=self.g;f=s-g['start'];assert 0<=f<8
    groups=[[],[],[]]
    def turn(a):
        if not a:return []
        j=f%len(a);return a[j:]+a[:j]
    for m in turn(g['new']):
        rec=self.mem['new'][m];v=ref(rec['key'])
        if len(v['v'])>1:
            candidates=np.flatnonzero(v['mask'].any(-1).all(0))
            if len(candidates):
                t=int(candidates[(s-1)%len(candidates)]);items=[(i,t) for i in range(len(v['v']))]
            else:
                items=[(i,int(z[(s-1)%len(z)])) for i in range(len(v['v'])) for z in [np.flatnonzero(v['mask'][i].any(-1))]]
        else:
            z=v['changes'];items=[(0,z[(s-1)%len(z)])]
        groups[0].append([(v['x'][i,t],v['a'][i,t],None,None,int(axis),(rec['k'],m,v['v'][i],t)) for i,t in items for axis in np.flatnonzero(v['mask'][i,t])])
    for m,i in turn(g['old']):
        key=self.mem['old'][m,i];v=ref(key);j=v['v'].index(i);L=int(v['T'][j])
        times=[0,v['critical'][j],max(0,L-4),min(L-1,10),min(L-1,30),min(L-1,45),min(L-1,60),L-1]
        t=times[f] if (g['start']//8)%2==0 else (s-1)%L
        groups[1].append([(v['x'][j,t],v['a'][j,t],None,None,axis,(key[0],m,i,t)) for axis in [0,1]])
    for v,i in turn(g['resp']):
        z=responses(v)[i];l=(s-1)%len(z['times'])
        x,y=z['x'][l];a,b=z['a'][l]
        groups[2].append([(x,a,y,b,ax,(v,z['m'],z['i'],z['times'][l],i)) for ax in (0,1) if abs(a[ax]-b[ax])>1e-6])
    chosen=[];used=set()
    for limits in [(12,12,8),(32,32,32)]:
        for h,ls in enumerate(groups):
            count=0
            for j,items in enumerate(ls):
                if (h,j) in used or len(chosen)+len(items)>32 or count+len(items)>limits[h]:continue
                used.add((h,j));count+=len(items)
                chosen.extend((h,*item) for item in items)
    if not chosen:raise RuntimeError(('empty real constraints',s))
    return chosen
 def sample(self,s):
    if tick(s).refresh:self.select(s)
    f=s-self.g['start'];ids=self.g['pairs'][f]
    assert len(ids)==len(set(ids))==8
    pairs=[self.pairs[v][i] for v,i in ids]
    chosen=self.candidates(s);self.g['frame']=f
    fields=dict(x=np.zeros((64,1126),'f'),a=np.zeros((64,2),'f'),fam=np.full(32,-1,np.int64),ax=np.zeros(32,np.int64))
    audit=[]
    for j,(h,x,a,y,b,ax,z) in enumerate(chosen):
        fields['x'][j]=x;fields['a'][j]=a;fields['fam'][j]=h;fields['ax'][j]=ax
        if y is not None:fields['x'][j+32]=y;fields['a'][j+32]=b
        audit.append([h,*z,ax]);self.used[(h,*z,ax)]+=1
    for (v,i),p in zip(ids,pairs):
        self.used[(3,v,p['m'],p['t'],*p['cars'])]+=1
        self.used[4,v,i]+=1
    log('samples.jsonl',dict(step=s,pairs=ids,rows=audit))
    fields.update({key:np.stack([p[key] for p in pairs]) for key in ('root','delta','mask','Y','seq','real','ok')})
    return {n:torch.as_tensor(x,device=self.device) for n,x in fields.items()},pairs
 def finish(self):
    report={}
    for i,n in enumerate(['new','old','response','roots','pairs']):
        c=[(k,v) for k,v in self.used.items() if k[0]==i];nr=sum(v for k,v in c)
        report[n]=dict(total=nr,unique=len(c),reuse=1-len(c)/max(1,nr) if nr else None,max_uses=max([v for _,v in c] or [0]))
        if i<3:report[n].update(maps=len(set(k[2] for k,v in c)),cars=len(set(k[2:4] for k,v in c)))
    return report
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
