"""Pilot35 disk-backed, versioned trajectories and independent event samplers."""
from net35 import *
from isolate35 import pool
from ops35 import age_bucket
from clock35 import TOTAL
from collections import defaultdict
from collections import Counter,deque
import json,csv,numpy as np,subprocess,pickle,zlib
from functools import lru_cache
def empty():
    return dict(rms={},search={},new={},old={},response={},uses=Counter(),mapuses=Counter(),damage={},order={},history=[],taught={},conflicts={},draws=Counter())
@lru_cache(maxsize=650)
def ref(key):
    k,m,kind=key
    assert m in pool and (kind in ('student','new') or kind.startswith('response'))
    return pickle.loads(zlib.decompress((J/f'packet/{k}.refs/{m}.{kind}').read_bytes()))
def readpack(k,mem,pi,dry):
    path=J/f'packet/{k}.pt';meta=path.with_suffix('.json')
    if pi is not None:
        assert k<=350000 and not k%1000
        a=digest(pi) if dry else freeze_actor(pi,k)
        if dry:assert meta.is_file()
        if not meta.exists():
            status('train',k,'collecting',actor=a)
            if k:
                for m,v in mem['taught'].items():
                    if m in mem['search']['hist']:mem['search']['hist'][m]['last_taught']=v
                atom(path.with_suffix('.request'),dict(**mem['search'],request=(RUN,k,a)))
            with (J/'logs/sample.log').open('a') as f:
                p=subprocess.run(['bash','cmd35.sh','packet35.py',str(k)],cwd=HOME,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=f,stderr=subprocess.STDOUT)
            if p.returncode and (J/'STOP').exists():raise InterruptedError
            p.check_returncode()
    stat=json.loads(meta.read_text())
    assert stat['run']==RUN and stat['sha']==sha(path) and stat['k']==k
    d=load(path);assert d['run']==RUN and d['actor']==stat['actor'] and d['k']==k
    if pi is not None:
        assert a==stat['actor']
        mem.update(search=d['hist'],uses=Counter(),mapuses=Counter(),draws=Counter())
        if dry:return stat,d
        for v in d['chosen']:log('enroll.jsonl',v)
        for v in d['follow']:
            v['sampled_again']=mem['taught'].get(v['m'],-1)>v['k']
            log('follow.jsonl',v)
        log('packets.jsonl',stat)
    return stat,d
def ingest(mem,d):
    k=d['k'];news=mem['new'];olds=mem['old'];responses=mem['response']
    winners={a['m']:a for a in d['solutions']}
    for m,b in d['base'].items():
        previous=news.get(m)
        stable=b['stable']
        # Retire failed anchors. The first successful capture time survives all confirmations.
        if stable:olds[m]=stable
        else:olds.pop(m,None)
        if m in responses:
            # Old feedback remains valid only while the underlying team is autonomous.
            responses[m]=[v for v in responses[m] if v['anchor'] and all(i in stable for i in v['cars'])]
        if previous and all(b['y'][i]==0 for i in previous['new']):
            news.pop(m,None)
        elif m not in winners:
            # A teacher which failed its next same-scene validation is not forced on the student.
            news.pop(m,None)
        if m not in winners:continue
        z=winners[m]
        # Compare an alternative on an identical observed root against a proven success.
        # Defer a conflicting prescription until two successful tests under successive students.
        f=ref(z['key']);clash=[]
        for j,i in enumerate(z['cars']):
            if i not in stable:continue
            prev=next(u for u in ref((stable[i],m,'student')) if u['i']==i)
            for a,t in enumerate(f['t']):
                ix=np.where(prev['t']==t)[0]
                if len(ix) and np.array_equal(f['x'][j,a],prev['x'][ix[0]]) and (np.abs(f['a'][j,a]-prev['a'][ix[0]])>np.array([.15,.06])).any():
                    clash.append(i);break
        if clash:
            key=(tuple(z['cars']),z['teacher'],tuple(z['rules']))
            prior=mem['conflicts'].get(m)
            mem['conflicts'][m]=(k,key)
            if prior is None or prior[1]!=key or prior[0]>=k:
                news.pop(m,None)
                continue
            for i in clash:stable.pop(i)
        else:mem['conflicts'].pop(m,None)
        news[m]=z
    for v in d['recover']:
        m=v['m']
        if not v['anchor'] and m not in news:continue
        rows=responses.setdefault(m,[])
        rows.append(v)
        if len(rows)>12:rows.pop(1)
    mem['history']=(mem['history']+[k])[-8:]
    mem['order']={}
def make_plan(d,mem):
    # Raw immutable records are dispersed over the packet. Plan only drawing opportunities.
    rng=np.random.default_rng(35007001+d['k'])
    plan=[defaultdict(list) for _ in range(1000)]
    for family in ('new','response','old'):
        for m,v in mem[family].items():
            if not v or m in d['reserved']:continue
            if family=='new':n=v['n']
            elif family=='response':n=sum(a['n'] for a in v)
            else:n=18
            depth=min(128,n*8)
            times=((np.arange(depth)+rng.uniform(.0,.96))*1000/depth).astype(int)
            times[0]=0
            for t in times:plan[t][family].append(m)
    return plan
@lru_cache(maxsize=8)
def past(k):return load(J/f'packet/{k}.pt')['fm']
class Packet:
 def __init__(self,k,mem,pi=None,dry=False):
    self.mem=mem;self.k=k
    self.stat,d=readpack(k,mem,pi,dry)
    self.sha=self.stat['sha'];self.d=d
    if pi is not None:ingest(mem,d)
    self.ce=d['ce'];self.held=d['held'];self.excluded=set(d['reserved'])
    self.plan=make_plan(d,mem)
    self.oldrefs=defaultdict(list)
    for m,ls in mem['response'].items():
        if m not in self.excluded:
            self.oldrefs[m]=[q for q in ls if q['anchor'] and q['k']<k]
    self.used=mem['uses'];self.caps=mem['mapuses']
    self.fm={j:(past(j) if j!=k else d['fm']) for j in mem['history']}
    rng=np.random.default_rng(35001001+k)
    self.fbins=[]
    for history in [False,True]:
        idx=[(v,i) for v,ls in self.fm.items() if (v!=k)==history for i,p in enumerate(ls) if p['m'] not in self.excluded]
        rng.shuffle(idx)
        self.fbins.append(idx)
    self.ages=defaultdict(list);self.ordinary={t[0]:t[-1] for t in d['ordinary']}
    for m,roles in mem['old'].items():
        if roles and m not in self.excluded:self.ages[age_bucket(k,min(roles.values()))].append(m)
    self.choices=mem['order'];self.choices.setdefault('fm',[0,0])
 def draw_f(self,s):
    out=[];chosen=set()
    # One current map at each available step, then distribute the rest and replay older transfers.
    count=min(8,len(self.fbins[0])*8//1000);count=max(1,count)
    requests=[0]*count
    if self.fbins[1]:requests.extend([1]*(((s-self.k-1)*count+2+count)//3-((s-self.k-1)*count+2)//3))
    for bucket in requests:
        ls=self.fbins[bucket];n=len(ls)
        for _ in range(min(n,128)):
            j=self.choices['fm'][bucket]%n;self.choices['fm'][bucket]+=1
            v,i=ls[j];p=self.fm[v][i]
            key=('wm',v,p['m'],i)
            if p['m'] in chosen or self.used[key]>=8 or self.caps[p['m']]>=128:continue
            chosen.add(p['m']);self.used[key]+=1
            out.append((v,i,p))
            break
    return out
 def age_choose(self,ls,rng,count):
    bins=defaultdict(list)
    for m in ls:
        if self.caps[m]>=128:continue
        bins[age_bucket(self.k,min(self.mem['old'][m].values()))].append(m)
    out=[]
    for i in (3,2,1):
        h=bins[i];rng.shuffle(h)
        h.sort(key=lambda m:-self.mem['damage'].get(m,0))
        q=min(4,count//3)
        used=h[:q//2];pool=h[q//2:];rng.shuffle(pool)
        out.extend(used+pool[:q-len(used)])
    if len(out)<count:
        rest=[m for h in bins.values() for m in h if m not in out]
        rng.shuffle(rest)
        for m in rest:
            age=age_bucket(self.k,min(self.mem['old'][m].values()))
            if sum(age_bucket(self.k,min(self.mem['old'][a].values()))==age for a in out)<4:out.append(m)
            if len(out)>=count:break
    rng.shuffle(out);return out[:count]
 def student(self,m,rng):
    ls=self.mem['old'][m]
    # Use one observed version for the entire group.
    v=min(ls.values());points=[u for u in ref((v,m,'student')) if ls.get(u['i'])==v]
    assert v<self.k and points
    return v,points
 def take(self,name,m,rng):
    order=self.choices;pos=order.get((name,m),0)
    if name=='old':
        v,pts=self.student(m,rng)
        seq=[]
        for u in pts:
            for q in range(len(u['t'])):
                a=(pos+q)%len(u['t']);key=(name,v,m,u['i'],int(u['t'][a]))
                if self.used[key]<8:
                    seq.append((u['x'][a],u['a'][a],key))
                    break
            else:return []
    else:
        items=([self.mem[name][m]] if name=='new' else list(self.mem[name][m]))
        if len(items)>1:
            rng.shuffle(items);items.sort(key=lambda u:((u['k']==self.k)!=(pos%4!=3)))
        for rec in items:
            v=rec['k'];p=ref(rec['key']);n=len(p['t'])
            if name=='new':
                chunks=np.array_split(np.arange(n),min(n,3))
                c=chunks[pos%len(chunks)];j=int(c[(pos//len(chunks))%len(c)])
                if pos%5==0 and rec['boundary']>0:j=int(np.argmin(abs(p['t']-rec['boundary'])))
            else:j=pos%n
            for l in range(n):
                a=(j+l)%n;key=(name,v,m,rec['key'][2],int(p['t'][a]))
                if self.used[key]<8:break
            else:continue
            seq=[(p['x'][i,a],p['a'][i,a],key) for i in range(len(rec['cars']))]
            break
        else:return []
    for key in {z[2] for z in seq}:self.used[key]+=1
    order[name,m]=pos+1
    return seq
 def checks(self,maps,rng):
    # Pairs of raw states only. A single point only validates two coordinates.
    xs=[];ys=[];mask=[];ids=[];old=[];ages=[]
    def add(m,x,a=None,v=None):
        pair=x.ndim==2
        xs.append(x if pair else np.stack([x,x]))
        if a is None:y=np.zeros(6,'f')
        elif pair:y=np.r_[a[0],a[1],a[1]-a[0]]
        else:y=np.r_[a,np.zeros(4,'f')]
        mask.append([1,1]+[int(pair)]*4);ys.append(y);old.append(a is not None)
        ids.append(m);ages.append(-1 if v is None else age_bucket(self.k,v))
    for b in (3,2,1):
        available=[m for m in self.ages[b] if m not in maps]
        if not available:continue
        rng.shuffle(available)
        available.sort(key=lambda m:-self.mem['damage'].get(m,0))
        pick=available[:2];tail=available[2:];rng.shuffle(tail)
        for m in pick+tail[:2]:
            rows=[r for r in self.oldrefs[m] if age_bucket(self.k,r['k'])==b]
            if rows:
                rec=rows[int(rng.integers(len(rows)))];p=ref(rec['key']);i=int(rng.integers(len(rec['cars'])));t=int(rng.integers(rec['n']))
                add(m,p['x'][i,t],p['a'][i,t],rec['k'])
            else:
                v,pts=self.student(m,rng);p=pts[int(rng.integers(len(pts)))];t=int(rng.integers(len(p['t'])))
                add(m,p['x'][t],p['a'][t],v)
    candidates=[m for m in self.ordinary if m not in maps and m not in ids]
    rng.shuffle(candidates)
    fm=self.d['fm'];idx=list(range(len(fm)));rng.shuffle(idx)
    for i in idx:
        p=fm[i];m=p['m']
        if m not in candidates:continue
        add(m,p['real'][:,0]);candidates.remove(m)
        if sum(not v for v in old)>=8:break
    for m in candidates[:16-sum(not v for v in old)]:add(m,self.ordinary[m])
    assert len(set(ids))==len(ids) and not maps.intersection(ids) and not all(old)
    return dict(maps=ids,ages=ages,x=np.stack(xs),y=np.stack(ys),mask=np.array(mask,bool),old=np.array(old,bool))
 def sample(self,s):
    rng=np.random.default_rng(350000000+s)
    data={};raw={};roles=Counter()
    plan=self.plan[s-self.k-1]
    fm=self.draw_f(s)
    used={p['m'] for v,i,p in fm}
    for name in ('new','old','response'):
        ls=plan.get(name,[])
        if name=='old':ls=self.age_choose(ls,rng,8)
        else:ls=rng.permutation(ls).tolist()
        rows=[];n=0;meta=[]
        for m in ls:
            if self.caps[m]>=128:continue
            z=self.take(name,m,rng)
            if not z:continue
            used.add(m);n+=1
            if name=='new':self.mem['taught'][m]=s
            rows.extend((x,y,1./len(z)) for x,y,key in z)
            for x,y,key in z:
                roles[name]+=1
                self.mem['draws'][name+str(age_bucket(self.k,key[1]))]+=1
                meta.append(key)
            if n>=8:break
        raw[name]=meta
        if rows:
            x,y,w=zip(*rows);data[name]=(np.stack(x),np.stack(y),np.asarray(w,'f')[:,None],n)
    for m in used:self.caps[m]+=1
    assert not used.intersection(self.excluded)
    for v,i,p in fm:self.mem['draws']['wm'+str(age_bucket(self.k,v))]+=1
    other={r[0] for r in self.ce[s-self.k-1::1000]}|set(getattr(self,'exclude_ce',()))
    grd=self.checks(used|other,rng)
    # Record exactly the input identities consumed, for prefix replay and independent counts.
    log('samples.jsonl',dict(step=s,wm=[(v,i,p['m']) for v,i,p in fm],**raw,guard=grd['maps'],age=grd['ages']))
    return data,fm,grd
 def finish(self):
    a={}
    for name in ('new','old','response','wm'):
        ls=[(u,v) for u,v in self.used.items() if u[0]==name]
        a[name]=dict(count=sum(n for _,n in ls),distinct=len(ls),maps=len({j[2] for j,w in ls}),maximum=max((n for _,n in ls),default=0))
        assert a[name]['maximum']<=8
    a['max_map']=max(self.caps.values(),default=0)
    assert a['max_map']<=128
    a['ages']=dict(self.mem['draws'])
    return a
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
