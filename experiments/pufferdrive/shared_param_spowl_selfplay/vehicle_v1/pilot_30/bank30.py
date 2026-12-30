"""P30 training-only sampling, per-scene follow-up and native extra task supervision."""
from net30 import *
from collections import Counter,defaultdict,deque
import subprocess,csv,numpy as np
from clock30 import due as expected,BUDGET
geo={int(r['map_id']):float(r['initial_distance']) for r in csv.DictReader((J/'proof/pool.csv').open())}
pool=set(geo);assert len(pool)==5428
def band(m):return int(geo[m]>=20)+int(geo[m]>=40)
def stratified(ids,rng):
    bins=[rng.permutation(sorted(m for m in ids if band(m)==i)).tolist() for i in range(3)]
    order=rng.permutation(3)
    return [bins[j][i] for i in range(max(map(len,bins))) for j in order if i<len(bins[j])]
def empty():
 return dict(hist={},queue={},N={},R={},uses={},contents={},cursor={},effects={},window=[],noise=None,retry=[],dirempty=0)

def enroll(mem,k,ids,name):
    rng=np.random.default_rng(30110000+k+ord(name))
    order=stratified(ids,rng)
    if name=='R':
        parts=[[],[]]
        for m in order:parts[int(mem['hist'][m]['tests']>1 and k-mem['hist'][m]['last_success']>9000)].append(m)
        order=[p[i] for i in range(len(order)) for p in parts if i<len(p)]
    selected=order[:4 if name=='R' else 8]
    for m in (ids if name=='R' else selected):
        for lag in ([1,3,5,10] if name=='F' else [1,5,10,30] if m in selected else [1]):
            mem['queue'].setdefault(k+1000*lag,[]).append(dict(m=m,origin=k,group=name,lag=1000*lag,
              effect=k if name=='F' else mem[name][m]['s']))
    log('enroll.jsonl',dict(k=k,name=name,eligible=ids,sampled=selected,next_all=name=='R'))

def update_history(mem,k,d):
    hist=mem['hist'];f=[];gg=d['gate']
    due=mem['queue'].pop(k,[])
    assert due==d['due'] and not any(t<k for t in mem['queue'])
    eligible=gg['rows'][:24]
    if len(gg['rows'])>24:
        # First-packet reflow incident. The extra trials remain charged in the immutable ledger.
        assert k==0 and len(gg['rows'])==46 and not gg['bad']
        from direction30 import calc
        assert all(gg[role]==[calc(eligible,i,role) for i in (0,1)] for role in ('gate','audit'))
    mem['window']=[r for r in mem['window'] if r['k']>=k-3000]+eligible
    mem['noise']=gg['noise'];assert mem['noise'] is not None
    mem['dirempty']=0 if any(v['axis']==0 and v.get('significant') and v['role']=='gate' for v in gg['rows']) else mem['dirempty']+1
    if mem['dirempty']>=3:log('warnings.jsonl',dict(k=k,reason='no_longitudinal',packs=mem['dirempty'],sat=gg['saturated']))
    by={v['m']:v for v in d['records']}
    retry=[]
    for item in due:
        v=by[item['m']]
        log('follow.jsonl',dict(**item,k=k,dt=k-item['effect'],y=v['y'],T=v['T'],now=v['group']))
        if v['y']:retry.append(v['m'])
    mem['retry']=list(dict.fromkeys(retry))
    for v in d['records']:
        m=v['m'];assert m in pool
        h=hist.setdefault(m,dict(streak=0,tests=0,recent=[],versions=[]));h['tests']+=1
        if v['y']==0:
            h['streak']+=1;h['last_success']=k;h['trajectory']=(k,v['idx'])
            h['versions']=(h['versions']+[k])[-6:]
            if 'first' not in h:
                h['first']=k;f.append(m);assert v['group']=='F'
            if h['streak']>=3:h['lost']=False
        else:
            h['streak']=0
            if 'first' in h:h['lost']=True
        h['last']=v['y'];h['at']=k;h['recent']=(h['recent']+[(k,v['y'])])[-6:]
    enroll(mem,k,f,'F')
    mem['R']={}
    mem['cursor']={}

def packet_csv(meta):
    with (J/'logs/packets.csv').open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['packet_start',*BUDGET,'total'])
        if not meta['k']:w.writeheader()
        w.writerow(dict(packet_start=meta['k'],**{i:meta['ledger'].get(i,0) for i in BUDGET},total=meta['cost']))
class Packet:
 def __init__(self,k,mem,pi=None,dyn=None):
    self.k=k;self.mem=mem;dst=J/f'packet/{k}.pt';meta=dst.with_suffix('.json')
    if pi is not None:
        a=freeze_actor(pi,k);fd=freeze_dynamics(dyn,k)
        if not meta.exists():
            status('train',k,'collecting',actor=a)
            atom(J/'request.pt',dict(k=k,actor=a,mem=mem))
            with (J/'logs/sample.log').open('a') as f:
                v=subprocess.run(['bash','cmd30.sh','packet30.py',str(k)],cwd=HOME,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=f,stderr=subprocess.STDOUT)
            log('exit.jsonl',dict(role='sample',k=k,rc=v.returncode))
            v.check_returncode()
    self.meta=json.loads(meta.read_text())
    self.sha=self.meta['sha']
    assert self.sha==sha(dst)
    d=load(dst)
    assert d['k']==k and d['run']==RUN and self.meta['actor']==d['actor']
    if pi is not None:
        assert d['actor']==a and d['request']['mem']==mem
        assert fd==d['gate']['fhash']
        assert self.meta['raw_sha']==sha(J/f'packet/raw_{k}.pt')
        update_history(mem,k,d);packet_csv(self.meta)
    self.gate=d['gate'];self.q=[t['q'] for t in self.gate['gate']]
    self.ce=d['ce'];self.pairs=d['pairs'];self.ranks=d['rank'];self.teach=defaultdict(list)
    self.rankplan=defaultdict(list)
    for name in ('rescue','break'):
        rows=[p for p in self.ranks if p['side']==name][:4]
        for i,p in enumerate(rows*4):self.rankplan[(i*16)//(len(rows)*4)].append(p)
    if k:
        self.pairs=self.pairs+load(J/f'packet/{k-1000}.pt')['pairs']
    for r in d['teach']:
        assert r['m'] in pool and r['k']==k and r['mask'].any()
        self.teach[r['group'][0]].append(r)
    for v in self.teach.values():
        v.sort(key=lambda r:(r['group'].endswith('+'),r['m']))
    print('BANK',k,self.sha,len(d['pairs']),len(d['rank']),Counter(r['group'] for r in d['teach']),flush=True)
 def roots(self,s):
    used=self.mem['uses'];cnt=self.mem['contents'];out=[]
    for ax in [(s-1)//8%2,1-(s-1)//8%2]:
        eligible=[r for r in self.pairs if used.get(r['id'],0)<6 and cnt.get(r['content'],0)<6 and
                    all(q['m']!=r['m'] for q in out)]
        if not eligible:break
        def order(r):
            return (r['ax']!=ax,r['k']!=self.k,used.get(r['id'],0),not r['ok'][1],abs(r['speed'])<2.,r['tag']=='uniform_extra')
        r=min(eligible,key=order)
        assert 0<=self.k-r['k']<=1000 and r['m'] in pool
        out.append(r)
        for d,i in [(used,r['id']),(cnt,r['content'])]:d[i]=d.get(i,0)+1
    return out
 def behavior(self,s):
    out=[]
    rng=np.random.default_rng(29120000+s)
    for g in 'NFKR':
        poolg=self.teach[g]
        if not poolg:continue
        slot=(s-1-self.k)//16
        for ix in range(min(4,len(poolg))):
            v=poolg[(slot*4+ix)%len(poolg)]
            ids=[];n=len(v['x']);n0=v['n0']
            pairs=v['pairs'];paired=0
            if pairs:
                for j in rng.choice(len(pairs),min(2,len(pairs)),replace=False):
                    ids.extend(pairs[j]);paired+=1
            if n>n0 and not pairs:ids.append(int(rng.integers(n0,n)))
            # Always retain reachable positions of the unperturbed source.
            l=min(n0,8-len(ids))
            rest=np.delete(np.arange(n0),v['first'])
            ids.append(v['first'])
            if l>1:ids.extend(int(rng.choice(c)) for c in np.array_split(rest,l-1))
            x=np.zeros((8,1126),'f');y=np.zeros((8,2),'f');mask=np.zeros_like(y)
            x[:len(ids)]=v['x'][ids];y[:len(ids)]=v['a'][ids];mask[:len(ids)]=v['mask']
            info=dict(g=g,detail=v['group'],m=v['m'],source=v['source'],axis=v['mask'].tolist(),pair=paired,
                  states=[v['desc'][j] for j in ids])
            out.append((info,x,y,mask))
    assert len(out)==len({v[0]['m'] for v in out})<=16
    return out
 def segments(self,s):
    cur=self.mem['cursor'];taken=set();rows=[]
    for g in 'NRFK'+'NR'*3+'FK'*3:
        if len(rows)==4:break
        elig=[r for r in self.teach[g] if r['windows']]
        if not elig:continue
        i=cur.get(g,0);v=elig[i%len(elig)]
        m=v['m']
        if m in taken:continue
        taken.add(m);cur[g]=i+1
        j=cur.get(m,0);cur[m]=j+1
        w=v['windows'][j%len(v['windows'])]
        loc=v['desc'].index((w['idx'],w['t']))
        assert v['desc'][loc+3]==(w['idx'],w['t']+3)
        q=min(self.q[ax] for ax in (0,1) if v['mask'][ax])
        rows.append(dict(x=v['x'][loc:loc+4],a=v['a'][loc:loc+3],mask=v['mask'],q=q,
             info=dict(**w,g=g,detail=v['group'],m=m,source=v['source'],cycle=j//len(v['windows'])+1)))
    return rows
 def sample(self,s):
    k,r,b,seg=expected(s);assert k==self.k
    roots=self.roots(s) if r else []
    labels=self.behavior(s) if b else []
    ranking=self.rankplan[(s-k-1)//64] if (s-k-1)%64==0 else []
    return roots,labels,ranking,self.segments(s) if seg else []
 def note(self,v,s):
    name=v['detail']
    if name in ('N','R'):self.mem[name].setdefault(v['m'],dict(s=s,k=self.k,src=v['source']))
 def finish(self):
    for group in ('N','R'):
        enroll(self.mem,self.k,[m for m,d in self.mem[group].items() if d['k']==self.k],group)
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

def rank(ag,p):
    x=torch.as_tensor(p['x'],device=ag.device)
    with torch.no_grad():
        z=ag.model.encode(x[-1:],None)
        if len(x)==4:
            v=ag.model.encode(x[:1],None)
            for a in torch.as_tensor(p['prefix'][-3:],device=ag.device):
                v=ag.model.next(v,a[None],None)
            z=torch.cat([z,v])
    n=len(z);a=torch.as_tensor(np.stack([p['good'],p['bad']]),device=ag.device)
    z=z.repeat_interleave(2,0)
    logits=ag.predictions(z,a.repeat(n,1),'task_values')
    remain=(90*z[:,-1:]).round()
    assert logits.shape==(5,2*n,93) and bool((remain>p['R1']).all())
    logp=logits.masked_fill(~((ag.bins<remain)|(ag.bins>=90)),-torch.inf).log_softmax(-1)
    goal=torch.logsumexp(logp[:,:,:90],(0,2))
    fail=torch.logsumexp(logp[:,:,90:],(0,2))
    scores=(goal-fail).view(n,2)
    return F.softplus(scores[:,1]-scores[:,0]).mean(),scores.detach()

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
        womd=bank.ce[(s-bank.k-1)//8::125] if (s-1)%8==0 else []
        parts=[from_windows(ag,q) for q in (rows,womd) if q]
        return (ag.cfg.value_coef*.1*sum(parts) if parts else None),len(rows),len(womd)
