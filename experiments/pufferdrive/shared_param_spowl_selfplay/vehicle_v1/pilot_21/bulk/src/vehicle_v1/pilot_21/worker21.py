"""Isolated deterministic WOMD fork service. No learner, no train RNG, no test feedback."""
import sys,os,time,hashlib,json,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
import collect17 as s
from cohorts17 import initial
root=Path(__file__).resolve().parent

def torchload(p):
    return torch.load(p,weights_only=False,map_location='cpu',mmap=True)

def hasher(*xx):
    h=hashlib.sha256()
    for x in xx:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()

def sample(m,t=0,L=0,how='auto',action=None):
    return dict(m=int(m),t=int(t),L=int(L),how=how,action=action)
def yes(r):return r['y']==0
def eq(a,b):
    return a['T']==b['T'] and a['y']==b['y'] and a['hash']==b['hash']
def angle(m):
    z=initial(Path(s.TROOT),m)
    assert (z['track_id'],z['scenario_id'])==(int(s.roster[m]['track_id']),s.roster[m]['scenario_id'])
    return z['initial_distance'],z['bearing_deg']

@torch.inference_mode()
def drive(jobs):
    # Fixed-width CPU actor, so changing the fork batch cannot change its GEMM layout.
    result=[]
    for start in range(0,len(jobs),32):
        js=jobs[start:start+32];n=len(js)
        env=s.environment([s.roster[j['m']] for j in js],s.TROOT)
        end=np.zeros(n,int);y=np.full(n,-1,int)
        X=np.zeros((n,90,1126),'f');A=np.zeros((n,90,2),'f')
        inp=np.zeros((32,1126),'f')
        try:
            for t in range(90):
                live=y<0
                if not live.any():break
                x=env.actor_observations()[:,0]
                X[live,t]=x[live]
                inp[:n]=x
                a=np.zeros((n,env.cap,2),'f')
                a[:,0]=s.pi(s.encode(inp),s.m).numpy()[:n]
                for i,j in enumerate(js):
                    h=t-j['t']
                    if live[i] and 0<=h<j['L']:
                        d=j['action']
                        a[i,0]=np.clip(a[i,0]+d,-1,1) if j['how']=='near' else d if d.ndim==1 else d[h]
                A[live,t]=a[live,0]
                u=env.step_all_agents(a,live);hit=u['events'][:,0]
                done=live&((hit>0)|u['terminated'][:,0].astype(bool)|u['truncated'][:,0].astype(bool))
                y[done]=np.where(hit[done]>0,hit[done],np.where(u['reached'][done,0],0,3))
                end[done]=t+1
            assert (end>0).all()
            for i,j in enumerate(js):
                T=int(end[i]);x=X[i,:T].copy();a=A[i,:T].copy()
                assert np.isfinite(x).all() and np.max(np.abs(a))<=1
                result.append(dict(m=j['m'],x=x,a=a,T=T,y=int(y[i]),hash=hasher(x,a),t=j['t'],how=j['how'],L=j['L']))
        finally:env.close()
    return result

def windows(row,k,rg):
    a,x,T,y=row['a'],row['x'],row['T'],row['y']
    # Uniform branch candidates must have no remaining outside actions after the fourth action.
    if T<4:return []
    start=max(0,min(T,row['t']+row['L'])-4) if row['how']!='auto' else 0
    return [(k,torch.tensor(x[t]),torch.tensor(x[t+3]),torch.tensor(a[t:t+4]),T-t-4 if y==0 else y+89,0)
          for sl in np.array_split(np.arange(start,T-3),min(4,T-3-start)) for t in [int(rg.choice(sl))]]

class Cycle:
    def __init__(self,arm,packet,k,prev,sha):
        self.out=root/'bulk'/arm/'pairs'
        self.packet=packet;self.k=k;self.sha=sha
        self.rng=np.random.default_rng(2026122300+k)
        self.wrng=np.random.default_rng(2026122400+k)
        self.pool=s.load(root/'split.json')['uniform']
        self.mem=prev.get('mem',{})
        self.hist=prev.get('hist',{})
        self.prev=prev.get('pairs',[])
        self.pairs=[];self.ce=[];self.stats=Counter()
        self.base={};self.offers=[];self.trace=[];self.assist=[]
        self.supp=0;self.begin=time.monotonic()
        self.limit=600 if k else 1624
        self.hazard={};self.boundary={};self.init21(arm,prev)
    def init21(self,arm,prev):
        self.full=arm in ('D','Dcheck','Split','Twin','zero','Formal')
        self.newrng=np.random.default_rng(20261223000+self.k)
        if 'past21' in prev:
            self.freq,self.seen,self.recent=prev['past21']
        elif self.k:
            assert self.k==100000
            old=json.loads((root/'evidence/past.json').read_text())
            self.freq,self.seen,self.recent=({int(i):x for i,x in old[k].items()} for k in ('freq','last','recent'))
        else:self.freq,self.seen,self.recent={},{},{}
        self.pseg=prev.get('segments',{})
        self.segments={};self.guards=[];self.follow=[];self.pguard=prev.get('guards',[])
        self.credits=Counter();self.evidence={};self.proposals=[]
        self.cover={}
    def added(self,jobs,cat):
        if not jobs:return []
        quota={'entry':36,'protect':32,'previous':16,'recheck':12}
        out=drive(jobs)
        for j,r in zip(jobs,out):
            plus=self.credits[cat]>=quota[cat]
            self.credits[cat]+=1
            self.stats.update(runs=1,steps=r['T'],extra=int(plus),extra_steps=r['T']*int(plus),added=1,added_steps=r['T'])
            assert self.stats['extra']<=12*192
            self.trace.append(dict(**{k:v for k,v in r.items() if k not in ('x','a')},batch=self.supp,extra=bool(plus),
                    cat=cat,action=j['action'].tolist() if j['action'] is not None else None))
        return out
    def previous(self):
        if not self.full:return
        for m,p in self.pseg.items():
            b=self.base[m];l=p['l'];r=p['r'];tape=p['tape']
            def job(u,v):return sample(m,u,max(0,v-u),'revisit',tape[u-l:v-l])
            old,head,tail=self.added([job(l,r),job(l+1,r),job(l,r-1)],'previous')
            rec=dict(m=m,id=p['id'],auto=b['y'],prior=r-l,old=old['y'],minus_first=head['y'],minus_last=tail['y'],k=self.k)
            self.follow.append(rec)
            if yes(b):continue
            opts=[v for v in (head,tail,old) if yes(v) and v['L']]
            if not opts:continue
            shortest=min(opts,key=lambda a:(a['L'],float(np.linalg.norm(a['a'][a['t']]-b['a'][a['t']]))))
            stall=0 if shortest['L']<r-l else p['stall']+1
            rec['stall']=stall
            if stall<2:
                shortest['how']='revisit'
                self.offer(shortest)
    def choose21(self):
        def order(r):
            m=r['m']
            return (int(self.k-self.seen.get(m,-200000)<10000),int('first' in self.hist.get(m,{})),self.freq.get(m,0),r['L'],m)
        pool={};breaks=[]
        for r in sorted(self.offers,key=lambda r:(r['how']!='old',r['L'])):
            if yes(r):pool.setdefault(r['m'],r)
            else:
                breaks.append(r)
                self.hazard.setdefault(r['m'],r)
        old=sorted([v for v in pool.values() if v['how']=='old'],key=order)
        other=sorted([v for v in pool.values() if v['how']!='old'],key=order)
        n=other[:2]+old[:2]
        n+=sorted(other[2:]+old[2:],key=order)[:4-len(n)]
        self.proposals.extend(dict(m=q['m'],source=q['how'],priority=order(q),hash=q['hash'],selected=any(x is q for x in n)) for q in pool.values())
        return n+breaks
    def bridge(self,p):
        m=p['m'];b=self.base[m];e=p['entry'];right=p['t']+1
        seq=np.vstack((p['prefix'],p['good']))
        assert not yes(b) and np.array_equal(b['a'][:e],seq[:e])
        cache={}
        def job(l,r):return sample(m,l,r-l,'segment',seq[l:r])
        def run(l,r):
            if l==r:return b
            if (l,r) not in cache:cache[l,r]=self.added([job(l,r)],'entry')[0]
            return cache[l,r]
        # Reuse only same-version outcomes of the original, already replayed exit.
        neg,pos=self.boundary[m]
        cache[e,right]=pos;cache[e,right-1]=neg
        assert yes(pos) and not yes(neg) and [neg['hash'],pos['hash']]==p['ends']
        l,r=e,right
        while True:
            lo,hi=l,r
            while hi-lo>1:
                u=(lo+hi)//2
                if yes(run(u,r)):lo=u
                else:hi=u
            l=lo
            if not yes(run(l,r-1)):break
            lo,hi=l,r-1
            while hi-lo>1:
                u=(lo+hi)//2
                if yes(run(l,u)):hi=u
                else:lo=u
            r=hi
        g,f,end=run(l,r),run(l+1,r),run(l,r-1)
        first=run(l,l+1)
        g2,f2=self.added([job(l,r),job(l+1,r)],'recheck')
        assert eq(g,g2) and eq(f,f2) and yes(g) and not yes(f) and not yes(end)
        assert min(b['T'],g['T'],f['T'])>l and g['T']>=r and end['T']>=r
        assert np.array_equal(g['a'][:l],b['a'][:l]) and np.array_equal(f['a'][:l+1],b['a'][:l+1])
        assert np.array_equal(g['x'][:l+1],b['x'][:l+1]) and np.array_equal(f['x'][:l+1],b['x'][:l+1])
        assert np.array_equal(g['a'][l:r],seq[l:r]) and np.array_equal(f['a'][l+1:r],seq[l+1:min(r,f['T'])])
        assert np.array_equal(g['x'][:r],end['x'][:r]) and np.linalg.norm(g['a'][l]-b['a'][l])>=1.e-6
        # Only the real verified successful tape supplies demonstrations.
        ix=np.linspace(l,r-1,min(8,r-l)).astype(int)
        stall=next((q.get('stall',0) for q in self.follow if q['m']==m),0) if p['source']=='revisit' else 0
        detail=dict(l=l,r=r,original=right-e,first=first['y'],left=f['y'],right=end['y'],win=g['y'],autonomous=b['y'],
              id=p['id'],m=m,k=self.k,sha=self.sha,stall=stall,source=p['source'],indices=ix.tolist(),track=p['track'],scenario=p['scenario'],
              hashes=[v['hash'] for v in [b,g,f,end,first]],T=[v['T'] for v in [b,g,f,end,first]],verified=True)
        self.segments[m]=dict(**detail,x=g['x'][ix].copy(),a=g['a'][ix].copy(),tape=g['a'][l:r].copy(),bad=b['a'][l].copy(),full_x=g['x'][l:r].copy())
        self.evidence[p['id']]=detail
    def protect(self):
        proofs={}
        def record(m,t,g,bad,origin):
            assert yes(g) and not yes(bad) and t<min(g['T'],bad['T'])
            assert np.array_equal(g['x'][:t+1],bad['x'][:t+1]) and np.array_equal(g['a'][:t],bad['a'][:t])
            a=g['a'][t];v=bad['a'][t]
            if np.linalg.norm(np.arctanh(np.clip(v,-.999,.999))-np.arctanh(np.clip(a,-.999,.999)))<=1e-6:return
            proofs[m]=dict(k=self.k,m=m,t=t,sha=self.sha,x=g['x'][t].copy(),good=a.copy(),bad=v.copy(),
                 scenario=s.roster[m]['scenario_id'],track=int(s.roster[m]['track_id']),source=origin,autonomous=True,
                 win=g['T'],fail=bad['T'],y=bad['y'],hashes=[g['hash'],bad['hash']],verified=True)
        for p in self.pairs:
            if p['autowin']:
                record(p['m'],p['t'],self.base[p['m']],self.boundary[p['m']][1],'verified_autonomous')
        prior={v['m']:v for v in self.pguard}
        choices=[];layers=[[],[],[]]
        for m,b in self.base.items():
            if not yes(b) or m in proofs:continue
            h=self.hist.get(m,{})
            ix=0 if m in self.pseg or m in prior or h.get('switches',0)>1 else 2 if h.get('streak',0)>1 else 1
            layers[ix].append(m)
        for layer in layers:self.newrng.shuffle(layer)
        for z in layers:z.sort(key=lambda m:(m not in self.pseg,m not in prior,m not in self.hazard,self.base[m]['T']<60))
        while sum(map(len,layers)) and len(choices)<32:
            for i in (0,1,2):
                if layers[i] and len(choices)<32:choices.append(layers[i].pop(0))
        jobs=[];sources=[]
        for n,m in enumerate(choices):
            b=self.base[m];old=self.hist.get(m,{}).get('tape')
            t=int(self.newrng.integers(0,b['T']))
            v=None
            if m in self.pseg and self.pseg[m]['l']<b['T']:
                t=self.pseg[m]['l'];v=self.pseg[m]['bad'];src='withdrawn'
            elif m in prior and prior[m]['t']<b['T']:
                t=prior[m]['t'];v=prior[m]['bad'];src='confirmed_past'
            elif m in self.hazard:
                alt=self.hazard[m];e=alt['t'];u=min(alt['T'],e+alt['L'],b['T'])
                t=e+int(np.argmax(np.linalg.norm(alt['a'][e:u]-b['a'][e:u],axis=1)))
                v=alt['a'][t];src='observed_failure'
            elif old is not None and n%4==0:
                d=min(len(old),b['T']);t=int(np.argmax(np.linalg.norm(b['a'][:d]-old[:d],axis=1)))
                if np.linalg.norm(old[t]-b['a'][t])>1.e-5:v=old[t];src='observed_drift'
            if v is None or np.linalg.norm(v-b['a'][t])<1e-6:
                v=b['a'][t].copy();axis=0 if n%5==0 else 1
                if old is None or t>=b['T']-2:t=min(b['T']-1,b['T']//2)
                v=b['a'][t].copy();v[axis]=-1. if v[axis]>=0 else 1.;src='axis'+str(axis)
            jobs.append(sample(m,t,1,'guard',v));sources.append(src)
        res=self.added(jobs,'protect')
        hits=[i for i,r in enumerate(res) if not yes(r)]
        for i in hits:
            m=choices[i];g=self.base[m];j=jobs[i]
            g2,b2=self.added([sample(m,how='guard_auto'),j],'recheck')
            assert eq(g2,g) and eq(b2,res[i])
            record(m,j['t'],g,b2,sources[i])
        # Bounded top-up uses the same successful trajectories, testing unused one-axis alternatives.
        if len(proofs)<2:
            tests=[]
            for m in sorted(self.base,key=lambda x:-self.base[x]['T']):
                b=self.base[m]
                if not yes(b) or m in proofs:continue
                t=int(np.argmax(np.abs(b['a'][:max(1,b['T']-2),1])))
                v=b['a'][t].copy();v[1]=-1. if v[1]>=0 else 1.
                tests.append(sample(m,t,1,'guard_topup',v))
                if len(tests)>=64:break
            for j,r in zip(tests,self.added(tests,'protect')):
                if yes(r):continue
                m=j['m'];g=self.base[m]
                g2,b2=self.added([sample(m,how='guard_auto'),j],'recheck')
                assert eq(g2,g) and eq(b2,r)
                record(m,j['t'],g,b2,'axis_retry')
                if len(proofs)>=3:break
            self.stats['guard_supplement']=len(tests)
        self.guards=list(proofs.values())
        self.cover=dict(checked=len(jobs),fail=len(hits),released=len(jobs)-len(hits),sources=dict(Counter(sources)))
    def extras(self):
        for p in self.pairs:
            if p['side']=='rescue':
                m=p['m'];self.freq[m]=self.freq.get(m,0)+1;self.seen[m]=self.k
                if self.full:self.bridge(p)
        if self.full:self.protect()
        for m,b in self.base.items():
            self.recent[m]=(self.recent.get(m,[])+[b['y']])[-5:]
        self.bg=np.stack([self.base[m]['x'][int(self.newrng.integers(0,self.base[m]['T']))] for m in self.uniform_ids])

    def run(self,jobs):
        if not jobs:return []
        a=drive(jobs)
        for r,j in zip(a,jobs):
            incr=self.stats['runs']-self.stats['added']>=self.limit or self.supp>0
            self.stats.update(runs=1,steps=r['T'],extra=int(incr),extra_steps=int(incr)*r['T'])
            self.trace.append(dict(**{k:v for k,v in r.items() if k not in ('x','a')},batch=self.supp,extra=bool(incr),
                   action=j['action'].tolist() if j['action'] is not None else None))
            if j['how']=='auto':
                assert j['m'] not in self.base
                self.base[j['m']]=r
        return a
    def offer(self,r):
        b=self.base[r['m']];t=r['t']
        if t>=b['T']:
            assert eq(b,r)
            self.stats['missing']+=1
            return False
        assert np.array_equal(b['x'][:t+1],r['x'][:t+1]) and np.array_equal(b['a'][:t],r['a'][:t])
        if np.array_equal(b['a'],r['a']):
            self.stats['same']+=1
            return False
        if yes(b)!=yes(r):
            self.offers.append(r)
            self.stats['flip_'+r['how']]+=1
        return True
    def uniform(self,ids):
        starts=[12*((i//8)%2) for i in range(len(ids))]
        bs=self.run([sample(m) for m in ids])
        near=self.run([sample(m,t,3,'near',.18*np.array([math.cos(i*math.pi/4),math.sin(i*math.pi/4)],'f'))
               for i,(m,t) in enumerate(zip(ids,starts))])
        wide=self.run([sample(m,t,3,'wide',self.rng.uniform(-1,1,2).astype('f')) for m,t in zip(ids,starts)])
        self.stats['uniform_success']=sum(map(yes,bs))
        for i,(b,n,w) in enumerate(zip(bs,near,wide)):
            m=b['m'];seen=set();group=[]
            for j,r in enumerate((b,n,w)):
                if j and not self.offer(r):continue
                if r['hash'] in seen:continue
                seen.add(r['hash'])
                v=windows(r,self.k,self.wrng)
                if v:
                    for w in v:
                        if j:assert 90-round(float(w[1][-2])*90)+4>=min(r['T'],r['t']+r['L'])
                    group.append((m,-(3*i+j+1),v))
                else:self.stats['early']+=1
            if group:self.ce.append(group)
    def trial(self,b,i,boost=False):
        m=b['m'];T=b['T'];dist,ang=angle(m)
        t=int([0,0,12,6,24,T//2][i%6]);t=min(t,T-1)
        L=min([6,12,20,3,8,16,30][i%7],T-t+15)
        if yes(b):
            d=np.array([-.95 if i%3==0 else .95,(-1)**i],'f')
        else:
            d=self.rng.uniform(-1,1,2).astype('f')
            if boost or i%3==0:
                t=0
                d=np.array([.85 if i%3 else .3,np.clip(ang/35,-1,1)],'f')
                if i%2:d[1]*=-1
                L=min(55,8+int(dist*.65)) if boost else L
        return sample(m,t,L,'explore',d)
    def special(self):
        rg=self.rng
        previous=[r for r in self.prev if r['side']=='rescue']
        old=[m for m,h in self.hist.items() if h.get('tape') is not None and m not in self.base]
        rg.shuffle(old)
        buckets=[sorted(old,key=lambda m:-self.hist[m]['last']),sorted(old,key=lambda m:-self.hist[m]['streak']),
                 sorted(old,key=lambda m:-self.hist[m]['switches'])]
        sel=[]
        for j in range(32):
            m=next((m for m in buckets[j%3] if m not in sel),None)
            if m is None:break
            sel.append(m)
        failed=[r['m'] for r in previous if r['m'] not in self.base and r['m'] not in sel]
        others=[m for m,h in self.hist.items() if h['y'] and m not in self.base and m not in sel+failed]
        rg.shuffle(others)
        bins=defaultdict(list)
        for m in sorted(others,key=lambda m:-self.hist[m]['seen'])[:160]:
            d,a=angle(m);bins[d<30,abs(a)<25,a<0].append(m)
        while len(failed)<32 and any(bins.values()):
            for v in bins.values():
                if v and len(failed)<32:failed.append(v.pop(0))
        reserve=[m for m in rg.permutation(self.pool).tolist() if m not in self.base and m not in sel+failed]
        sel+=reserve[:32-len(sel)]
        failed+=reserve[32:64-len(failed)]
        assert len(set(sel+failed))==64
        auto=self.run([sample(m) for m in sel+failed])
        branch=[]
        for i,b in enumerate(auto):
            m=b['m'];h=self.hist.get(m,{})
            tape=h.get('tape')
            if i<32 and tape is not None:
                self.stats['reopen']+=1
                if not yes(b):
                    self.stats['regressed']+=1
                    branch.append(sample(m,0,len(tape),'old',tape))
                continue
            branch.append(self.trial(b,i))
        for r in self.run(branch):
            self.offer(r)
            if r['how']=='old':assert yes(r),'old success tape no longer reproducible'
        for r in previous:
            m=r['m'];p=r['prefix'];T=len(p);b=self.base[m]
            small=self.run([sample(m,0,T,'one_less',p)])[0] if T else b
            self.assist.append(dict(sid=r['id'],m=m,help=T,y=small['y'],autonomous=b['y']))
            if T and yes(small) and not yes(b):self.offer(small)
    def locate(self):
        selected={p['m'] for p in self.pairs}
        count=Counter(p['side'] for p in self.pairs)
        rows=[]
        for r in self.choose21():
            m=r['m'];b=self.base[m];side='rescue' if yes(r) else 'break'
            if m in selected or count[side]>=4:continue
            selected.add(m);count[side]+=1
            t=r['t'];right=min(r['T'],t+r['L'])
            rows.append(dict(b=b,r=r,left=t,right=right,low=b,high=r,side=side))
        self.offers=[]
        if not rows:return
        def replay(e,q):
            return sample(e['b']['m'],0,q,'boundary',e['r']['a'][:q])
        while True:
            batch=[(e,(e['left']+e['right'])//2) for e in rows if e['left']+1<e['right']]
            if not batch:break
            out=self.run([replay(e,q) for e,q in batch])
            for (e,q),r in zip(batch,out):
                if yes(r)==yes(e['low']):e.update(left=q,low=r)
                else:e.update(right=q,high=r)
        out=self.run([replay(e,q) for e in rows for q in (e['left'],e['right'])])
        inter=[];fit=[]
        for e,l,h in zip(rows,out[::2],out[1::2]):
            m=l['m'];t=e['left'];b=e['b'];r=e['r']
            assert eq(e['low'],l) and eq(e['high'],h) and yes(l)!=yes(h)
            assert min(l['T'],h['T'])>t and l['m']==h['m']
            assert np.array_equal(l['x'][:t+1],h['x'][:t+1]) and np.array_equal(l['a'][:t],h['a'][:t])
            assert np.all(l['x'][:t+1,1121:1124]==1) and abs(l['x'][t,-2]*90-(90-t))<1e-4
            g,f=(l,h) if yes(l) else (h,l)
            d=float(np.linalg.norm(g['a'][t]-f['a'][t]))
            if d<1e-6:
                self.stats['saturated']+=1
                continue
            a,bad=g['a'][t],f['a'][t]
            sid=f"{self.k}.{m}."+hasher(l['x'][t],a,bad)[:16]
            p=dict(id=sid,side=e['side'],m=m,t=t,k=self.k,entry=r['t'],source=r['how'],d=d,j=t+1-r['t'],L=r['L'],
                track=int(s.roster[m]['track_id']),scenario=s.roster[m]['scenario_id'],sha=self.sha,verified=True,
                win=g['T'],fail=f['T'],y=f['y'],auto=b['y'],R1=g['T']-t-1,negative=89+f['y'],good=a.copy(),bad=bad.copy(),
                x=l['x'][max(t-3,0):t+1].copy(),prefix=l['a'][:t].copy(),ends=[l['hash'],h['hash']],
                teach=a.copy(),autowin=yes(b) and eq(b,g),fraction=1.,tests=[])
            if p['side']=='rescue':
                for v in (.5,.25):
                    tape=np.vstack([p['prefix'],bad+v*(a-bad)])
                    inter.append(sample(m,0,t+1,'shrink',tape));fit.append((p,v))
            self.boundary[m]=(l,h)
            self.pairs.append(p)
        for (p,v),r in zip(fit,self.run(inter)):
            t=p['t']
            assert r['T']>t and np.array_equal(r['x'][t],p['x'][-1])
            p['tests'].append([v,r['y'],r['T'],r['hash']])
            if yes(r) and np.linalg.norm(r['a'][t]-p['bad'])>=1e-6:
                p.update(fraction=v,teach=r['a'][t].copy())
    def supplement(self):
        selected={p['m'] for p in self.pairs}
        count=Counter(p['side'] for p in self.pairs)
        if min(count['break'],count['rescue'])>=1 and len(selected)>=4:return True
        self.supp+=1
        why='no_rescue' if not count['rescue'] else 'no_break' if not count['break'] else 'few_maps'
        self.stats['supp_'+why]+=1
        if self.supp==5:
            print('SUPPLY_DIAG',self.k,dict(self.stats),count,'verified',len(selected),flush=True)
        known=[m for m,b in self.base.items() if m not in selected and ((yes(b) and not count['break']) or (not yes(b) and not count['rescue']))]
        self.rng.shuffle(known)
        known=known[:16]
        ids=[m for m in self.pool if m not in self.base]
        self.rng.shuffle(ids)
        if self.supp>=4 or self.k==0:
            ids.sort(key=lambda m:float(s.roster[m]['initial_distance']))
        self.run([sample(m) for m in ids[:64-len(known)]])
        jobs=[]
        for i,m in enumerate(known+ids[:64-len(known)]):
            b=self.base[m]
            if count['break' if yes(b) else 'rescue']>=4:continue
            jobs.append(self.trial(b,i+self.supp,self.supp>=4 or (not self.k and i%2)))
        for r in self.run(jobs):self.offer(r)
        self.locate()
        return False
    def finish(self):
        u=self.rng.permutation(self.pool).tolist()[:128 if self.k else 512]
        self.uniform_ids=u
        self.uniform(u)
        if self.k:self.special();self.previous()
        self.locate()
        while not self.supplement():
            if self.supp>=12:
                if len(self.pairs)>=4 and len({p['side'] for p in self.pairs})==2:break
                s.dump(self.out/f'{self.k}.blocked.json',dict(stats=dict(self.stats),trace=self.trace))
                raise RuntimeError('unresolved fork supply')
        self.extras()
        # Store full autonomous records once. Rollback packets contain the active sparse memory and reopen tapes.
        new={};directed={p['m']:p for p in self.pairs if p['autowin']}
        for m,r in self.base.items():
            h=self.hist.setdefault(m,dict(streak=0,switches=0))
            h['switches']+=int('y' in h and (h['y']==0)!=yes(r))
            h.update(seen=self.k,y=r['y'],streak=h['streak']+1 if yes(r) else 0)
            if not yes(r):
                self.mem.pop(m,None)
                continue
            h.setdefault('first',self.k)
            h.update(tape=r['a'],last=self.k)
            new[m]=r
            T=r['T'];ix=np.linspace(0,T-1,min(5,T)).astype(int)
            neg=np.zeros((len(ix),2),'f')
            if m in directed:
                p=directed[m];j=int(np.argmin(abs(ix-p['t'])));ix[j]=p['t']
                neg[j]=p['bad']-p['good']
            self.mem[m]=dict(x=r['x'][ix],a=r['a'][ix],neg=neg,k=self.k,idx=ix)
        self.mem={m:r for m,r in self.mem.items() if self.k-r['k']<=8000}
        s.save(self.out/f'{self.k}.success.pt',new)
        info=dict(k=self.k,sha=self.sha,**dict(self.stats),seconds=time.monotonic()-self.begin,memory=len(self.mem),
            ce_branches=sum(map(len,self.ce)),verified=len(self.pairs),rescue=sum(p['side']=='rescue' for p in self.pairs),assisted=self.assist,
            legal_suffix=True,follow=self.follow,credits=dict(self.credits),bridges=self.evidence,proposals=self.proposals,cover=self.cover,
            guards=[{k:v for k,v in g.items() if not isinstance(v,np.ndarray)} for g in self.guards],
            pairs=[{a:b for a,b in p.items() if not isinstance(b,np.ndarray)} for p in self.pairs])
        assert info['runs']-info['extra']<=self.limit+(96 if self.full else 0)
        s.dump(self.out/f'{self.k}.trace.json',self.trace)
        s.dump(self.out/f'{self.k}.json',info)
        s.save(self.packet,dict(k=self.k,sha=self.sha,pairs=self.pairs,ce=self.ce,hist=self.hist,mem=self.mem,info=info,past21=(self.freq,self.seen,self.recent),segments=self.segments,guards=self.guards,bg=self.bg))
        print('READY',self.packet,self.k,info['runs'],info['verified'],info['rescue'],info['seconds'],flush=True)

def work(arm,k):
    directory=root/'bulk'/arm/'pairs'
    directory.mkdir(exist_ok=True,parents=True)
    p=directory/f'{k}.pt'
    if not k:
        assert arm in ('zero','trial')
        ck=s.get(root/('zero/pilot_01/common/checkpoints/step-00000000.pt' if arm=='zero' else '../pilot_19_p2/C1/pilot_05_ego/R0-LR/checkpoints/step-00350000.pt'))
        assert ck['gradient_updates']==(0 if arm=='zero' else 350000)
        prev={}
    else:
        ck=torchload(root/arm/'current.pt')
        assert ck['k']==k and ck['arm']==arm
        prev=torchload(ck['prev'])
        assert prev['k']==k-1000 and prev['sha']==ck['prevsha']
    st={a:b for a,b in ck['model'].items() if a.startswith(('_encoder.','_pi.'))}
    sha=hasher(*(st[a].numpy() for a in sorted(st)))
    if p.exists():
        if torchload(p)['sha']==sha:
            print('REUSE',p);return
        for f in directory.glob(str(k)+'.*'):f.rename(f.with_name('rejected-'+str(time.time_ns())+'-'+f.name))
    env=s.environment([s.roster[s.train[0]]],s.TROOT)
    try:s.install(st,env.envs[0])
    finally:env.close()
    cache=root/'cache'/'uniform'
    if arm!='zero' and (cache/'ready').exists():s.TROOT=str(cache)
    Cycle(arm,p,k,prev,sha).finish()

if __name__=='__main__':
    s.enforce_strict_fp32(s.EVAL_SEED,label='fork20')
    s.device='cpu';torch.set_num_threads(1)
    work(sys.argv[1],int(sys.argv[2]))
