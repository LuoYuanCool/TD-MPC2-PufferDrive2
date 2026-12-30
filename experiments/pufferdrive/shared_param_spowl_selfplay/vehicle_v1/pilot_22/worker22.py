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
    if T<4:return []
    return [(k,torch.tensor(x[t]),torch.tensor(x[t+3]),torch.tensor(a[t:t+4]),T-t-4 if y==0 else y+89,0)
          for sl in np.array_split(np.arange(T-3),min(4,T-3)) for t in [int(rg.choice(sl))]]

def clean(self,r,uid):
    T,t,L,y=r['T'],r['t'],r['L'],r['y']
    old=windows(r,self.k,self.wrng)
    if not old:return []
    mask=np.zeros(T,bool);mask[t:t+L]=True
    assert np.allclose(r['x'][:,-2]*90,np.arange(90,90-T,-1),atol=1e-4)
    safe=[i for i in range(T-3) if not mask[i+4:].any()]
    seen=[];bad=[]
    for _,x,xq,a,l,_ in old:
        i=90-round(90*float(x[-2]))
        assert l==(T-i-4 if not y else 89+y) and i+3==90-round(90*float(xq[-2]))
        (seen if i in safe else bad).append(i)
    self.stats.update(original=len(old),illegal=len(bad))
    before=list(seen)
    for i in bad:
        if not safe:break
        seen.append(min(safe,key=lambda j:(j in seen,abs(i-j),j)))
    self.stats.update(replaced=len(seen)-len(before),empty_ce=len(old)-len(seen),clean_w=len(seen))
    self.ceproof.append(dict(m=r['m'],uid=uid,T=T,t=t,L=L,y=y,trace=r['hash'],bad=bad,kept=before,used=seen,mask=''.join(map(str,mask.astype(int)))))
    return [(self.k,torch.tensor(r['x'][i]),torch.tensor(r['x'][i+3]),torch.tensor(r['a'][i:i+4]),T-i-4 if not y else y+89,0) for i in seen]

def guard(self):
    start=time.monotonic();stats=Counter();trace=[];hist=self.ehist
    def run(js,kind):
        if not js:return []
        out=drive(js)
        for j,r in zip(js,out):
            stats.update({kind:1,'steps':r['T']})
            trace.append(dict(m=r['m'],hash=r['hash'],t=j['t'],L=j['L'],y=r['y'],T=r['T'],kind=kind,action=None if j['action'] is None else j['action'].tolist()))
        return out
    b=dict(self.base)
    # Previous evidence and newly autonomous rescues are checked without touching sampling or ordinary CE.
    prior=list(dict.fromkeys([p['m'] for p in self.prev if p['side']=='rescue']+self.oldguard))
    more=[m for m in prior if m not in b]
    more.extend(m for m in sorted(hist,key=lambda m:-hist[m].get('last',-1)) if m not in b and m not in prior and 'last' in hist[m])
    for r in run([sample(m) for m in more[:24]],'follow'):b[r['m']]=r
    follow=[dict(m=m,y=b[m]['y'],T=b[m]['T'],trace=b[m]['hash']) for m in prior if m in b]
    recent={p['m'] for p in self.prev if p['side']=='rescue'}
    opts=defaultdict(list)
    for m,row in b.items():
        h=hist.get(m,{})
        if yes(row):
            if 'failed' in h:opts[m].append((0,h['failed'],'earlierFail'))
            for trial in self.neg.get(m,[]):opts[m].append((trial['t'],trial['a'],'failedBranch'))
        else:
            tape=h.get('tape',self.hist.get(m,{}).get('tape'))
            if tape is not None:opts[m].append((0,tape,'earlierSuccess'))
    cand=[]
    for m,ls in opts.items():
        row=b[m];h=hist.get(m,{})
        layer='regressed' if not yes(row) else 'withdrawn' if m in recent else 'stable' if h.get('last',-1)>=0 or self.hist.get(m,{}).get('streak',0)>=2 else 'new'
        for t,a,source in ls:
            end=min(len(a),row['T'])
            d=abs(row['a'][:end]-a[:end])
            idx=np.flatnonzero(d.max(1)>.05);idx=idx[idx>=t]
            if not len(idx):continue
            t=int(idx[0])
            cand.append((m,layer,source,t,a,float(d[t,0])))
    cand.sort(key=lambda z:(z[5]<.05,z[3],-z[5],z[0]))
    buckets=[[z for z in cand if z[1]==layer] for layer in ['regressed','withdrawn','new','stable']]
    chosen={}
    while any(buckets) and len(chosen)<16:
        for v in buckets:
            if v and len(chosen)<16:
                z=v.pop(0);chosen.setdefault(z[0],z)
    js=[sample(m,t,L,'guard',a[t:t+L]) for m,(_,_,_,t,a,_) in chosen.items() for L in (1,3,6) if len(a)>=t+L]
    selected={};trials=[]
    for j,r in zip(js,run(js,'short')):
        t,L,m=j['t'],j['L'],r['m'];q=b[m]
        assert np.array_equal(q['x'][:t+1],r['x'][:t+1]) and np.array_equal(q['a'][:t],r['a'][:t])
        n=min(L,r['T']-t);assert np.array_equal(r['a'][t:t+n],j['action'][:n])
        trials.append(dict(m=m,t=t,L=L,actual=n,auto=q['y'],forced=r['y'],trace=r['hash'],layer=chosen[m][1]))
        if n==L and yes(q)!=yes(r) and len(selected)<12:
            # Autonomy can end successfully before the tested intervention length. Never pad a success target.
            if yes(q) and q['T']<t+L:
                trials[-1]['reject']='success_ended_before_L'
                print('GUARD_SHORT',self.k,m,t,L,q['T'],r['T'],flush=True)
                continue
            selected.setdefault(m,(j,r))
    checks=run([z for m,(j,r) in selected.items() for z in (sample(m),j)],'repeat')
    guards=[]
    for (m,(j,r)),v,w in zip(selected.items(),checks[::2],checks[1::2]):
        q=b[m];assert eq(v,q) and eq(w,r)
        g,f=(q,r) if yes(q) else (r,q)
        t,L=r['t'],r['L'];assert yes(g) and not yes(f)
        idx=slice(t,t+L);d=np.zeros((L,2),'f');d[0]=f['a'][t]-g['a'][t]
        assert len(g['a'][idx])==L and np.max(abs(d[0]))>.04999
        guards.append(dict(m=m,k=self.k,sha=self.sha,t=t,L=L,verified=True,layer=chosen[m][1],source=chosen[m][2],kind='maintain' if yes(q) else 'restore',
             x=g['x'][idx].copy(),a=g['a'][idx].copy(),neg=d,win=g['hash'],fail=f['hash'],ends=[g['T'],f['T']],y=f['y']))
    assert stats['short']<=48 and stats['repeat']<=24 and stats['follow']<=24
    for m,r in b.items():
        h=hist.setdefault(m,dict(last5=[]))
        h['last5']=(h['last5']+[r['y']])[-5:]
        if yes(r):
            h.setdefault('first',self.k);h.update(last=self.k,tape=r['a'].copy())
        else:h.update(failed=r['a'].copy())
    success={m:r for m,r in b.items() if yes(r) and m not in self.base}
    s.save(self.out/f'{self.k}.follow.pt',success)
    detail=[{k:v for k,v in g.items() if k not in ('x','a','neg')} for g in guards]
    return guards,dict(**dict(stats),seconds=time.monotonic()-start,trace=trace,checks=detail,followed=follow,trials=trials,autonomous=[dict(m=m,scenario=s.roster[m]['scenario_id'],track=int(s.roster[m]['track_id']),v0=float(r['x'][0,2]*100),T=r['T'],y=r['y'],hash=r['hash'],first=hist[m].get('first'),last=hist[m].get('last'),last5=hist[m]['last5']) for m,r in b.items()])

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
        self.arm=arm;self.ceproof=[];self.neg=defaultdict(list);self.ehist=prev.get('ehist',{})
        self.oldguard=[g['m'] for g in prev.get('guards',[])]
        self.limit=600 if k else 1624
    def run(self,jobs):
        if not jobs:return []
        assert self.stats['runs']+len(jobs)<=self.limit+12*200
        a=drive(jobs)
        for r,j in zip(a,jobs):
            incr=self.stats['runs']>=self.limit or self.supp>0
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
            if yes(b):self.neg[r['m']].append(r)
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
                v=clean(self,r,-(3*i+j+1))
                if v:group.append((m,-(3*i+j+1),v))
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
        for r in sorted(self.offers,key=lambda r:(r['how']!='old',r['L'])):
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
        self.uniform(u)
        if self.k:self.special()
        self.locate()
        while not self.supplement():
            if self.supp>=12:
                if len(self.pairs)>=4 and len({p['side'] for p in self.pairs})==2:break
                s.dump(self.out/f'{self.k}.blocked.json',dict(stats=dict(self.stats),trace=self.trace))
                raise RuntimeError('unresolved fork supply')
        guards,e=guard(self) if self.arm in ('Common','UE','E','zero') else ([],{})
        bg=np.stack([self.base[m]['x'][len(self.base[m]['x'])//2] for m in u[:16]])
        s.dump(self.out/f'{self.k}.ce.json',self.ceproof)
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
            ce_branches=sum(map(len,self.ce)),protect=e,verified=len(self.pairs),rescue=sum(p['side']=='rescue' for p in self.pairs),assisted=self.assist,
            pairs=[{a:b for a,b in p.items() if not isinstance(b,np.ndarray)} for p in self.pairs])
        assert info['runs']-info['extra']<=self.limit
        s.dump(self.out/f'{self.k}.trace.json',self.trace)
        s.dump(self.out/f'{self.k}.json',info)
        s.save(self.packet,dict(k=self.k,sha=self.sha,pairs=self.pairs,ce=self.ce,hist=self.hist,mem=self.mem,info=info,guards=guards,ehist=self.ehist,bg=bg))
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
