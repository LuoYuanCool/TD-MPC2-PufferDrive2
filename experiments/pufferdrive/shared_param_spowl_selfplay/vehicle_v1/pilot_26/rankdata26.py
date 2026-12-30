from sim26 import *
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

class Cycle:
    def __init__(self,arm,packet,k,prev,sha):
        self.out=root/'packets'
        self.packet=packet;self.k=k;self.sha=sha
        self.rng=np.random.default_rng(2026122300+k)
        self.wrng=np.random.default_rng(2026122400+k)
        self.pool=sorted(roster()[0])
        self.mem=prev.get('mem',{})
        self.hist=prev.get('hist',{})
        self.prev=prev.get('pairs',[])
        self.ceproof=[];self.pairs=[];self.ce=[];self.stats=Counter()
        self.base={};self.offers=[];self.trace=[];self.assist=[]
        self.supp=0;self.begin=time.monotonic()
        self.limit=600 if k else 1624
    def run(self,jobs):
        if not jobs:return []
        assert all(j['m'] in self.pool for j in jobs)
        a=drive(jobs)
        for r,j in zip(a,jobs):
            incr=self.stats['runs']>=self.limit or self.supp>0
            self.stats.update(runs=1,steps=r['T'],extra=int(incr),extra_steps=int(incr)*r['T'])
            self.trace.append(dict(**{k:v for k,v in r.items() if k not in ('x','a','pi','mu')},batch=self.supp,extra=bool(incr),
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
        else:self.offers.sort(key=yes)
        self.locate()
        while not self.supplement():
            if self.supp>=12 and len(self.pairs)>=4:break
            if self.supp>=24:
                if not self.k and not self.pairs:raise RuntimeError('zero supply')
                break
        return self
