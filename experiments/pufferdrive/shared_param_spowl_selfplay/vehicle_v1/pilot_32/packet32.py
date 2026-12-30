"""Freeze k and simulate C, whole-scene alternatives, role removals and release times."""
from sim32 import *
from roles32 import pick_bundle
from collections import Counter,defaultdict
def select(k,mem,rng):
    due=mem['due'].pop(k,[]);sel={u['m']:'due' for u in due}
    assert len(due)<=24
    for tag,n in [('lost',16),('weak',24)]:
        ids=[i for i,h in mem['hist'].items() if i not in sel and h['status']==tag]
        rng.shuffle(ids);ids.sort(key=lambda i:(not mem['hist'][i].get('remove',False),mem['hist'][i]['k']))
        for i in ids[:n]:sel[i]=tag
    while len(sel)<96:
        if not mem['order']:mem['order']=rng.permutation(sorted(pool)).tolist()
        m=mem['order'].pop()
        sel.setdefault(m,'rotate')
    assert list(sel.values()).count('rotate')>=32
    return sel,due
def outcomes(b):return dict(enumerate(b['y'].tolist()))
def switched(r):
    ch=(abs(r['d'])>1e-6).any(2)&(np.arange(r['x'].shape[1])[None,:]<r['T'][:,None])
    return np.flatnonzero(ch.any(1)).tolist(),int(ch.sum())
def admissible(b,r):
    a,n=switched(r)
    if set(a)!=set(r['job']['cars']):return None
    return pick_bundle(outcomes(b),[(str(r['idx']),outcomes(r),a,n)])
def option(b):
    n=len(b['T']);rows=[]
    for i in range(n):
        for j in range(i+1,n):
            end=int(min(b['T'][i],b['T'][j]))
            d=np.linalg.norm(b['xy'][i,:end]-b['xy'][j,:end],axis=-1);t=int(d.argmin())
            crash=all(b['y'][s]==1 and abs(b['T'][s]-t)<=2 for s in (i,j)) and d[t]<9
            rows.append(((not crash,not bool(b['y'][i] or b['y'][j]),d[0]<=d[t]+.1,float(d[t])),i,j,t))
    return sorted(rows)
direction=[(.60,0.),(-.60,0.),(0.,.30),(0.,-.30),(.52,.22),(-.52,-.22),(.52,-.22),(-.52,.22)]
def build(k):
    gate=lock('packet')
    assert k%1000==0 and 0<=k<350000
    f=J/f'packet/{k}.pt';meta=f.with_suffix('.json')
    if meta.exists():return
    start=time.time();rng=np.random.default_rng(32000001+k)
    c,d=get_actor(k);actors={'C':c}
    mem=load(f.with_suffix('.request')) if k else dict(due={},order=[],hist={},solved=set(),book={})
    if k:assert mem.pop('request')==(RUN,k,d)
    donors=[];seen={d}
    for a in dict.fromkeys([k-i for i in (10000,50000,100000) if k>=i]+list(range(k-1000,-1,-1000))):
        h,digest_h=get_actor(a)
        if digest_h not in seen:
            actors[a]=h;donors.append(a);seen.add(digest_h)
        if len(donors)==3:break
    sim=Sim(actors);sel,due=select(k,mem,rng);base={};runs=[];by=defaultdict(list);ledger=Counter()
    def roll(js):
        if not js:return []
        z=[]
        cp=f.with_suffix('.part'+str(len(runs)))
        if cp.exists():
            seenpart=load(cp)
            assert seenpart['jobs']==js and seenpart['actor']==d
            iterator=seenpart['runs'];sim.count+=len(js);sim.frames+=seenpart['frames']
        else:iterator=sim.drive(js)
        frame0=sim.frames
        for r in iterator:
            r['idx']=len(runs);runs.append(r);z.append(r)
            m=r['m'];q=r['job'];ledger[q['kind']]+=1
            if q['kind']=='base':base[m]=r
            else:
                b=base[m];t=q['start']
                assert np.array_equal(b['ids'],r['ids']) and np.array_equal(b['x'][:,:t+1],r['x'][:,:t+1]),(k,m,q,'prefix')
                by[m].append(r)
        if not cp.exists():atom(cp,dict(jobs=js,actor=d,runs=z,frames=sim.frames-frame0))
        return z
    roll([job(i,group=g) for i,g in sel.items()])
    print('BASE',k,sum(len(b['y']) for b in base.values()),time.time()-start)
    follow=[]
    for v in due:
        r=base[v['m']];assert r['ids'].tolist()==v['ids']
        follow.append(dict(**v,check=k,y=r['y'].tolist(),target=int(all(r['y'][i]==0 for i in v['new'])),
                           peers=int(all(r['y'][i]==0 for i in v['old'])),restored=sum(int(r['y'][i]==0) for i in v['new'])))
    order=list(base);rng.shuffle(order)
    order.sort(key=lambda m:(not base[m]['y'].any(),sel[m]!='lost',not mem['hist'].get(m,{}).get('remove')))
    maps=[m for m in order if sel[m]=='rotate'][:6]
    maps.extend([m for m in order if m not in maps][:18])
    def fail(m):
        b=base[m];f=np.flatnonzero(b['y']).tolist()
        return f or list(range(len(b['y'])))
    old=roll([job(m,'search',range(len(base[m]['y'])),src=h,mode='all') for h in donors for m in maps])
    used=set();mix=[];age={(z['job']['src'],z['m']):z for z in old}
    for z in old:used.add((z['m'],z['job']['src'],tuple(z['job']['cars']),90))
    for n,m in enumerate(maps):
        b=base[m];bad=np.flatnonzero(b['y']).tolist();fc=fail(m);w=0
        for idx in range(3):
            h=donors[idx] if idx<len(donors) else None
            passed=[i for i in bad if age[h,m]['y'][i]==0] if h is not None else []
            for mode,v,end in [('all',[],90),('recovered',passed,90),('failures',bad,90),('initial12',passed,12)]:
                if mode=='all' and h is not None:continue
                key=(m,h,tuple(v),end)
                if v and h is not None and key not in used:
                    mix.append(job(m,'search',v,0,end,h,mode=mode));used.add(key);continue
                # Different timing, vehicle or direction for each unfilled slot.
                while True:
                    i=fc[(n+w//2)%len(fc)];t=int(b['T'][i])
                    delta=direction[(w+2*n+k//1000)%8]
                    a=0 if w<8 else max(0,min(t-1,t-24 if w<16 else w%t))
                    stop=min(90,a+24) if w%4<2 else 90
                    w+=1;key=(m,i,a,min(t,stop),delta)
                    if key not in used and np.any(abs((b['a'][i,a:stop]+delta).clip(-1,1)-b['a'][i,a:stop])>1e-6):break
                    if w>=32:
                        i=int(rng.integers(len(b['T'])));a=int(rng.integers(int(b['T'][i])))
                        stop=min(90,a+int(rng.choice([3,6,9,12,24,90])));delta=direction[int(rng.integers(8))]
                        key=(m,i,a,stop,delta)
                        if key not in used:break
                used.add(key);mix.append(job(m,'search',[i],a,stop,delta=delta,mode='feedback'))
    roll(mix)
    print('SEARCH',k,dict(ledger),donors,time.time()-start)
    opts={m:option(base[m]) for m in order if len(base[m]['y'])>=2}
    rank=lambda m:(not mem['hist'].get(m,{}).get('remove'),*opts[m][0][0],m not in maps)
    focus=sorted(opts,key=rank)
    cases=[(m,q) for depth in range(max(map(len,opts.values()))) for m in focus for q in opts[m][depth:depth+1]][:24]
    assert len(cases)==24
    tests=[]
    for n,(m,(_,i,j,t)) in enumerate(cases):
        b=base[m];a=max(0,t-12);stop=min(90,a+24);src='C';delta=direction[(n+k//1000)%8]
        successes=[x for x in by[m] if admissible(b,x) and set(x['job']['cars']).intersection([i,j])]
        if successes:
            q=min(successes,key=lambda x:len(x['job']['cars']))['job']
            if q['start']<min(b['T'][i],b['T'][j]):a,stop,src,delta=q['start'],q['end'],q['src'],q['delta']
        elif donors:
            src=donors[n%len(donors)];delta=(0.,0.)
            if n%2==0:a,stop=0,90
        tests.extend(job(m,'role',v,a,stop,src,delta,case=n) for v in ([i],[j],[i,j]))
    quad=roll(tests);roles=[];critical={};confirmed=set()
    for n,(m,(key,i,j,t)) in enumerate(cases):
        b=base[m];tr=quad[3*n:3*n+3];vs=[admissible(b,r) for r in tr]
        case=('both_single' if vs[0] and vs[1] else 'i' if vs[0] else 'j' if vs[1] else 'joint' if vs[2] else 'none')
        roles.append(dict(m=m,i=i,j=j,t=t,key=list(map(float,key)),case=case,idx=[b['idx']]+[r['idx'] for r in tr]))
        for r,v in zip(tr[:2],vs[:2]):
            if v:confirmed.add(r['idx'])
            q=r['job'];p=q['cars'][0]
            if q['src']!='C' and b['y'][p]==0 and set(switched(r)[0])=={p} and any(b['y'][z]==0 and r['y'][z]!=0 for z in (i,j)):
                critical[m,p]=(q,r['idx'])
        if case=='joint':confirmed.add(tr[2]['idx'])
    seg=[];roots=[]
    for m in dict.fromkeys(maps+order):
        b=base[m];available=[i for i in fail(m) if b['T'][i]>=12]
        if not available:continue
        i=int(rng.choice(available));T=int(b['T'][i]);n=len(roots)
        a=max(0,T-12-int(rng.integers(min(16,T)))) if n%3 else 0
        dx=direction[2*((n+k//1000)%4)]
        if abs(b['a'][i,a,0])==1 and dx[1]==0:dx=(.52,.22)
        for sign in [1,-1]:
            seg.extend(job(m,'release',[i],a,a+d,delta=np.array(dx)*sign,root=n,sign=sign,length=d) for d in [3,6,9,12])
        roots.append((m,i,a))
        if len(roots)==18:break
    assert len(roots)==18
    trials=roll(seg)
    assert sim.count==600 and dict(ledger)==dict(base=96,search=288,role=72,release=144)
    pairs=[];cuts=[]
    for n,(m,i,t) in enumerate(roots):
        b=base[m]
        for ds in (0,4):
            z=[b]+trials[8*n+ds:8*n+ds+4]
            for u,(l,r) in enumerate(zip(z,z[1:])):
                a=t+3*u
                if min(l['T'][i],r['T'][i])<=a:continue
                if not np.array_equal(l['x'][:,:a+1],r['x'][:,:a+1]):raise AssertionError(('branch prefix',m,i,a))
                w=min(a+3,l['T'][i],r['T'][i])
                if not np.any(abs(l['a'][i,a:w]-r['a'][i,a:w])>1e-6):continue
                rec=dict(m=m,i=i,t=a,idx=[l['idx'],r['idx']],y=[int(z['y'][i]) for z in (l,r)],
                         full=bool(w==a+3),reserved=n>=16)
                cuts.append(rec)
                pairs.append((rec,[piece(z,i,a) for z in (l,r)]))
    sol={};first=[];interactions={};labels=[]
    for m,b in base.items():
        best=pick_bundle(outcomes(b),[(str(r['idx']),outcomes(r),*switched(r)) for r in by[m] if admissible(b,r)])
        h=mem['hist'].setdefault(m,dict(streak=[0]*len(b['T']),stable=[False]*len(b['T'])))
        assert b['ids'].tolist()==h.get('ids',b['ids'].tolist())
        streak=[p+1 if y==0 else 0 for p,y in zip(h['streak'],b['y'])]
        stable=[r or s>=2 for r,s in zip(h['stable'],streak)]
        h.update(streak=streak,stable=stable,k=k,ids=b['ids'].tolist(),y=b['y'].tolist(),
            status='lost' if any(r and not s for r,s in zip(stable,streak)) else 'weak' if b['y'].any() else 'ok',remove=False)
        if not best:continue
        r=runs[int(best['name'])];v=best['teach'];new=best['rescued'];q=r['job']
        verified=r['idx'] in confirmed or len(v)==1
        cf=1. if verified else .25
        h['remove']=not verified
        sg=group(r,v,cf,k)
        sol[m]=sg
        rec=dict(k=k,m=m,winner=r['idx'],new=new,teach=v,old=np.flatnonzero(b['y']==0).tolist(),
                 source=q['src'],ids=b['ids'].tolist(),cf=cf,mode=q.get('mode',q['kind']),frames=switched(r)[1])
        labels.append(rec);mem['book'][m]=rec
        if len(mem['book'])>2048:mem['book'].pop(next(iter(mem['book'])))
        if m not in mem['solved']:first.append(rec);mem['solved'].add(m)
    chosen=[first[n] for n in rng.permutation(len(first))[:8]]
    for z in chosen:
        for gap in (1000,3000,10000):
            mem['due'].setdefault(k+gap,[]).append(dict(**z,gap=gap))
    # Only raw C trajectories can be anchors. Keep paired successes together.
    anchors=[];clean=[];ce=[]
    for m,b in base.items():
        ok=set(np.flatnonzero(b['y']==0).tolist())
        for i,T in enumerate(b['T']):
            if T>3:
                t=int(rng.integers(T-3))
                ce.append((m,b['idx'],[(k,torch.tensor(b['x'][i,t]),torch.tensor(b['x'][i,t+3]),
                    torch.tensor(b['a'][i,t:t+4]),int(T-t-4 if not b['y'][i] else b['y'][i]+89),0)]))
        groups=[]
        for _,i,j,t in opts.get(m,[]):
            if i in ok and j in ok:
                groups.append(([i,j],t));ok-={i,j}
        groups.extend(([i],int(b['T'][i]//2)) for i in sorted(ok))
        for v,t in groups:
            g=group(b,v,1.,k,auto=True)
            clean.append(g)
            ref=dict(m=m,k=k,idx=b['idx'],tracks=b['ids'][v].tolist(),roles=v,bad_case=[],strong=all(mem['hist'][m]['streak'][i]>=2 for i in v))
            T=int(max(b['T'][v]));ts=np.arange(T)
            valid=ts[None,:]<b['T'][v,None]
            mask=np.zeros((len(v),T),'f');neg=np.zeros((len(v),T,2),'f')
            for z,i in enumerate(v):
                if (m,i) in critical:
                    q,rid=critical[m,i];ref['bad_case'].append(rid)
                    tx=valid[z]&(ts>=q['start'])&(ts<q['end'])
                    if tx.any():
                        with torch.inference_mode():neg[z,tx]=outputs(actors[q['src']],b['x'][i,:T][tx])
                        mask[z,tx]=1
            if mask.any():t=int(np.argmax((((neg-g['a'])**2).sum(2)*mask).sum(0)))
            # Retain synchronized approach, critical and exit samples with raw inputs.
            ix=np.unique(np.clip(np.r_[np.arange(0,3),np.arange(t-4,t+5),np.arange(T-3,T)],0,T-1))
            ref.update(t=ix,x=g['x'][:,ix],a=g['a'][:,ix],ok=valid[:,ix],neg=neg[:,ix],mask=mask[:,ix])
            anchors.append(ref)
    ids=[];trace=[]
    for z in runs:
        v,n=switched(z)
        ids.append(dict(idx=z['idx'],**z['job'],ids=z['ids'].tolist(),y=z['y'].tolist(),T=z['T'].tolist(),changed=v,frames=n))
        trace.append((z['a'],z['d'],z['event']))
    data=dict(run=RUN,k=k,actor=d,hist=mem,follow=follow,chosen=chosen,base=base,anchors=anchors,
        pairs=pairs,solutions=list(sol.values()),clean=clean,ce=ce)
    atom(f,data);atom(f.with_suffix('.actions'),trace)
    details=dict(run=RUN,k=k,ids=ids,cuts=cuts,roles=roles,labels=labels,chosen=chosen,follow=follow)
    atom(f.with_suffix('.audit'),details,True)
    stat=dict(run=RUN,k=k,actor=d,donors=donors,ledger=ledger,types=Counter(sel.values()),frames=sim.frames,
        maps=maps,base_ok=sum(int((v['y']==0).sum()) for v in base.values()),cars=sum(len(v['y']) for v in base.values()),
        full=sum(v['full'] for v in cuts),outcome_changes=sum(v['full'] and v['y'][0]!=v['y'][1] for v in cuts),flips=sum(v['full'] and ((v['y'][0]==0)!=(v['y'][1]==0)) for v in cuts),
        eligible=len(cuts),reserved=sum(v['reserved'] for v in cuts),roles=Counter(z['case'] for z in roles),
        anchors=len(anchors),paired=sum(len(v['roles'])>1 for v in anchors),critical=len(critical),
        winners=len(sol),gained=sum(len(z['new']) for z in labels),verified=sum(z['cf']==1. for z in labels),
        new=len(first),enrolled=len(chosen),due=len(follow),sha=sha(f),audit=sha(f.with_suffix('.audit')),elapsed=time.time()-start)
    atom(meta,stat,True)
    for part in f.parent.glob(str(k)+'.part[0-9]*'):part.unlink()
    print('READY',stat)
def piece(z,i,t):
    n=int(min(3,z['T'][i]-t))
    return dict(x=z['x'][i,t:t+min(n+1,z['T'][i]-t)].copy(),a=z['a'][i,t:t+n].copy(),
            e=z['event'][i,t:t+n].copy(),y=int(z['y'][i]==0))
def group(z,v,cf,k,auto=False):
    T=int(max(z['T'][v]));q=z['job'];t=np.arange(T)
    valid=t[None,:]<z['T'][v,None]
    a=z['a'][v,:T];change=(abs(z['d'][v,:T])>1e-6).any(-1)&valid
    w=np.where(change,.5,.25).astype('f')
    if not auto:
        for r,m in enumerate(change):
            ids=np.flatnonzero(m)
            w[r,ids[0]]=1.;w[r,ids[-1]]=1.
            w[r,min(T-1,ids[-1]+1)]=1.
    w[~valid]=0
    return dict(k=k,m=z['m'],idx=z['idx'],v=v,cf=cf,x=z['x'][v,:T],a=a,w=w,auto=auto,
                start=q['start'],end=min(T,q['end']))
if __name__=='__main__':build(int(sys.argv[1]))
