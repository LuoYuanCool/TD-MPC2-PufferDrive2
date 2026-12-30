"""One fixed raw controller per packet. All intervention decisions use training scenes only."""
from sim33 import *
from roles33 import pick_bundle
from clock33 import FOLLOW,BUDGET
from segment33 import starts
from collections import Counter,defaultdict
from pathlib import Path
import zlib,pickle
def save_ref(k,m,kind,r):
    root=J/f'packet/{k}.refs';root.mkdir(exist_ok=True)
    name=f'{m}.{kind}'
    tmp=root/(name+'.tmp')
    tmp.write_bytes(zlib.compress(pickle.dumps(r,protocol=5),1))
    tmp.replace(root/name)
    return (k,m,kind)
def followrow(v,r,k):
    assert r['ids'].tolist()==v['ids'] and v['k']+v['gap']==k
    y=r['y']
    return dict(**v,check=k,y=y.tolist(),target=int(all(y[i]==0 for i in v['new'])),
        peers=int(all(y[i]==0 for i in v['old'])),restored=sum(int(y[i]==0) for i in v['new']),
        harm=sum(int(a in (0,3) and b in (1,2)) for a,b in zip(v['base_y'],y)))
def source():
    return dict(due={},hist={},order=[],ever={},verified={},feedback={},registered=set())
def select(k,mem,rng):
    due=mem['due'].pop(k,[]);sel={u['m']:'due' for u in due}
    assert len(due)<=16
    for tag,n in [('lost',16),('weak',16)]:
        ids=[i for i,h in mem['hist'].items() if i not in sel and h['status']==tag]
        rng.shuffle(ids);ids.sort(key=lambda i:(not mem['hist'][i].get('repair',False),mem['hist'][i]['k']))
        for i in ids[:n]:sel[i]=tag
    while len(sel)<96:
        if not mem['order']:mem['order']=rng.permutation(sorted(pool)).tolist()
        m=mem['order'].pop()
        sel.setdefault(m,'rotate')
    assert list(sel.values()).count('rotate')>=48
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
def key(q):
    return (q['m'],tuple(q['cars']),q['start'],q['end'],q['src'],tuple(q['delta']),tuple(q.get('axes',[1,1])),q.get('prefix'),q.get('withdraw',False))
def unchanged_y(b,r):
    return not any((a==0 and y!=0) or (a in (0,3) and y in (1,2)) for a,y in zip(b['y'],r['y']))
def world_pair(b,r,i,t,reserved,axis):
    # A real observation at h requires first termination strictly after t+h.
    left=int(min(b['T'][i],r['T'][i])-t)
    if left<=1 or not np.any(abs(r['d'][i,t:t+min(3,left)])>1e-6):return
    real=np.zeros((2,2,1126),'f');a=np.zeros((2,3,2),'f')
    ok=np.array([left>1,left>3],bool)
    for j,v in enumerate([b,r]):
        for z,h in enumerate((1,3)):
            if ok[z]:real[j,z]=v['x'][i,t+h]
        a[j,:min(3,left)]=v['a'][i,t:t+min(3,left)]
    if not ok[1] and np.allclose(a[0,0],a[1,0],rtol=0,atol=1e-6):return
    return dict(m=b['m'],i=i,track=int(b['ids'][i]),t=t,ids=[b['idx'],r['idx']],y=[int(x['y'][i]) for x in (b,r)],
         axis=axis,reserved=reserved,root=b['x'][i,t].copy(),a=a,real=real,ok=ok)
def short(v):return {k:q for k,q in v.items() if not isinstance(q,np.ndarray)}
def choose_winner(b,rows):
    candidates=[];seen=set()
    for r in rows:
        z=admissible(b,r)
        if not z:continue
        q=r['job'];v=z['teach'];a=r['d'][v];change=np.abs(a)>1e-6
        identity=(tuple(v),tuple(r['T'][v].tolist()),hashlib.sha256(a.tobytes()).digest())
        if identity in seen:continue
        seen.add(identity)
        frames=int(change.any(2).sum())
        span=max(min(int(r['T'][i]),q['end'])-q['start'] for i in v)
        # Prefer the directly validated single-axis solution at equal rescue.
        score=(-len(z['rescued']),len(v),frames,span,int(change.any((0,1)).sum()),r['idx'])
        candidates.append((score,r,z))
    return min(candidates,key=lambda t:t[0]) if candidates else None
def trajectory(r,v,teach):
    end=int(max(r['T'][v]));T=r['T'][v].copy()
    x=r['x'][v,:end].copy();a=r['a'][v,:end].copy()
    valid=np.arange(end)[None,:]<T[:,None]
    mask=(np.abs(r['d'][v,:end])>1e-6) if teach else np.broadcast_to(valid[...,None],a.shape).copy()
    assert not (mask&~valid[...,None]).any()
    roots=[];critical=[]
    for n,L in enumerate(T):
        l=int(L)
        critical.append(int(np.argmax(np.linalg.norm(np.diff(a[n,:l],axis=0,prepend=a[n,:1]),axis=1))))
        if teach:
            ls=starts(dict(x=x[n,:l],a=a[n,:l],T=l))
            roots.append([j for j in ls if mask[n,j].any()])
    return dict(x=x,a=a,mask=mask,T=T,v=v,tracks=r['ids'][v].tolist(),idx=r['idx'],m=r['m'],
                roots=roots,critical=critical,changes=np.flatnonzero(mask.any((0,2))).tolist())
def build(k):
    gate=lock('packet')
    assert k%1000==0 and 0<=k<350000
    f=J/f'packet/{k}.pt';meta=f.with_suffix('.json')
    if meta.exists():return
    start=time.time();rng=np.random.default_rng(33000001+k)
    c,d=get_actor(k);actors={'C':c}
    mem=load(f.with_suffix('.request')) if k else source()
    if k:assert mem.pop('request')==(RUN,k,d)
    donors=[];seen={d}
    for a in [k-i for i in (1000,10000,50000) if k>=i]:
        h,sig=get_actor(a)
        if sig not in seen:actors[a]=h;donors.append(a);seen.add(sig)
    sim=Sim(actors);sel,due=select(k,mem,rng);base=sim.nominal
    runs=[];by=defaultdict(list);ledger=Counter();cache={};parts=[]
    def roll(js):
        # Reuse exact jobs and avoid trials beyond an already verified terminal.
        pending={}
        for q in js:
            sig=key(q)
            if sig not in cache:pending.setdefault(sig,q)
        work=list(pending.values())
        if work:
            cp=f.with_suffix('.part'+str(len(runs)));parts.append(cp)
            if cp.exists():
                v=load(cp);assert v['actor']==d and v['jobs']==work
                it=v['runs'];sim.count+=len(it);sim.frames+=v['frames']
            else:
                t0=sim.frames;it=list(sim.drive(work))
                atom(cp,dict(actor=d,jobs=work,runs=it,frames=sim.frames-t0))
            for r in it:
                r['idx']=len(runs);runs.append(r)
                m=r['m'];q=r['job'];cache[key(q)]=r;ledger[q['kind']]+=1
                if q['kind']=='base':base[m]=r
                else:
                    b=runs[q['prefix']] if 'prefix' in q else base[m];t=q['start']
                    assert np.array_equal(b['ids'],r['ids']) and np.array_equal(b['x'][:,:t+1],r['x'][:,:t+1]),(k,m,q,'prefix')
                    if q['kind'] in ['role_axis','handover','search']:by[m].append(r)
        return [cache[key(q)] for q in js]
    roll([job(i,group=g) for i,g in sel.items()])
    print('BASE',k,sum(len(b['y']) for b in base.values()),time.time()-start)
    follow=[followrow(v,base[v['m']],k) for v in due]
    order=list(base);rng.shuffle(order)
    order.sort(key=lambda m:(not base[m]['y'].any(),sel[m]!='lost',sel[m]!='weak'))
    maps=order[:24]
    def bad(m):
        b=base[m];return np.flatnonzero(b['y']).tolist() or list(range(len(b['T'])))
    search=[]
    search_keys=set()
    for n,m in enumerate(maps):
        b=base[m];fc=bad(m)
        for h in range(9):
            i=fc[(n+h//2)%len(fc)];L=int(b['T'][i])
            a=0 if h%2==0 else max(0,L-(6+h))
            end=min(90,a+12) if h%4 in (0,3) else 90
            src=donors[h//2] if h//2<len(donors) else 'C'
            delta=(0.,0.) if src!='C' else direction[(n+k//1000+h)%8]
            q=job(m,'search',[i],a,end,src,delta)
            while key(q) in search_keys:
                q=job(m,'search',[i],max(0,L-3),min(90,L+int(rng.integers(1,6))),delta=direction[int(rng.integers(8))])
            search_keys.add(key(q));search.append(q)
    roll(search)
    opts={m:option(base[m]) for m in order if len(base[m]['y'])>=2 and base[m]['y'].any()}
    focus=sorted(opts,key=lambda m:(m not in maps,opts[m][0][0]))
    cases=[(m,q) for depth in range(max([0]+list(map(len,opts.values())))) for m in focus for q in opts[m][depth:depth+1]][:18]
    tests=[];roles=[]
    for n,(m,(_,i,j,t)) in enumerate(cases):
        b=base[m];a=max(0,t-12);end=min(90,a+24)
        if b['y'][j] and not b['y'][i]:i,j=j,i
        src=donors[n%len(donors)] if donors and n%2==0 else 'C'
        delta=(0.,0.) if src!='C' else direction[4+(n+k//1000)%4]
        wins=[r for r in by[m] if admissible(b,r) and r['job']['cars']==[i] and r['job']['start']<b['T'][j]
              and (r['job']['src']!='C' or all(r['job']['delta']))]
        if wins:
            q=wins[0]['job'];a,end,src,delta=[q[h] for h in ('start','end','src','delta')]
        tests.extend(job(m,'role_axis',v,a,end,src,delta,case=n) for v in ([i],[j],[i,j]))
        tests.append(job(m,'role_axis',[i],a,end,src,delta,case=n,axes=[n%2,1-n%2]))
    trial=roll(tests)
    for n,(m,(_,i,j,t)) in enumerate(cases):
        b=base[m];z=trial[n*4:n*4+4]
        vi,vj,vij,axis=[bool(admissible(b,r)) for r in z]
        roles.append(dict(m=m,i=i,j=j,t=t,case='both_single' if vi and vj else 'i' if vi else 'j' if vj else 'joint' if vij else 'none',
            axis=axis,idx=[b['idx']]+[r['idx'] for r in z]))
    print('SEARCH',k,dict(ledger),donors,time.time()-start)
    chosen=[]
    for m in order:
        if not by[m]:continue
        best=choose_winner(base[m],by[m])
        raw=[r for r in by[m] if switched(r)[1] and any(base[m]['y'][i] for i in r['job']['cars'])]
        if best or raw:chosen.append((0 if best else 1,best[1] if best else max(raw,key=lambda r:max(r['T'][r['job']['cars']]))))
    chosen=[r for _,r in sorted(chosen,key=lambda v:v[0])[:22]]
    hand=[dict(m=r['m'],ref=r['idx'],idx=[]) for r in chosen]
    for h in [12,36,60,90]:
        jobs=[];indices=[]
        for n,r in enumerate(chosen):
            q=r['job'];a=q['start'];end=min(90,a+h)
            prior=hand[n]['idx']
            prev=runs[prior[-1]] if prior else r
            if (prev['job']['end']<=end and max(prev['T'][q['cars']])<=prev['job']['end']) or (r['job']['end']>=end and max(r['T'][q['cars']])<=end):
                hand[n]['idx'].append(prev['idx'] if prev['job']['end']<=end and max(prev['T'][q['cars']])<=prev['job']['end'] else r['idx'])
                continue
            jobs.append(dict(q,kind='handover',end=end,limit=h));indices.append(n)
        for n,r in zip(indices,roll(jobs)):hand[n]['idx'].append(r['idx'])
    # Prefer unique successful cars and scenes. A released teacher prefix is replayed exactly.
    candidates=[]
    for m,b in base.items():
        for i,L in enumerate(b['T']):
            if not b['y'][i] and L>=9:
                prior=mem['feedback'].get((m,i))
                t=max(0,min(int(L)//2,int(L)-9))
                if prior and prior[0]<=L-9:t=prior[0]
                candidates.append((int(not prior),int(L<18),rng.random(),b['idx'],int(i),t))
    if len(candidates)<32:
        for m in maps:
            for r in by[m]:
                if not admissible(base[m],r):continue
                for i in r['job']['cars']:
                    t=int(r['job']['end'])
                    if r['T'][i]>=t+9:candidates.append((2,0,rng.random(),r['idx'],i,t))
    roots=[];used=set();used_car=set()
    for unique in [True,False]:
        for _,_,_,ri,i,t in sorted(candidates):
            m=runs[ri]['m']
            if len(roots)>=32:break
            if (unique and m in used) or (m,i) in used_car:continue
            used.add(m);used_car.add((m,i));roots.append((ri,i,t))
    axes=['turn']*16+['long']*8+['small']*4+['mixed']*4
    for n,(ri,i,t) in enumerate(roots):
        prior=mem['feedback'].get((runs[ri]['m'],i))
        if prior and prior[0]==t and prior[1] in axes[n:]:
            z=axes.index(prior[1],n);axes[n],axes[z]=axes[z],axes[n]
    reserved=set()
    for name in ['turn','long','turn','small']:
        ids=[n for n,u in enumerate(axes[:len(roots)]) if n not in reserved and u==name and (runs[roots[n][0]]['m'],roots[n][1]) not in mem['feedback']]
        if ids:reserved.add(int(rng.choice(ids)))
    for n in reversed(range(len(roots))):
        if len(reserved)>=4:break
        reserved.add(n)
    pulses={'turn':(0.,.2),'long':(.28,0.),'small':(0.,.075),'mixed':(.14,.10)}
    js=[]
    for n,(ri,i,t) in enumerate(roots):
        b=runs[ri];m=b['m'];axis=axes[n]
        ext={}
        if ri!=base[m]['idx']:
            ext['prefix']=ri;sim.prefix[ri]=b
        for sign in [1,-1]:
            for remove in [False,True]:
                js.append(job(m,'response',[i],t,t+3,delta=np.array(pulses[axis])*sign,
                   root=n,sign=sign,axis=axis,withdraw=remove,reserved=n in reserved,**ext))
    response=roll(js)
    pairs=[];feedback=[];tests=[];verified=set();revoked=set()
    for n,(ri,i,t) in enumerate(roots):
        b=runs[ri];m=b['m'];axis=axes[n];h=t+3;sl=slice(h,h+6)
        assert b['y'][i]==0 and b['T'][i]>=h+6
        for sign,j in [(1,0),(-1,2)]:
            normal,off=response[4*n+j:4*n+j+2]
            assert np.array_equal(normal['x'][:,:h],off['x'][:,:h]) and np.array_equal(normal['a'][:,:h],off['a'][:,:h])
            if min(normal['T'][i],off['T'][i])>h:
                assert np.array_equal(normal['x'][:,h],off['x'][:,h])
            end=min(h+6,int(off['T'][i]))
            assert np.array_equal(off['a'][i,h:end],b['a'][i,h:end])
            pair=world_pair(b,normal,i,t,n in reserved,axis)
            if pair:pairs.append(pair)
            changed=bool(switched(normal)[0])
            valid=changed and normal['T'][i]>=h+6 and normal['y'][i]==0 and unchanged_y(b,normal) and unchanged_y(base[m],normal)
            necessary=bool(valid and off['y'][i]!=0)
            rms=float(np.sqrt(np.mean((normal['a'][i,sl]-b['a'][i,sl])**2))) if valid else 0.
            r=dict(m=m,k=k,i=i,track=int(b['ids'][i]),t=t,axis=axis,sign=sign,reserved=n in reserved,
                idx=[ri,normal['idx'],off['idx']],valid=bool(valid),necessary=necessary,rms=rms,changed=changed,
                y=[int(x['y'][i]) for x in [b,normal,off]],prefix='pure' if ri==base[m]['idx'] else 'released')
            tests.append(r)
            if n in reserved:continue
            tag=(m,i,axis,sign,t)
            if valid:verified.add(tag)
            elif changed:revoked.add(tag)
            if necessary and rms>=.02:
                feedback.append(dict(**r,x=np.stack([x['x'][i,sl] for x in (b,normal)]),a=np.stack([x['a'][i,sl] for x in (b,normal)])))
    # Unused slots go to distinct single-car alternatives. They cannot become withdrawal labels.
    extra=[];usedkeys=set(cache)
    attempts=0
    while len(runs)+len(extra)<600:
        attempts+=1
        assert attempts<12000,'no distinct search roots'
        targets=[m for m in order if base[m]['y'].any()]
        m=int(rng.choice((targets or order) if attempts<120 else order))
        b=base[m];i=int(rng.choice(bad(m)));T=int(b['T'][i])
        t=int(rng.integers(max(1,T-3)))
        delta=direction[int(rng.integers(len(direction)))]
        end=min(90,t+int(rng.choice([3,6,12,24,36,60,90])))
        if not np.any(np.abs((b['a'][i,t:min(T,end)]+delta).clip(-1,1)-b['a'][i,t:min(T,end)])>1e-6):continue
        q=job(m,'search',[i],t,end,delta=delta,refill=True)
        if key(q) in usedkeys:continue
        usedkeys.add(key(q));extra.append(q)
    roll(extra)
    assert sim.count==len(runs)==sum(BUDGET.values())==600
    # More training-only single-vehicle dynamics pairs when good roots are sparse.
    reserved_keys={(runs[roots[n][0]]['m'],roots[n][1],roots[n][2]) for n in reserved}
    for m,rows in by.items():
        for r in rows:
            if len(pairs)>=64:break
            q=r['job'];t=q['start']
            if len(q['cars'])!=1 or q['end']<t+3:continue
            i=q['cars'][0]
            if (m,i,t) in reserved_keys:continue
            p=world_pair(base[m],r,i,t,False,'extra')
            if p:pairs.append(p)
    print('SIM',k,dict(ledger),len(roots),len(pairs),len(feedback),time.time()-start)
    sol=[];anchors=[];ce=[];labels=[];enrollment=[];outcomes_c={}
    for m,b in base.items():
        y=b['y'];passed=np.flatnonzero(y==0).tolist()
        seen=mem['ever'].setdefault(m,set());lost=seen-set(passed)
        h=mem['hist'].setdefault(m,dict(streak=[0]*len(y),ids=b['ids'].tolist()))
        assert h['ids']==b['ids'].tolist()
        streak=[v+1 if y[i]==0 else 0 for i,v in enumerate(h['streak'])]
        h.update(streak=streak,k=k,status='lost' if lost else 'weak' if y.any() else 'ok',repair=bool(lost))
        seen.update(passed)
        for i,L in enumerate(b['T']):
            if L<=3:continue
            t=int(rng.integers(L-3))
            if (m,i,t) in reserved_keys:continue
            ce.append((m,b['idx'],[(k,torch.tensor(b['x'][i,t]),torch.tensor(b['x'][i,t+3]),
                 torch.tensor(b['a'][i,t:t+4]),int(L-t-4 if not y[i] else y[i]+89),0)]))
        summary=dict(m=m,k=k,y=y.tolist(),ids=h['ids'],passed=passed,lost=sorted(lost),streak=streak)
        outcomes_c[m]=summary
        if passed:
            g=trajectory(b,passed,False)
            anchors.append(dict(**summary,key=save_ref(k,m,'old',g)))
        best=choose_winner(b,by[m])
        if not best:continue
        score,r,label=best;v=label['teach'];new=label['rescued'];q=r['job']
        g=trajectory(r,v,True)
        first=g['changes'][0]
        blocks=sorted({first+6*((t-first)//6) for t in g['changes']})
        rec=dict(k=k,m=m,winner=r['idx'],new=new,teach=v,old=passed,source=q['src'],ids=h['ids'],
             base_y=y.tolist(),version=d,mode=q['kind'],frames=score[2],start=q['start'],end=q['end'],
             gain_type=['repair' if i in seen else 'first' for i in new])
        labels.append(rec)
        sol.append(dict(**rec,key=save_ref(k,m,'new',g),blocks=blocks,segment=any(g['roots'])))
        if m not in mem['registered']:enrollment.append(rec)
    chosen=[enrollment[j] for j in rng.permutation(len(enrollment))[:4]]
    for z in chosen:
        mem['registered'].add(z['m'])
        for gap in FOLLOW:mem['due'].setdefault(k+gap,[]).append(dict(**z,gap=gap))
    for m,i,axis,sign,t in revoked:
        if mem['feedback'].get((m,i))==(t,axis,sign):mem['feedback'].pop((m,i))
    for g in feedback:mem['feedback'][g['m'],g['i']]=(g['t'],g['axis'],g['sign'])
    ids=[];trace=[]
    for z in runs:
        v,n=switched(z)
        changes=[dict(i=i,axes=[np.flatnonzero(abs(z['d'][i,:,u])>1e-6).tolist() for u in (0,1)]) for i in v]
        ids.append(dict(idx=z['idx'],**z['job'],scenario=z['scenario'],ids=z['ids'].tolist(),y=z['y'].tolist(),
            T=z['T'].tolist(),changed=v,changes=changes,frames=n))
        trace.append((z['a'],z['d'],z['event']))
    data=dict(run=RUN,k=k,actor=d,hist=mem,follow=follow,chosen=chosen,base=outcomes_c,anchors=anchors,
        pairs=pairs,solutions=sol,feedback=feedback,tests=tests,verified=verified,revoked=revoked,ce=ce)
    atom(f,data);atom(f.with_suffix('.actions'),trace)
    details=dict(run=RUN,k=k,ids=ids,pairs=list(map(short,pairs)),tests=tests,roles=roles,hand=hand,labels=labels,chosen=chosen,follow=follow)
    atom(f.with_suffix('.audit'),details,True)
    stat=dict(run=RUN,k=k,actor=d,donors=donors,ledger=ledger,types=Counter(sel.values()),frames=sim.frames,
        maps=maps,base_ok=sum(int((v['y']==0).sum()) for v in base.values()),cars=sum(len(v['y']) for v in base.values()),
        unresolved=sum(bool(base[m]['y'].any()) for m in maps),refill=len(extra),
        roots=len(roots),reserved=len(reserved),eligible=sum(not p['reserved'] for p in pairs),
        roles=Counter(z['case'] for z in roles),necessary=sum(z['necessary'] for z in tests),
        critical=len(feedback),anchors=len(anchors),winners=len(labels),gained=sum(len(z['new']) for z in labels),
        enrolled=len(chosen),due=len(follow),sha=sha(f),audit=sha(f.with_suffix('.audit')),elapsed=time.time()-start)
    atom(meta,stat,True)
    for part in parts:part.unlink()
    print('READY',stat)
if __name__=='__main__':build(int(sys.argv[1]))
