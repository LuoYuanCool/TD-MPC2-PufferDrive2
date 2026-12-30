"""One fixed raw controller per packet. All intervention decisions use training scenes only."""
from sim34 import *
from roles34 import pick_bundle
from clock34 import FOLLOW,BUDGET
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
        joint=int(all(y[i]==0 for i in v['new']+v['old'])),
        net=int((y==0).sum()-len(v['old'])),harm=sum(int(a in (0,3) and b in (1,2)) for a,b in zip(v['base_y'],y)))
def source():
    return dict(due={},hist={},order=[],ever={},verified={},anchors={},registered=set())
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
def key(q):return (q['m'],tuple(q['rules']))
def pair(b,u,v,cars,t,axis,reserved=False):
    if any(b['T'][i]<=t for i in cars):return
    delta=np.zeros((2,2,2),'f')
    for j,r in enumerate((u,v)):
        for i,z,l,a,h in r['job']['rules']:
            if i not in cars or z!=t or l!=t+3:return
            delta[j,cars.index(i)]=(a,h)
            if not (abs(r['d'][i,t:l])>1e-6).any():return
    if not any(np.max(abs(u['a'][i,t]-v['a'][i,t]))>1e-6 for i in cars):return
    root=np.zeros((2,1126),'f');root[:len(cars)]=b['x'][cars,t]
    # Real states are used only by separate response supervision, never as outcome inputs.
    seq=np.zeros((2,3,2),'f');real=np.zeros((2,2,1126),'f');ok=np.zeros(2,bool)
    i=cars[0]
    for j,r in enumerate([u,v]):
        n=min(3,int(r['T'][i])-t)
        seq[j,:n]=r['a'][i,t:t+n]
        for l,h in enumerate((1,3)):
            ok[l]=min(u['T'][i],v['T'][i])>t+h
            if ok[l]:real[j,l]=r['x'][i,t+h]
    def count(r):
        y=r['y'];a=(y[cars]==0).sum()
        return [int(a),int((y==0).sum()-a),int(np.isin(y,[1,2]).sum())]
    Y=np.array([count(u),count(v)],'f');net,inc=(Y[0]-Y[1])[:2].sum(),Y[0,2]-Y[1,2]
    return dict(m=b['m'],cars=cars,t=t,axis=axis,reserved=reserved,ids=[u['idx'],v['idx']],
        root=root,delta=delta,mask=np.array([True,len(cars)>1]),Y=Y,seq=seq,real=real,ok=ok,
        tracks=b['ids'][cars].tolist(),net=int(net),inc=int(inc),kind='flip' if net else 'incident' if inc else 'tie')
def feedback(b,u,v,cars,t):
    if any(r['y'][i]!=0 for i in cars for r in (u,v)):return []
    end=max([z[2] for r in (u,v) for z in r['job']['rules']])
    items=[]
    for i in cars:
        times=[l for l in [end,end+1,end+3,end+6,end+12] if l<min(u['T'][i],v['T'][i]) and np.max(abs(u['a'][i,l]-v['a'][i,l]))>1e-6]
        if times:
            items.append(dict(m=b['m'],i=i,track=int(b['ids'][i]),t=t,times=times,ids=[u['idx'],v['idx']],
                x=np.stack([z['x'][i,times] for z in (u,v)],1),a=np.stack([z['a'][i,times] for z in (u,v)],1)))
    return items
def offset(b,i,t,h,a,kind):
    return job(b['m'],kind,[(i,t,min(t+h,90),*a)])
def recover(b,mem,rng):
    m=b['m']
    bad=np.flatnonzero(b['y']).tolist()
    rng.shuffle(bad)
    for i in bad:
        path=mem['anchors'].get((m,i))
        if not path:continue
        k,_,kind=path
        g=pickle.loads(zlib.decompress((J/f'packet/{k}.refs/{m}.{kind}').read_bytes()))
        j=g['v'].index(i);last=int(min(b['T'][i],g['T'][j]))
        diff=b['a'][i,:last]-g['a'][j,:last]
        mismatch=np.flatnonzero((abs(diff)>[.15,.06]).any(1))
        t=int(mismatch[0]) if len(mismatch) else int(np.linalg.norm(diff,axis=1).argmax())
        return i,min(t,87),k
    i=bad[0] if bad else int(b['T'].argmax())
    return i,max(0,min(87,int(b['T'][i])-int(rng.choice([6,12,24,48])))),None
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
    return dict(x=x,a=a,mask=mask,T=T,v=v,tracks=r['ids'][v].tolist(),idx=r['idx'],m=r['m'],
                roots=roots,critical=critical,changes=np.flatnonzero(mask.any((0,2))).tolist())
def build(k):
    gate=lock('packet')
    assert k%1000==0 and 0<=k<350000
    f=J/f'packet/{k}.pt';meta=f.with_suffix('.json')
    if meta.exists():return
    start=time.time();rng=np.random.default_rng(34000001+k)
    c,d=get_actor(k);actors={'C':c}
    mem=load(f.with_suffix('.request')) if k else source()
    if k:assert mem.pop('request')==(RUN,k,d)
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
                    if m not in reserved:by[m].append(r)
        return [cache[key(q)] for q in js]
    roll([job(i,group=g) for i,g in sel.items()])
    print('BASE',k,sum(len(b['y']) for b in base.values()),time.time()-start)
    follow=[followrow(v,base[v['m']],k) for v in due]
    order=list(base);rng.shuffle(order)
    order.sort(key=lambda m:(not base[m]['y'].any(),sel[m]!='lost',sel[m]!='weak'))
    # Four maps held out before intervention outcomes are known.
    reserved=set(rng.choice([i for i in order if sel[i]=='rotate'],4,replace=False).tolist())
    eligible=[i for i in order if i not in reserved]
    probes=eligible[:20]+rng.choice(eligible[20:],8,replace=False).tolist()+sorted(reserved)
    pairs=[];resp=[];seen_pairs=set();origins=[]
    def add(b,u,v,cars,t,axis):
        sig=tuple(sorted([u['idx'],v['idx']]))+tuple(cars)
        if sig in seen_pairs:return
        seen_pairs.add(sig)
        g=pair(b,u,v,cars,t,axis,b['m'] in reserved)
        if g:pairs.append(g)
        if b['m'] not in reserved:resp.extend(feedback(b,u,v,cars,t))
    js=[]
    for j,m in enumerate(probes):
        b=base[m];bad=np.flatnonzero(b['y'])
        i=int(rng.choice(bad)) if len(bad) and j%4!=3 else int(rng.integers(len(b['T'])))
        mode=j%4;t=0
        if mode==1:
            op=option(b)
            if op:i=op[0][1];t=max(0,op[0][-1]-6)
        if mode==2:
            a=b['a'][i,:b['T'][i],0];t=max(0,int(np.argmin(a))-3)
        if mode==3:t=int(rng.integers(b['T'][i]))
        t=min(87,t);origins.append((m,i,t,mode))
        h=.075 if (j//4+j)%2 else .20
        for a in [(.45,0),(-.45,0),(0,h),(0,-h)]:js.append(offset(b,i,t,3,a,'pulse'))
    rs=roll(js)
    for j,(m,i,t,_) in enumerate(origins):
        b=base[m];z=rs[j*4:j*4+4]
        for axis,l in enumerate([0,2]):
            add(b,z[l],z[l+1],[i],t,axis)
            if m not in reserved:
                for w in (z[l],z[l+1]):add(b,b,w,[i],t,axis)
    choices=sorted((op[0],m,op[1:]) for m in eligible for op in option(base[m])[:1])[:18]
    js=[];roles=[]
    for n,(_,m,(i,j,t)) in enumerate(choices):
        t=max(0,min(81,t-6));b=base[m]
        length=6 if n%3==2 else 3
        t2=t+(int(n%2+1) if length==6 and t+2<b['T'][j] else 0)
        roles.append((m,i,j,t,t2,length))
        for a,h in [(1,0),(0,-1),(1,-1),(-1,0),(0,1),(-1,1)]:
            js.append(job(m,'roles',[(r,z,z+length,u*.45,0) for r,z,u in [(i,t,a),(j,t2,h)] if u]))
    rs=roll(js)
    for n,(m,i,j,t,t2,L) in enumerate(roles):
        b=base[m];a,x,y,z,w,v=rs[n*6:n*6+6]
        for u,h,g in [(y,v,[i,j]),(a,z,[i]),(w,x,[j]),(y,a,[i,j]),(y,x,[i,j]),(v,z,[i,j]),(v,w,[i,j])]:
            add(b,u,h,g,t if g!=[j] else t2,'roles')
    js=[];corr=[]
    for n,m in enumerate(eligible[:18]):
        b=base[m];i,t,src=recover(b,mem,rng);corr.append((m,i,t,src))
        for a in [(.6,0),(-.6,0),(0,.30),(0,-.30),(.52,.22),(.52,-.22)]:
            js.append(offset(b,i,t,[3,6,12][n%3],a,'correction'))
    rs=roll(js)
    for j,(m,i,t,_) in enumerate(corr):
        z=rs[j*6:j*6+6]
        for l in (0,2,4):add(base[m],z[l],z[l+1],[i],t,'correction')
    def priority(r):
        b=base[r['m']];y=r['y']
        return (not bool(admissible(b,r)),int((y!=0).sum()-(b['y']!=0).sum()),-int(sum(y[j]==0 for j in r['job']['cars'])),r['idx'])
    cand=sorted([r for m in eligible for r in by[m] if switched(r)[0] and r['job']['start']<=87],key=priority)
    best={}
    for r in cand:best.setdefault(r['m'],r)
    js=[];parents=[]
    for r in list(best.values())[:16]:
        q=r['job'];parents.append(r['idx'])
        for h in (3,6,12,24):
            js.append(job(r['m'],'release',[(i,t,min(t+h,90),a,b) for i,t,u,a,b in q['rules']]))
    releases=roll(js)
    for r in releases:
        q=r['job'];add(base[r['m']],base[r['m']],r,q['cars'],q['start'],'release')
    assert all(n<=BUDGET[g] for g,n in ledger.items()) and sim.count<=504
    print('SIM',k,dict(ledger),len(pairs),len(resp),time.time()-start)
    sol=[];anchors=[];ce=[];labels=[];enrollment=[];outcomes_c={}
    for m,b in base.items():
        y=b['y'];passed=np.flatnonzero(y==0).tolist()
        seen=mem['ever'].setdefault(m,set());lost=seen-set(passed)
        h=mem['hist'].setdefault(m,dict(streak=[0]*len(y),ids=b['ids'].tolist()))
        assert h['ids']==b['ids'].tolist()
        streak=[v+1 if y[i]==0 else 0 for i,v in enumerate(h['streak'])]
        h.update(streak=streak,k=k,status='lost' if lost else 'weak' if y.any() else 'ok',repair=bool(lost))
        seen.update(passed)
        if m in reserved:continue
        for i,L in enumerate(b['T']):
            if L<=3:continue
            t=int(rng.integers(L-3))
            ce.append((m,b['idx'],[(k,torch.tensor(b['x'][i,t]),torch.tensor(b['x'][i,t+3]),
                 torch.tensor(b['a'][i,t:t+4]),int(L-t-4 if not y[i] else y[i]+89),0)]))
        summary=dict(m=m,k=k,y=y.tolist(),ids=h['ids'],passed=passed,lost=sorted(lost),streak=streak)
        outcomes_c[m]=summary
        if passed:
            g=trajectory(b,passed,False)
            key0=save_ref(k,m,'old',g)
            anchors.append(dict(**summary,key=key0))
            for i in passed:
                if (m,i) not in mem['anchors'] or streak[i]==2:mem['anchors'][m,i]=key0
        best=choose_winner(b,by[m])
        if not best:continue
        score,r,label=best;v=label['teach'];new=label['rescued'];q=r['job']
        g=trajectory(r,v,True)
        first=g['changes'][0]
        blocks=sorted({first+6*((t-first)//6) for t in g['changes']})
        rec=dict(k=k,m=m,winner=r['idx'],new=new,teach=v,old=passed,source=k,ids=h['ids'],
             base_y=y.tolist(),version=d,mode=q['kind'],frames=score[2],start=q['start'],end=q['end'],
             gain_type=['repair' if i in seen else 'first' for i in new])
        labels.append(rec)
        sol.append(dict(**rec,key=save_ref(k,m,'new',g),blocks=blocks))
        if m not in mem['registered']:enrollment.append(rec)
    chosen=[enrollment[j] for j in rng.permutation(len(enrollment))[:4]]
    for z in chosen:
        mem['registered'].add(z['m'])
        for gap in FOLLOW:mem['due'].setdefault(k+gap,[]).append(dict(**z,gap=gap))
    # Fixed drift rows from these successful real trajectories. Separate gate maps.
    def reference(success):
        rows=[]
        for m in eligible:
            b=base[m]
            for i,T in enumerate(b['T']):
                if success and b['y'][i]!=0:continue
                for t in (0,10,30,45,60):
                    if t<T:rows.append((m,i,t))
        rng.shuffle(rows)
        out=[];counts=Counter();vis=Counter()
        while rows and len(out)<64:
            z=min(rows,key=lambda z:(counts[z[2]],vis[z[0]]))
            rows.remove(z);out.append(z);counts[z[2]]+=1;vis[z[0]]+=1
        return out
    refs=reference(True);temp=not bool(refs)
    if temp:refs=reference(False)
    xx=torch.tensor(np.stack([base[m]['x'][i,t] for m,i,t in refs]))
    with torch.inference_mode():u0=c(xx)
    drift=dict(x=xx,u=u0,keys=refs,temp=temp)
    gates=rng.choice(sorted(pool-set(sel)),64,replace=False).tolist()
    ids=[];trace=[]
    for z in runs:
        v,n=switched(z)
        changes=[dict(i=i,axes=[np.flatnonzero(abs(z['d'][i,:,u])>1e-6).tolist() for u in (0,1)]) for i in v]
        ids.append(dict(idx=z['idx'],**z['job'],scenario=z['scenario'],ids=z['ids'].tolist(),y=z['y'].tolist(),
            T=z['T'].tolist(),changed=v,changes=changes,frames=n))
        trace.append((z['a'],z['d'],z['event']))
    data=dict(run=RUN,k=k,actor=d,hist=mem,follow=follow,chosen=chosen,base=outcomes_c,anchors=anchors,
        pairs=pairs,solutions=sol,response=resp,ce=ce,drift=drift,gates=gates)
    atom(f,data);atom(f.with_suffix('.actions'),trace)
    details=dict(run=RUN,k=k,ids=ids,pairs=list(map(short,pairs)),roles=roles,pulses=origins,corr=corr,releases=parents,refs=refs,gates=gates,labels=labels,chosen=chosen,follow=follow)
    atom(f.with_suffix('.audit'),details,True)
    stat=dict(run=RUN,k=k,actor=d,ledger=ledger,types=Counter(sel.values()),frames=sim.frames,
        base_ok=sum(int((v['y']==0).sum()) for v in base.values()),cars=sum(len(v['y']) for v in base.values()),
        roots=len(origins),reserved=len(reserved),eligible=Counter(p['kind'] for p in pairs if not p['reserved']),
        held=Counter(p['kind'] for p in pairs if p['reserved']),responses=len(resp),joint=sum(len(z['teach'])>1 for z in labels),
        anchors=len(anchors),winners=len(labels),gained=sum(len(z['new']) for z in labels),
        refs=len(refs),temporary=temp,enrolled=len(chosen),due=len(follow),sha=sha(f),audit=sha(f.with_suffix('.audit')),elapsed=time.time()-start)
    atom(meta,stat,True)
    for part in parts:part.unlink()
    print('READY',stat)
if __name__=='__main__':build(int(sys.argv[1]))
