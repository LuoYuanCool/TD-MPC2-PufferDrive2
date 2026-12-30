"""Frozen C_b, whole-map teacher control and tested handback. Training split only."""
from sim35 import *
from clock35 import BUDGET,FOLLOW,TOTAL
from collections import Counter,defaultdict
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
def option(b):
    n=len(b['T']);rows=[]
    for i in range(n):
        for j in range(i+1,n):
            end=int(min(b['T'][i],b['T'][j]))
            d=np.linalg.norm(b['xy'][i,:end]-b['xy'][j,:end],axis=-1);t=int(d.argmin())
            crash=all(b['y'][s]==1 and abs(b['T'][s]-t)<=2 for s in (i,j)) and d[t]<9
            rows.append(((not crash,not bool(b['y'][i] or b['y'][j]),d[0]<=d[t]+.1,float(d[t])),i,j,t))
    return sorted(rows)
def accepted(b,r,roles=None):
    q=r['job']; roles=q['cars'] if roles is None else roles
    y=b['y'];z=r['y']
    if (not roles or (z[roles]!=0).any() or ((y==0)&(z!=0)).any()
       or (np.isin(y,[0,3])&np.isin(z,[1,2])).any()):return
    gain=np.flatnonzero((y!=0)&(z==0)).tolist()
    if not gain:return
    used=((abs(r['d'])>1e-6).any(-1)&np.isin(r['source'],[1,2]))[roles]
    if not used.any(1).all():return
    n=int(np.isin(r['source'][roles],[1,2]).sum())
    return (-len(gain),len(roles),n,r['idx']),gain
def choose_root(b,j,anchor=None):
    y=b['y'];idx=np.flatnonzero(y if y.any() else y==0)
    i=int(idx[j%len(idx)]) if anchor is None else int(anchor)
    near=[row for row in option(b) if i in row[1:3]]
    t=int(b['T'][i])
    if j%4==0:t0=0
    elif j%4==1 and near:t0=max(0,near[0][3]-3)
    else:t0=t-(3,9,18)[j%3]
    return i,max(0,min(t-1,86,t0)),(sum(near[0][1:3])-i if near else None)

def truthpair(b,u,v,i,t,axis,kind):
    if not (min(int(q['T'][i]) for q in (u,v))>t+1):return
    if not np.array_equal(u['x'][i,t],v['x'][i,t]):raise ValueError(('root',b['m'],i,t))
    x=u['x'][i,t].copy();real=np.zeros((2,2,1126),'f');seq=np.zeros((2,3,2),'f')
    reward=np.zeros((2,3),'f');evt=np.zeros((2,3),'u1')
    ok=np.array([min(u['T'][i],v['T'][i])>t+h for h in (1,3)],bool)
    for d,r in enumerate((u,v)):
        l=min(int(r['T'][i])-t,3)
        seq[d,:l]=r['a'][i,t:t+l];reward[d,:l]=r['r'][i,t:t+l];evt[d,:l]=r['event'][i,t:t+l]
        for h,lag in enumerate((1,3)):
            if ok[h]:real[d,h]=r['x'][i,t+lag]
    if np.array_equal(seq[0,:1],seq[1,:1]):return
    return dict(root=x,seq=seq,real=real,ok=ok,reward=reward,event=evt,m=b['m'],i=int(i),t=t,axis=axis,
                kind=kind,ids=[u['idx'],v['idx']],S=[int((z['y']==0).sum()) for z in (u,v)],
                I=[int(np.isin(z['y'],[1,2]).sum()) for z in (u,v)])
def plan(m,kind,roles,l,u,bias,teacher=None,**kw):
    return job(m,kind,[(i,l,u,*a) for i,a in zip(roles,bias,strict=True)],teacher=teacher,**kw)
def control(m,b,h,j,which,k):
    prev=h.get('passed',{})
    lost=[int(i) for i in prev if b['y'][i]!=0]
    target=lost[j%len(lost)] if lost else None
    i,t,peer=choose_root(b,j,target)
    r=(k//1000+j)%4
    sign=1. if r%2==0 else -1.
    p=(sign*.45,0.) if r<2 else (0.,sign*.075)
    if which==0:
        if lost:return plan(m,'search',[i],0,90,[(0,0)],prev[i])
        return plan(m,'search',[i],t,min(t+3,90),[p])
    if which==1 and peer is not None:
        st=max(0,min(t,int(b['T'][peer])-3))
        if lost and j%2==0:return plan(m,'search',[i,peer],0,90,[(0,0)]*2,prev[i])
        return plan(m,'search',[i,peer],st,min(90,st+6),[(.45*sign,0.),(-.45*sign,0.)])
    if which<=2:
        return plan(m,'search',[i],t,min(t+3,90),[(-p[0],-p[1])])
    p=[(.45,0.),(-.45,0.),(0.,.075),(0.,-.075),(.45,.075),(.45,-.075)][(j+which)%6]
    l=[0,max(0,int(b['T'][i])-18),max(0,int(b['T'][i])-9),3][(j+which//3)%4]
    if l>=b['T'][i]:l=0
    return plan(m,'long',[i],l,min(90,l+[12,24,45,90][(j+which)%4]),[p])

def build(k):
    gate=lock('packet')
    assert k%1000==0 and 0<=k<=TOTAL and not (J/'STOP').exists()
    f=J/f'packet/{k}.pt';meta=f.with_suffix('.json')
    if meta.is_file():return
    start=time.time();rng=np.random.default_rng(35000001+k)
    c,d=get_actor(k);actors={'C':c}
    mem=load(f.with_suffix('.request')) if k else source()
    if k:assert mem.pop('request')==(RUN,k,d)
    sim=Sim(actors);sel,due=select(k,mem,rng);base={};runs=[];by=defaultdict(list)
    ledger=Counter();parts=[];interventions=[];held=[];fm=[];annotations=[]
    def roll(tag,js):
        if not js:return []
        if (J/'STOP').exists():raise SystemExit(10)
        assert len(js)+len(runs)<=600,(len(js),len(runs))
        part=f.with_suffix('.part'+str(len(runs)));parts.append(part)
        if part.is_file():
            z=load(part);assert z['actor']==d and z['jobs']==js
            batch=z['runs'];sim.frames+=z['frames'];sim.count+=len(batch)
        else:
            before=sim.frames
            for q in js:
                v=q.get('teacher')
                if v is not None and v not in actors:actors[v]=get_actor(v)[0]
            batch=list(sim.drive(js))
            atom(part,dict(actor=d,jobs=js,runs=batch,frames=sim.frames-before))
        ledger[tag]+=len(batch)
        for q,r in zip(js,batch,strict=True):
            m=r['m'];r['idx']=len(runs);runs.append(r)
            if tag=='base':base[m]=r
            else:
                assert np.array_equal(base[m]['ids'],r['ids']) and np.array_equal(base[m]['x'][:,0],r['x'][:,0])
                by[m].append(r)
        return batch
    roll('base',[job(i,group=g) for i,g in sel.items() if k<TOTAL or g=='due'])
    follow=[followrow(v,base[v['m']],k) for v in due]
    for v in follow:
        v['retaught']=mem['hist'][v['m']].get('last_taught',-1)>v['k']
    if k==TOTAL:
        atom(f,dict(run=RUN,k=k,actor=d,follow=follow));atom(meta,dict(run=RUN,k=k,actor=d,sha=sha(f),due=len(due),ledger=ledger),True)
        for p in parts:p.unlink()
        return
    print('BASE',k,sum(len(b['y']) for b in base.values()),time.time()-start)
    order=list(base);rng.shuffle(order);order.sort(key=lambda m:(not base[m]['y'].any(),sel[m]!='lost',sel[m]!='weak'))
    reserved=set(rng.choice([m for m in order if sel[m]=='rotate'],4,replace=False).tolist())
    train=[m for m in order if m not in reserved]
    hist=mem['hist']
    def search(j,m,w):return control(m,base[m],hist.get(m,{}),j,w,k)
    roll('search',[search(j,m,w) for j,m in enumerate(train[:48]) for w in range(3)])
    roots=[]
    for j,m in enumerate(sorted(reserved)+rng.choice(train,28,replace=False).tolist()):
        b=base[m];i,t,_=choose_root(b,j)
        if b['T'][i]<=t+3:t=max(0,int(b['T'][i])-4)
        roots.append((m,i,t))
    def offsets():return [(.45,0.),(-.45,0.),(0.,.075),(0.,-.075)]
    probes=roll('model',[job(m,'model',[(i,t,t+3,*p)]) for m,i,t in roots for p in offsets()])
    for j,(m,i,t) in enumerate(roots):
        for axis in range(2):
            pos,neg=probes[4*j+axis*2:4*j+axis*2+2]
            for l,r,tag in [(pos,neg,'sign'),(base[m],pos,'plus'),(base[m],neg,'minus')]:
                p=truthpair(base[m],l,r,i,t,axis,tag)
                if p is not None:(held if m in reserved else fm).append(p)
    def best(m,allowed):
        a=[]
        for r in by[m]:
            if r['job']['kind'] not in allowed:continue
            val=accepted(base[m],r)
            if val:a.append((val[0],r,val[1]))
        return min(a,key=lambda v:v[0]) if a else None
    search_modes=('search','long','model')
    def found():
        return {m:v for m in train if (v:=best(m,search_modes))}
    # Reclaim unused handoff and recovery slots, retaining capacity for newly found solutions.
    pool2=train[48:]+train[:48]
    roll('extra',[search(j,m,3) for j,m in enumerate(pool2[:40])])
    j=0
    while True:
        n=len(found())
        free=600-len(runs)-min(n,32)*4-64
        take=min(32,free-4)
        if take<=0:break
        roll('reflow',[search(a%len(pool2),pool2[a%len(pool2)],4+a//len(pool2)) for a in range(j,j+take)])
        j+=take
    def window(r,mode,l=None,h=None,exclude=None):
        q=r['job'];rules=[]
        for i,t,u,a,b in q['rules']:
            if i==exclude:continue
            rules.append((i,t if l is None else l,u if h is None else h,a,b))
        return job(q['m'],mode,rules,teacher=q.get('teacher'),parent=r['idx'])
    designs=found()
    selected=sorted(designs,key=lambda m:designs[m][0])[:min(32,(600-len(runs))//4)]
    tried=[];parents={}
    for j,m in enumerate(selected):
        _,r,gain=designs[m];q=r['job'];l,h=q['start'],q['end']
        trial=[window(r,'recheck')]
        if len(q['cars'])>1:
            trial.extend(window(r,'remove',exclude=i) for i in q['cars'])
        shift=(3,6)[(k//1000+j)%2];cut=2*shift
        opts=[(l+shift,h),(l,h-cut),(l+shift,h+shift),(max(0,l-shift),h)]
        if h-l<=6:opts=[(l+1,h),(l,h-1),(l+shift,h+shift),(max(0,l-1),h)]
        if h-l>6 and j%3==1:opts[1:3]=opts[1:3][::-1]
        if h-l>6 and j%3==2:opts[0:3]=opts[2::-1]
        for a,b in opts:
            if 0<=a<b<=90 and (a,b)!=(l,h) and len(trial)<4:trial.append(window(r,'handoff',a,b))
        tried.extend(trial)
    roll('handoff',tried)
    winners={};removed={}
    for m in selected:
        v=designs[m][1]
        orig=next(r for r in by[m] if r['job']['kind']=='recheck')
        assert np.array_equal(orig['y'],v['y']) and np.array_equal(orig['a'],v['a']),(m,'recheck')
        # Removal of the only teacher is the stored identical student-only baseline.
        z=best(m,('recheck','remove','handoff'))
        if z is None:continue
        _,r,gain=z
        if len(r['job']['cars'])>1 and r['job']['kind']=='handoff':
            # Do not attribute an untested two-role shortened plan to both roles.
            z=best(m,('recheck','remove'));_,r,gain=z
        removed[m]=[base[m]['idx']]+[p['idx'] for p in by[m] if p['job']['kind']=='remove']
        winners[m]=z
    print('SEARCH',k,len(runs),len(winners),time.time()-start)
    # The ordinary checks are at reset and along the actual student's path.
    # Only two different raw versions passing independently qualify an old reference.
    updates={};anchors=[];ordinary=[];ce=[];oldgroups={};labels=[];solutions=[]
    for m in train:
        b=base[m];old=hist.get(m,{})
        prev=old.get('y',[]);y=b['y'].tolist()
        if prev:assert b['ids'].tolist()==old['ids']
        passed={**old.get('passed',{})}
        stable={};seeded={};oklist=[];pts=[]
        for i,w in enumerate(y):
            if w:continue
            passed[i]=k
            key=old.get('seeded',{}).get(i,k)
            seeded[i]=key
            if prev and prev[i]==0 and old['actor']!=d:
                stable[i]=key
                oklist.append(i)
            n=int(b['T'][i])
            times=np.unique(np.linspace(0,n-1,min(18,n)).round().astype(int))
            pts.append(dict(i=i,t=times,x=b['x'][i,times],a=b['a'][i,times]))
        if pts:save_ref(k,m,'student',pts)
        if oklist:oldgroups[m]=oklist
        lost=any(z==0 and w!=0 for z,w in zip(prev,y))
        status0='lost' if lost or (any(y) and old.get('status')=='lost') else ('weak' if any(y) else 'ok')
        hist[m]=dict(k=k,actor=d,y=y,passed=passed,stable=stable,seeded=seeded,status=status0,
             ids=b['ids'].tolist(),last_taught=old.get('last_taught',-1))
        updates[m]=dict(stable=stable,passed=[i for i,v in enumerate(y) if not v],y=y)
        n=len(y);i=int(rng.integers(n));t=int(rng.integers(int(b['T'][i])))
        ordinary.append((m,i,t,b['x'][i,t].copy()))
        if m not in winners:continue
        score,r,gain=winners[m];q=r['job'];cars=q['cars']
        use=(r['source'][cars]==1)&(np.arange(r['source'].shape[1])[None,:]<r['T'][cars,None])
        good=np.flatnonzero(use.all(0))
        if not len(good):continue
        # One synchronous action label per directly controlled role. All labels from one actual rollout.
        key=save_ref(k,m,'new',dict(cars=cars,t=good,x=r['x'][cars][:,good],a=r['a'][cars][:,good]))
        restored=[int(i) for i,v in enumerate(y) if not v]
        before=[p for p in by[m] if p['job']['kind']=='handoff' and accepted(b,p) is None and p['job']['end']<q['end']]
        boundary=max((p['job']['end'] for p in before),default=-1)
        rec=dict(k=k,m=m,key=key,cars=cars,new=gain,old=restored,base_y=y,ids=b['ids'].tolist(),winner=r['idx'],
                 start=q['start'],end=q['end'],frames=score[2],boundary=boundary,n=len(good),teacher=q.get('teacher'),
                 removal=removed[m],source=base[m]['idx'],version=d,rules=q['rules'])
        labels.append(rec);hist[m]['last_taught']=k
    # Matched recovery points only after the perturbation and before the first event on either branch.
    feed=[];pairs=[];recover=[];calib=[];ordinary_restore=[]
    ordered=sorted(labels,key=lambda z:-(z['end']-z['start']))
    todo=[(z['m'],z['cars'],runs[z['winner']],False) for z in ordered]
    old=[(m,ls[:1],base[m],True) for m,ls in oldgroups.items() if m not in winners]
    if old:todo=todo[:12]+old[:4]+todo[12:]+old[4:]
    for j,(m,cars,r,isold) in enumerate(todo[:16]):
        i=cars[j%len(cars)];q=r['job'];end=int(min(q['end'],r['T'][cars].min()))
        if end<=1:continue
        t=max(0,min(end-4,[max(0,q['start']-3),q['start'],(q['start']+end)//2,end-10][j%4]))
        h=min(t+3,end-1)
        if h<=t:continue
        for axis,(a,b) in enumerate(offsets()):
            feed.append(job(m,'feedback',q['rules'],teacher=q.get('teacher'),parent=r['idx'],
                focus=i,anchor=isold,team=cars,axis=axis//2,pulse=(i,t,h,a,b)))
    feed=feed[:600-len(runs)]
    for r in roll('feedback',feed):
        q=r['job'];m=q['m'];b=base[m];clean=runs[q['parent']];i,t,h,_,_=q['pulse'];cars=q['team']
        if not (abs(r['d'][i,t:h])>1.e-6).any():continue
        p=truthpair(b,clean,r,i,t,q['axis'],'recovery')
        if p is not None:fm.append(p)
        if q['anchor']:
            if any(r['y'][b['y']==0]) or ((np.isin(b['y'],[0,3]))&np.isin(r['y'],[1,2])).any():continue
        else:
            val=accepted(b,r)
            if not val or not set(winners[m][2])<=set(val[1]):continue
        end=min(q['end'],int(clean['T'][cars].min()),int(r['T'][cars].min()))
        lo=max(q['start'],h)
        points=sorted({lo,lo+1,lo+3,lo+6,lo+12,(lo+end)//2,max(lo,end-2)})
        times=[a for a in points if a<end and (q['anchor'] or ((r['source'][cars,a]==1).all() and (clean['source'][cars,a]==1).all()))]
        if not times:continue
        x,a=[np.stack([z[v][cars][:,times] for z in (clean,r)],2) for v in ('x','a')]
        keep=np.flatnonzero((x[:,:,0]!=x[:,:,1]).any(-1).any(0))
        if not len(keep):continue
        ident=save_ref(k,m,'response'+str(r['idx']),dict(t=np.array(times)[keep],x=x[:,keep],a=a[:,keep]))
        recover.append(dict(k=k,m=m,key=ident,cars=cars,n=len(keep),anchor=q['anchor'],origin=clean['idx'],pulse=r['idx']))
    # Remaining budget: feedback exploration over additional, disjoint student-visited roots.
    rest=600-len(runs)
    more=[]
    for j in range(rest):
        m=pool2[(j//2)%len(pool2)];b=base[m]
        i,t,_=choose_root(b,j//2+7);t=max(0,min(t,int(b['T'][i])-4))
        axis=(k//1000+j//2)%2;p=offsets()[2*axis+j%2]
        more.append(job(m,'probe',[(i,t,t+3,*p)],target=i,axis=axis))
    for r in roll('reflow',more):
        q=r['job'];b=base[q['m']];i=q['target'];p=truthpair(b,b,r,i,q['start'],q['axis'],'explore')
        if p is not None:fm.append(p)
    choices=[z for z in labels if z['m'] not in mem['registered']]
    choices.sort(key=lambda z:hashlib.sha256(f"{RUN}/{z['m']}".encode()).digest())
    chosen=choices[:4]
    for z in chosen:
        mem['registered'].add(z['m'])
        for h in FOLLOW:mem['due'].setdefault(k+h,[]).append(dict(**z,gap=h))
    # Clean autonomous trajectories with known first event only, separate from native replay.
    for m in train:
        b=base[m]
        for i,L in enumerate(b['T'].tolist()):
            if L<4:continue
            t=int(rng.integers(L-3));label=int(L-t-4 if not b['y'][i] else b['y'][i]+89)
            ce.append((m,b['idx'],[(k,torch.tensor(b['x'][i,t]),torch.tensor(b['x'][i,t+3]),
                         torch.tensor(b['a'][i,t:t+4]),label,0)]))
    out=dict(run=RUN,k=k,actor=d,hist=mem,base=updates,train=train,reserved=reserved,
           chosen=chosen,follow=follow,solutions=labels,recover=recover,ordinary=ordinary,ce=ce,fm=fm,held=held)
    assert len(ordinary)>0 and len(fm)>0 and not ({p['m'] for p in fm}|set(train))&reserved
    atom(f,out)
    raw=[dict(idx=r['idx'],**r['job'],scenario=r['scenario'],ids=r['ids'].tolist(),y=r['y'].tolist(),
        T=r['T'].tolist(),changes=int((abs(r['d'])>1.e-6).any(2).sum())) for r in runs]
    atom(f.with_suffix('.actions'),[(z['a'],z['d'],z['source'],z['event'],z['r']) for z in runs])
    atom(f.with_suffix('.audit'),dict(run=RUN,k=k,actor=d,raw=raw,roots=roots,labels=labels,recover=recover,follow=follow,held=sorted(reserved)),True)
    stat=dict(run=RUN,k=k,actor=d,ledger=ledger,types=Counter(sel.values()),frames=sim.frames,
        base_ok=sum(int((v['y']==0).sum()) for v in base.values()),cars=sum(len(v['y']) for v in base.values()),
        roots=len(roots),reserved=len(reserved),F=len(fm),Fmaps=len(set(t['m'] for t in fm)),held=len(held),
        responses=len(recover),old_responses=sum(r['anchor'] for r in recover),joint=sum(len(z['cars'])>1 for z in labels),
        old_maps=len(oldgroups),winners=len(labels),gained=sum(len(z['new']) for z in labels),
        student_prefix=sum(z['start']>0 for z in labels),frames_help=sum(z['frames'] for z in labels),
        enrolled=len(chosen),due=len(follow),sha=sha(f),audit=sha(f.with_suffix('.audit')),elapsed=time.time()-start)
    atom(meta,stat,True)
    for p in parts:p.unlink()
    print('READY',stat)
if __name__=='__main__':build(int(sys.argv[1]))
