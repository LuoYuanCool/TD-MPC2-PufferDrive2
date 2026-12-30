"""Deterministic, real log-traffic forks. Each packet is tied to its immutable online E+pi."""
from sim29 import *
from collections import Counter,defaultdict
from operators29 import state_from_obs,kinematics
geo={int(r['map_id']):float(r['initial_distance']) for r in csv.DictReader((J/'proof/pool.csv').open())}
def band(m):return int(geo[m]>=20)+int(geo[m]>=40)
def stratified(ids,rng):
    bins=[rng.permutation(sorted(m for m in ids if band(m)==i)).tolist() for i in range(3)]
    order=rng.permutation(3)
    return [bins[j][i] for i in range(max(map(len,bins))) for j in order if i<len(bins[j])]
def hh(*items):
    h=hashlib.sha256()
    for x in items:h.update(x.tobytes() if isinstance(x,np.ndarray) else str(x).encode())
    return h.hexdigest()
def common(c,r,t):
    assert c['m']==r['m'] and min(c['T'],r['T'])>t
    assert np.array_equal(c['x'][:t+1],r['x'][:t+1]) and np.array_equal(c['a'][:t],r['a'][:t]),(c['m'],t)
def direction_jobs(c,t,ax,size,duration=1):
    pos=np.zeros((90,2),'f');pos[t:t+duration,ax]=size
    return [dict(c['j'],probe=sg*pos,root=t,force=duration,axis=ax) for sg in [1,-1]]
def score_roots(c,axis):
    # Operational proxies from visible state only. t+1,t+3 and endpoints are validation masks.
    x=c['x'][:-3];a=c['a'][:-3];v=x[:,2]*100
    gap=np.linalg.norm(x[:,:2],axis=1)*200
    cars=x[:,8:225].reshape(len(x),31,7)
    dx,dy=cars[:,:,0]*200,cars[:,:,1]*200
    near=((dx>0)&(dx<28)&(abs(dy)<2.5)).any(1)
    crossing=((abs(dx)<20)&(abs(dy)>2.5)&(abs(dy)<15)).any(1)
    cur=abs(a[:,1]);prev=np.r_[0,cur[:-1]]
    if not axis:
        return {'following_brake':near&(a[:,0]<0),'cross_yield':crossing&(a[:,0]<0),
          'restart':(abs(v)<2)&(a[:,0]>0),'fast_goal':(v>8)&(gap<30),
          'pre_incident':(c['y'] in (1,2))&(np.arange(len(v))>=c['T']-10),'uniform':v==v}
    return {'turn_entry':(cur>prev+.02)&(cur>.05),'turn_hold':(prev>.07)&(cur>.07),
            'turn_exit':(cur+.02<prev)&(prev>.05),'avoid':(near|crossing)&(cur>.04),
            'edge_proxy':(c['y']==2)&(np.arange(len(v))>=c['T']-12),
            'recenter':(abs(x[:,1])>.005)&(x[:,1]*a[:,1]>0),'uniform':v==v}
def pick_roots(base,rng):
    ids=[m for m,c in base.items() if c['T']>3]
    selected=[]
    for ax in range(2):
        scores={m:score_roots(base[m],ax) for m in ids}
        if not scores:continue
        tags=list(next(iter(scores.values())))
        used=set()
        for i in range(24):
            tag=tags[i%len(tags)]
            possible=[m for m in ids if m not in used and scores[m][tag].any()]
            if not possible:tag='uniform';possible=[m for m in ids if m not in used]
            if not possible:break
            m=int(rng.choice(possible));used.add(m);c=base[m];t=int(rng.choice(np.flatnonzero(scores[m][tag])))
            selected.append((m,t,ax,tag))
    return selected
def intervention(c,t,ax):
    seq=c['a'][t:t+3]
    jobs=[]
    for sign in (1,-1):
        u=seq.copy();u[0,ax]=np.clip(u[0,ax]+sign*(.4 if not ax else .1),-1.,1.)
        jobs.append(job(c['m'],fixed=u,root=t,axis=ax))
    return jobs
def paired(c,p,q,t,ax,k,tag):
    m=c['m'];rx=c['x'][t]
    common(c,p,t);common(c,q,t)
    e=min(s['T'] for s in (c,p,q))-t-1
    if e<1:return None
    a=np.stack([s['j']['fixed'] for s in (p,q)])
    assert np.array_equal(a[0,1:],a[1,1:]) and a[0,0,1-ax]==a[1,0,1-ax] and a[0,0,ax]>a[1,0,ax]
    for u,r in zip(a,(p,q)):assert np.array_equal(r['a'][t:t+min(e,3)],u[:min(e,3)])
    ok=np.array([True,e>=3])
    real=np.stack([[r['x'][t+h] if e>=h else np.zeros_like(rx) for h in (1,3)] for r in (p,q)])
    state=state_from_obs(torch.tensor(np.stack([rx,rx])))
    errors=[]
    for u in torch.tensor(a).transpose(0,1):
        state=kinematics(state,u)
        errors.append(state.numpy())
    err=np.abs(np.stack([errors[0],errors[2]],1)-state_from_obs(torch.tensor(real)).numpy())[:,ok]
    prefix=hh(c['x'][:t+1],c['a'][:t])
    key0=hh(key(s.roster[m]),prefix,t,ax,a)
    return dict(m=m,t=t,k=k,ax=ax,tag=tag,root=rx,real=real,a=a,ok=ok,id=hh(key0,k),content=key0,prefix=prefix,
       y=[r['y'] for r in (c,p,q)],error=err.max((0,1)).tolist(),speed=float(rx[2]*100))
def one_step(c,r,t,k):
    common(c,r,t)
    if (c['y']==0)==(r['y']==0) or np.array_equal(c['a'][t],r['a'][t]):return None
    good,bad=(c,r) if not c['y'] else (r,c)
    return dict(m=c['m'],id=hh(k,c['m'],t,c['x'][t],good['a'][t],bad['a'][t]),side='rescue' if c['y'] else 'break',
      good=good['a'][t],bad=bad['a'][t],prefix=c['a'][:t],x=c['x'][max(0,t-3):t+1],R1=good['T']-t-1,k=k)
def windows(c,k,rng):
    T=c['T'];y=c['y']
    if T<4:return []
    return [(k,torch.tensor(c['x'][t]),torch.tensor(c['x'][t+3]),torch.tensor(c['a'][t:t+4]),T-t-4 if not y else y+89,0)
       for cut in np.array_split(np.arange(T-3),min(4,T-3)) for t in [int(rng.choice(cut))]]
def motion(m,i,c,rng):
    n=(3,6,12)[(i//2)%3];axis=int(rng.integers(2))
    t=int(rng.integers(max(1,c['T']-n))) if i%4>=2 else 0
    if i%2==0 or not hasattr(motion,'prev'):
        u=rng.uniform(-1,1,2)
        u[axis]=rng.choice([-1,1]);u*=np.array([.28,.09] if (i//2)%2==0 else [.90,.42])
        motion.prev=u
    u=motion.prev*(1 if i%2==0 else -1)
    b=np.zeros((90,2),'f');b[t:t+n]=u
    if (i//2)%4==3:b[t+n:t+2*n]=u*[.5,-1]
    return job(m,bias=b,root=t,duration=n)
def changed(r):return float(abs(r['a']-r['p']).sum())
def label(r,mask,group,k,source,extras,matched):
    assert r['y']==0
    xs=[r['x']];ys=[r['a']];desc=[(r['idx'],t) for t in range(r['T'])]
    pairs=[]
    for p,q in extras:
        starts=[]
        for b in (p,q):
            if b['y']:continue
            cut=b['j']['root']+b['j']['force']
            if cut>=b['T']:continue
            starts.append(len(desc));xs.append(b['x'][cut:]);ys.append(b['a'][cut:])
            desc.extend((b['idx'],i) for i in range(cut,b['T']))
        if len(starts)==2:
            pairs.extend((starts[0]+i,starts[1]+i) for i in range(min(starts[1]-starts[0],len(desc)-starts[1])))
    return dict(m=r['m'],k=k,source=source,group=group,x=np.concatenate(xs),a=np.concatenate(ys),
       mask=np.array(mask,'f'),desc=desc,pairs=pairs,n0=r['T'],matched=matched)
def build(k,request):
 gate=lock('sample')
 assert k%1000==0 and 0<=k<=349000 and request['k']==k
 dst=J/f'packet/{k}.pt'
 if dst.exists():
    v=load(dst)
    assert v['run']==RUN and v['request']==request
    return
 start=time.time();status('sample',k,'centers')
 rng=np.random.default_rng(29000000+k)
 c,d=get_actor(k);assert d==request['actor']
 sim=Simulator(c)
 mem=request['mem'];old=mem['hist'];due=mem['queue'].get(k,[])
 uniform=rng.choice(sorted(pool),24,replace=False).tolist()
 ids=list(dict.fromkeys(uniform+[q['m'] for q in due]))
 assert len(ids)<=88
 seen={m for m,h in old.items() if 'first' in h}
 revisit=stratified(seen-set(ids),rng)
 ids+=revisit[:min(8,(96-len(ids))//2)]
 ids+=stratified(pool-set(ids)-seen,rng)[:96-len(ids)]
 if len(ids)<96:ids+=stratified(pool-set(ids),rng)[:96-len(ids)]
 assert len(ids)==96 and len(set(ids))==96
 history=[];ledger=Counter()
 def run(stage,js):
    if not js:return []
    assert sim.count+len(js)<=600
    status('sample',k,stage,prior=sim.count)
    rr=sim.drive(js);ledger[stage]+=len(rr)
    for r in rr:
        r['idx']=len(history);history.append(r)
    return rr
 base={r['m']:r for r in run('online',[job(m) for m in ids])}
 good={m for m in ids if not base[m]['y']};fail=set(ids)-good
 rec=[]
 for m in ids:
    h=old.get(m,{})
    state=('N' if m not in seen else 'R') if m in fail else ('F' if m not in seen else 'K' if h.get('streak',0)>=2 else 'R+' if h.get('lost') else 'F+')
    b=base[m]
    rec.append(dict(m=m,y=b['y'],T=b['T'],group=state,uniform=m in uniform,bin=band(m),prior=h.get('last'),first=h.get('first')))
 groups={q['m']:q['group'] for q in rec}
 roots=pick_roots(base,rng)
 outcomes=run('physical',[j for m,t,ax,tag in roots for j in intervention(base[m],t,ax)])
 pairs=[paired(base[m],outcomes[2*i],outcomes[2*i+1],t,ax,k,tag) for i,(m,t,ax,tag) in enumerate(roots)]
 pairs=[r for r in pairs if r is not None]
 rank=[];sol=defaultdict(list);cross=defaultdict(list);robust=defaultdict(list);selected={}
 def offer(r):
    m=r['m']
    if m in fail and not r['y']:sol[m].append(r)
 # Same-state, one changed action only. Both policies resume the current deployed rule.
 target=stratified(good,rng)[:12]+stratified(fail,rng)[:12]
 jj=[]
 for i,m in enumerate(target):
    b=base[m];t=int(rng.integers(max(1,b['T'])))
    jj.extend(direction_jobs(b,t,i%2,(.8,.28)[i%2]))
 for b in run('single',jj):
    t=b['j']['root'];p=one_step(base[b['m']],b,t,k)
    if p:rank.append(p)
    if not b['y'] and b['m'] in fail:
        # The deliberate one-step search action is a source, never a recovery probe.
        b['j']['bias']=b['j'].pop('probe');offer(b)
 teachers={};triple=[]
 chosen_history=[]
 if k:
    prev=max(0,k-10000)
    t,o=get_actor(prev)
    if o!=d:
        sim.actors['H']=t;sim.actors['M']=middle(c,t)
        teachers.update(H=prev,M=[k,prev])
        # Include current wins as well to detect losses caused by interpolation.
        hard=stratified(fail-seen,rng)[:12]+stratified(fail&seen,rng)[:8]
        hard=list(dict.fromkeys(hard+stratified(fail-set(hard),rng)))[:20]
        probes=hard+stratified(good,rng)[:4]
        hist=run('history',[job(m,src) for m in probes for src in ('H','M')])
        for m,r,u in zip(probes,hist[::2],hist[1::2]):
            offer(r);offer(u)
            if m in fail and r['y'] and u['y']:triple.append(m)
    # Greedy coverage archive outside recent 11. Replay at most one older complete policy per map.
    older=[v for v in mem['archive'] if v<k-10000]
    for ix,v in enumerate(older):
        ms=[m for m in sorted(fail&seen) if m in mem['coverage'][v] and m not in chosen_history][:12-len(chosen_history)]
        if not ms:continue
        src='A'+str(v);sim.actors[src]=get_actor(v)[0];teachers[src]=v
        chosen_history+=ms
        for r in run('older',[job(m,src) for m in ms]):offer(r)
 def search(n,stage):
    if not fail or n<2:return
    new=stratified(fail-seen,rng);other=stratified(fail&seen,rng)
    both=new+other;js=[]
    for i in range(n//2):
        m=new[i%len(new)] if new and i%2==0 else both[(i//2)%len(both)]
        z=motion(m,2*i,base[m],rng)
        js.extend([z,dict(z,bias=-z['bias'])])
    for r in run(stage,js):offer(r)
 search(384-sim.count,'wide')
 triple=sorted(triple,key=lambda m:(m in seen,-geo[m]))[:8]
 axes=[(1,0),(0,1)]
 double=run('double_fail',[job(m,'H',mask=ax) for m in triple for ax in axes])
 for r in double:
    if not r['y']:cross[r['m']].append(r)
 # A working full teacher is re-evaluated with both cross-axis controls.
 proposals={m:min(v,key=changed) for m,v in sol.items() if v}
 priority=stratified(set(proposals)-set(cross),rng)[:(96-len(double))//2]
 split=run('replace',[dict(proposals[m]['j'],mask=ax) for m in priority for ax in axes])
 for r in split:
    if not r['y']:cross[r['m']].append(r)
 def stress(rr,stage,duration,offset):
    js=[]
    for i,b in enumerate(rr):
        if b['T']<=duration:continue
        t=min(int((b['T']-duration-1)*offset),b['T']-duration-1)
        ax=(i+k//1000+duration)%2
        js.extend(direction_jobs(b,t,ax,[.28,.075][ax],duration))
    results=run(stage,js)
    index={r['m']:r for r in rr}
    for a,b in zip(results[::2],results[1::2]):
        # Multiple alternative controls on one map can be tested in the same batch.
        orig=next(z for z in rr if z['m']==a['m'] and z['j'].get('mask')==a['j'].get('mask'))
        for q in (a,b):common(orig,q,q['j']['root'])
        robust[orig['idx']].append((a,b))
 ties=[r for v in cross.values() if len(v)==2 for r in v]
 if ties:stress(ties,'tie',1,.33)
 for m in set(proposals)|set(cross):
    def criterion(r):
        return (-sum(t['y']==0 for pp in robust[r['idx']] for t in pp),changed(r))
    if cross.get(m):selected[m]=min(cross[m],key=criterion)
    elif m in priority:selected[m]=proposals[m]
 # Reassign unused axis trials to handoff and offset recovery. No crossing of the 600 limit.
 budget=600-sim.count
 hand=stratified(selected,rng)[:min(24,budget//5)]
 for frac in (.25,.5,.75):
    js=[]
    for m in hand:
        b=selected[m];begin=int(frac*min(base[m]['T'],b['T']))
        if begin<1:continue
        if 'bias' in b['j'] and not b['j']['bias'][begin:].any():continue
        js.append(dict(b['j'],interval=(begin,90)))
    for r in run('handoff',js):
        if not r['y']:selected[r['m']]=r
 for m in good:selected[m]=base[m]
 protected=[m for m in ids if m in selected and groups[m] in ('F','K','R','R+')]
 active=list(dict.fromkeys(protected+stratified(set(selected)-set(protected),rng)))
 # First try a one-frame impulse. For easy branches move it, then lengthen.
 for duration,offset in [(1,.32),(3,.58),(6,.19)]:
    remaining=(600-sim.count)//2
    candidates=[selected[m] for m in active if selected[m]['T']>duration]
    if duration>1:candidates=[r for r in candidates if any(not a['y'] and not b['y'] for a,b in robust[r['idx']])]
    stress(candidates[:remaining],'stress'+str(duration),duration,offset)
 # Fill otherwise unused cost with additional paired roots, without repeating exact content.
 remaining=(600-sim.count)//2
 if remaining:
    fresh=[];avoid={(m,t,a) for m,t,a,_ in roots}
    for i in range(remaining):
        choices=[m for m in ids if base[m]['T']>3]
        if not choices:break
        m=int(rng.choice(choices));t=int(rng.integers(base[m]['T']-3))
        if (m,t,i%2) not in avoid:fresh.append((m,t,i%2));avoid.add((m,t,i%2))
    extra=run('more_roots',[j for m,t,a in fresh for j in intervention(base[m],t,a)])
    for i,(m,t,a) in enumerate(fresh):
        item=paired(base[m],extra[i*2],extra[i*2+1],t,a,k,'uniform_extra')
        if item is not None:pairs.append(item)
 samples=[]
 for m,r in selected.items():
    src=r['j']['src']
    if 'bias' in r['j']:src='offset'
    if r['idx'] in [x['idx'] for x in double]:src='double'
    samples.append(label(r,r['j'].get('mask',(1,1)),groups[m],k,src,robust[r['idx']],r['idx']))
 ce=[]
 for i,b in enumerate(base.values()):
    ww=windows(b,k,rng)
    if ww:ce.append((b['m'],-i-1,ww))
 assert sim.count==len(history)<=600 and all(m in pool for m in ids)
 packed=dict(k=k,run=RUN,actor=d,request=request,records=rec,due=due,teachers=teachers,pairs=pairs,teach=samples,rank=rank,ce=ce)
 # Preserve raw trajectories, including both successes and rejected branches.
 atom(J/f'packet/raw_{k}.pt',history);atom(dst,packed)
 meta=dict(k=k,run=RUN,actor=d,sha=sha(dst),raw_sha=sha(J/f'packet/raw_{k}.pt'),cost=sim.count,frames=sim.frames,slots=sim.calls,
     seconds=time.time()-start,ledger=dict(ledger),center=len(good),records=rec,due=due,teachers=teachers,triple=triple,
     rank=Counter(b['side'] for b in rank),pairs=len(pairs),valid3=sum(int(b['ok'][1]) for b in pairs),
     roots=[{key:p[key] for key in ('m','ax','tag','id','content','t','error','speed','y')} for p in pairs],
     teach=[dict(m=u['m'],group=u['group'],src=u['source'],axis=u['mask'].tolist(),match=u['matched'],n=len(u['x']),pairs=len(u['pairs'])) for u in samples],
     outcomes=[dict(m=r['m'],idx=r['idx'],steps=r['T'],y=r['y'],source=r['j']['src']) for r in history])
 atom(dst.with_suffix('.json'),meta,True);status('sample',k,'ready',cost=sim.count)
 print('PACKET',k,ledger,len(pairs),len(rank),len(samples),len(good),time.time()-start)
def empty():
 return dict(hist={},coverage={},archive=[],queue={},N={},first={},uses={},contents={},cursor={},effects={})
if __name__=='__main__':
    k=int(sys.argv[1])
    q=load(J/'request.pt') if k else dict(mem=empty(),k=0,actor=get_actor(0)[1])
    build(k,q)
