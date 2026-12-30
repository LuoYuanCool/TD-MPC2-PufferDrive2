"""Deterministic, real log-traffic forks. Each packet is tied to its immutable online E+pi."""
from sim30 import *
from collections import Counter,defaultdict
from operators30 import state_from_obs,kinematics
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
from segment30 import starts
from direction30 import inspect
from clock30 import BUDGET
from bank30 import empty
import shutil
georows={int(r['map_id']):r for r in csv.DictReader((J/'proof/pool.csv').open())}
def keyof(m):
    r=georows[m]
    return (int(m),r['scenario_id'],int(r['track_id']))
def windowhash(r,t):return hh(keyof(r['m']),t,r['x'][t:t+4],r['a'][t:t+3])

def build(k,request):
 gate=lock('sample')
 assert k%1000==0 and 0<=k<=349000 and request['k']==k
 dst=J/f'packet/{k}.pt'
 if dst.with_suffix('.json').exists():
    v=load(dst)
    assert v['run']==RUN and v['request']==request
    return
 start=time.time();status('sample',k,'centers')
 rng=np.random.default_rng(29000000+k)
 c,d=get_actor(k);assert d==request['actor']
 sim=Simulator(c)
 mem=request['mem'];old=mem['hist'];due=mem['queue'].get(k,[])
 uniform=rng.choice(sorted(pool),24,replace=False).tolist()
 must=list(dict.fromkeys(uniform+[q['m'] for q in due]))
 ids=must[:96]
 seen={m for m,h in old.items() if 'first' in h}
 for m in mem['retry']:
    if m not in ids and len(ids)<96:ids.append(m)
 revisit=stratified(seen-set(ids),rng)
 ids+=revisit[:min(8,(96-len(ids))//2)]
 ids+=stratified(pool-set(ids)-seen,rng)[:96-len(ids)]
 if len(ids)<96:ids+=stratified(pool-set(ids),rng)[:96-len(ids)]
 assert len(ids)==96 and len(set(ids))==96
 history=[];ledger=Counter();times=Counter();loads=0
 journal=J/f'packet/partial_{k}'
 journal.mkdir(exist_ok=True)
 def run(stage,js):
    if not js:return []
    assert stage in BUDGET and sim.count+len(js)<=600
    status('sample',k,stage,prior=sim.count)
    # Durable ledger before another batch of forks. A restart cannot draw another packet.
    name=journal/f'{sim.count}.pt'
    sig=hh(stage,k,d,*[hh(*[hh(t,v) for t,v in sorted(j.items())]) for j in js])
    if name.exists():
        entry=load(name)
        assert entry['sig']==sig
        rr=entry['r'];sim.count+=len(rr);sim.frames+=sum(r['T'] for r in rr);sim.calls+=entry['calls']
    else:
        a=time.time();p=time.process_time();f=sim.calls
        rr=sim.drive(js)
        entry=dict(sig=sig,r=rr,elapsed=time.time()-a,cpu=time.process_time()-p,calls=sim.calls-f)
        atom(name,entry)
    times[stage]+=entry['elapsed'];times['cpu']+=entry['cpu']
    ledger[stage]+=len(rr)
    for r in rr:
        r.update(idx=len(history),k=k,category=stage,keys=keyof(r['m']),seed=20261119)
        history.append(r)
    return rr
 base={r['m']:r for r in run('center',[job(m) for m in ids])}
 extra=must[96:];assert len(extra)<=24
 base.update({r['m']:r for r in run('restore',[job(m,retest=True) for m in extra])})
 ids=list(base)
 good={m for m in ids if not base[m]['y']};fail=set(ids)-good
 rec=[]
 for m in ids:
    h=old.get(m,{})
    state=('N' if m not in seen else 'R') if m in fail else ('F' if m not in seen else 'K' if h.get('streak',0)>=2 else 'R+' if h.get('lost') else 'F+')
    b=base[m]
    rec.append(dict(m=m,keys=keyof(m),idx=b['idx'],y=b['y'],T=b['T'],group=state,uniform=m in uniform,bin=band(m),prior=h.get('last'),
         last_success=h.get('last_success'),first=h.get('first'),streak=h.get('streak',0),last_at=h.get('at')))
 groups={q['m']:q['group'] for q in rec}
 roots=pick_roots(base,rng)
 outcomes=run('paired',[j for m,t,ax,tag in roots for j in intervention(base[m],t,ax)])
 pairs=[paired(base[m],outcomes[2*i],outcomes[2*i+1],t,ax,k,tag) for i,(m,t,ax,tag) in enumerate(roots)]
 pairs=[r for r in pairs if r is not None]
 rank=[];sol=defaultdict(list);cross=defaultdict(list);robust=defaultdict(list);selected={}
 axes=[(1,0),(0,1)]
 def offer(r):
    m=r['m'];b=base[m];j=r['j']
    assert 'probe' not in j and m in fail
    t=j.get('interval',(j.get('root',0),90))[0]
    common(b,r,t)
    changed_at=np.flatnonzero(np.any(r['a']!=r['p'],axis=-1))
    if not len(changed_at):return
    begin=int(changed_at[0]);end=int(changed_at[-1])+1
    common(b,r,begin)
    r.update(begin=begin,end=end,tail=r['T']-end,pre=hh(r['x'][:begin+1],r['a'][:begin]))
    if r['y']==0 and r['tail']>0:sol[m].append(r)
 # Single-action search is separate from pressure and from the closed-loop gate.
 target=stratified(good,rng)[:12]+stratified(fail-seen,rng)[:12]
 jj=[]
 for i,m in enumerate(target):
    b=base[m];t=int(rng.integers(max(1,b['T'])))
    for j in direction_jobs(b,t,i%2,(.8,.28)[i%2]):
        j.update(bias=j.pop('probe'),mask=axes[i%2],purpose='single');jj.append(j)
 for b in run('discovery',jj):
    m=b['m'];t=b['j']['root'];p=one_step(base[m],b,t,k)
    if p:rank.append(p)
    if m in fail:offer(b)
 teachers={};events=[]
 def teacher(v):
    nonlocal loads
    tag='V'+str(v)
    if tag not in sim.actors:
        model,h=get_actor(v);loads+=1
        teachers[tag]=dict(version=v,sha=h)
        sim.actors[tag]=model
    return tag
 # R events are replayed using the most recent successful policy, including 1-9k.
 rlist=sorted(fail&seen,key=lambda m:(m not in mem['retry'],-old[m]['last_success'],m))
 chosen=rlist[:12]
 if len(rlist)>12:
    older=[m for m in rlist if k-old[m]['last_success']>=10000]
    if older:chosen=list(dict.fromkeys(rlist[:10]+older[:2]+rlist))[:12]
 tested={};best={}
 for v in dict.fromkeys(old[m]['last_success'] for m in rlist):
    ms=[m for m in rlist if old[m]['last_success']==v]
    room=120-ledger['restore']
    if not room:break
    h=teacher(v)
    for r in run('restore',[job(m,h,purpose='latest') for m in ms[:room]]):
        tested[r['m']]=r;best[r['m']]=r
 for m in rlist:
    hist=old[m];v=hist['last_success'];r=tested.get(m)
    events.append(dict(m=m,v=v,age=k-v,trial=r['idx'] if r else None,hit=r['y']==0 if r else None,
       selected=m in chosen,reason=('capacity' if not r else 'event_limit' if m not in chosen else 'searched')))
    if m in chosen and r and r['y'] and len(hist['versions'])>1 and ledger['restore']<120:
        z,=run('restore',[job(m,teacher(hist['versions'][-2]),purpose='older')])
        if not z['y']:best[m]=z
 def hand(m,i):
    # Direct C-prefix, bounded feedback, C-tail. Long opening and short interior both tried.
    b=base[m];T=b['T'];a=[0,max(0,min(T-1,T//2)),max(0,min(T-1,T//4)),0,0,max(0,T-8)][i]
    duration=[20,6,12,10,30,3][i]
    if i==0 and T<=10:duration=max(1,T//2)
    return job(m,best[m]['j']['src'],interval=(a,min(90,a+duration)),root=a,purpose='handoff')
 for i in range(3):
    js=[hand(m,i) for m in chosen if m in best]
    for r in run('restore',js[:120-ledger['restore']]):offer(r)
 # Cold seed and wide sign-pairs preserve the original legal exploration stream.
 def search(n,priority=False):
    if not fail or n<2:return
    new=stratified(fail-seen,rng);other=stratified(fail&seen,rng)
    if priority:
        new.sort(key=lambda m:(bool(sol.get(m)),m not in mem['retry']))
    both=new+other;js=[]
    for i in range(n//2):
        m=new[i%len(new)] if new and (i%2==0 or priority or (k and i<42)) else both[(i//2)%len(both)]
        z=motion(m,2*i,base[m],rng)
        if priority and i%3==1:
            b=z['bias'];t=z['root'];u=b[t].copy();b[:]=0;b[t:min(90,t+20)]=u
            z['duration']=20
        z['purpose']='timed'
        js.extend([z,dict(z,bias=-z['bias'])])
    for r in run('discovery',js):offer(r)
 search((192 if k==0 else 168)-ledger['discovery'])
 if k:
    # Use remaining history allocation for direct C intervals and two-source axis crosses.
    for i in (3,4,5):
        js=[hand(m,i) for m in chosen if m in best and not any(r['tail']>=10 for r in sol.get(m,()))]
        for r in run('restore',js[:max(0,120-ledger['restore']-16)]):offer(r)
    hard=[m for m in stratified(fail-seen,rng) if not sol.get(m)]
    if hard and ledger['restore']<=116:
        src=teacher(k-1000)
        sim.actors['mid']=middle(c,sim.actors[src]);teachers['mid']=[k,k-1000]
        js=[]
        for m in hard[:min(8,(120-ledger['restore'])//4)]:
            for tag,mask in [(src,(1,1)),('mid',(1,1)),(src,(1,0)),(src,(0,1))]:
                js.append(job(m,tag,interval=(0,12),mask=mask,purpose='recent_cross'))
        for r in run('restore',js):offer(r)
 # Leave all verification, symmetric direction, and sentinel slots protected.
 spare=max(0,120-ledger['restore'])
 if not k:
    spare-=min(24,spare)
 if spare:search(spare,True)
 def quality(r):
    return (r['tail']<10,not (r['begin'] in starts(r)),r['begin']==0,changed(r))
 proposals={m:min(v,key=quality) for m,v in sol.items() if v}
 priority=stratified(set(proposals),rng)
 priority.sort(key=lambda m:m not in mem['retry'])
 need=[m for m in priority if proposals[m]['j'].get('mask',(1,1))==(1,1)][:16]
 trials=run('verify',[dict(proposals[m]['j'],mask=ax,purpose='split') for m in need for ax in axes])
 for r in trials:
    offer(r)
    if not r['y'] and r.get('tail',0)>0:cross[r['m']].append(r)
 def stress(rr,duration=1):
    js=[];order=[]
    for i,b in enumerate(rr):
        # Real disturbance after assistance. Only the subsequent successful actions are labels.
        start=b.get('end',0);end=b['T']-duration
        if start>=end:continue
        t=start+int((end-start)*.32)
        ax=(i+k//1000+duration)%2
        js.extend(direction_jobs(b,t,ax,[.28,.075][ax],duration));order.append(b)
    results=run('verify',js)
    for orig,a,b in zip(order,results[::2],results[1::2]):
        for r in (a,b):common(orig,r,r['j']['root'])
        robust[orig['idx']].append((a,b))
 ties=[m for m in need if len(cross[m])==2]
 stress([r for m in ties[:(48-ledger['verify'])//4] for r in cross[m]])
 axis_status={}
 for m,r in proposals.items():
    if cross.get(m):
        def criterion(z):
            return (-sum(t['y']==0 for pp in robust[z['idx']] for t in pp),changed(z))
        selected[m]=min(cross[m],key=criterion);axis_status[m]='single_pass'
    else:
        selected[m]=r
        if sum(r['j'].get('mask',(1,1)))==1:axis_status[m]='single_direct'
        elif m not in need:axis_status[m]='joint_untested'
        elif all(z['y']!=0 for z in trials if z['m']==m):axis_status[m]='joint_required'
        else:axis_status[m]='joint_tail_only'
 for m in good:selected[m]=base[m]
 sent=stratified(pool,np.random.default_rng(300077))[:24]
 existing=[base[m] for m in sent if m in base]
 sentinels=existing+run('sentinel',[job(m,purpose='fixed') for m in sent if m not in base])
 sentinels.sort(key=lambda r:sent.index(r['m']))
 sentinfo=[];prev=get_actor(k-1000)[0] if k else None
 for r in sentinels:
    v=dict(m=r['m'],idx=r['idx'],y=r['y'],T=r['T'])
    if prev is not None:
        with torch.no_grad():
            Z=torch.zeros(96,1126);Z[:r['T']]=torch.from_numpy(r['x'])
            a=torch.cat([prev(z).tanh() for z in Z.split(48)])[:r['T']].numpy()[:,0];b=r['p'][:,0]
        v.update(flip=int((a*b<0).sum()),sat=int((abs(b)>=.99).sum()),prev_sat=int((abs(a)>=.99).sum()),
                 p95=float(np.quantile(abs(a-b),.95)),delta=abs(a-b).tolist())
    sentinfo.append(v)
 if not k and not any(r.get('tail',0) and r['begin'] in starts(r) for r in selected.values()):
    search(max(0,600-sim.count-48),True)
    for m,v in sol.items():
        selected[m]=min(v,key=quality);axis_status[m]='joint_untested'
 # Count true attempts. At startup unused calibration slots can fund additional noise repeats.
 gg=inspect(k,sim,selected,base,mem,run,keyof,windowhash,min(48,600-sim.count))
 assert ledger["direction"]<=48
 remain=600-sim.count
 active=[selected[m] for m in priority if not robust[selected[m]['idx']]]
 active+= [selected[m] for m in stratified(good,rng)]
 stress(active[:remain//2])
 rest=(600-sim.count)//2
 if rest:
    more=[];avoid={(m,t,a) for m,t,a,_ in roots}
    for i in range(rest):
        choices=[m for m in ids if base[m]['T']>3]
        if not choices:break
        m=int(rng.choice(choices));t=int(rng.integers(base[m]['T']-3))
        if (m,t,i%2) not in avoid:more.append((m,t,i%2));avoid.add((m,t,i%2))
    out=run('paired',[j for m,t,a in more for j in intervention(base[m],t,a)])
    for i,(m,t,a) in enumerate(more):
        item=paired(base[m],out[i*2],out[i*2+1],t,a,k,'uniform_extra')
        if item is not None:pairs.append(item)
 samples=[];blocked=0;used=set()
 for m,r in selected.items():
    src=r['j']['src']
    if 'bias' in r['j']:src='offset'
    if m in fail:assert r['tail']>=1 and r['begin']<r['end'] and r['y']==0
    mask=r['j'].get('mask',(1,1))
    # Original supported point labels include autonomous states, with intervention roots first.
    sample=label(r,mask,groups[m],k,src,robust[r['idx']],r['idx'])
    sample.update(first=r.get('begin',0),windows=[],axis_status=axis_status.get(m,'autonomous'))
    options=[(r,r.get('begin',0))]+[(b,b['j']['root']+b['j']['force']) for pp in robust[r['idx']] for b in pp if b['y']==0]
    for b,lo in options:
        forced='probe' in b['j']
        for t in starts(b):
            if t<lo or (not forced and m in fail and t>r['end']):continue
            w=windowhash(b,t)
            if w in used:continue
            used.add(w)
            if any((w,ax) in gg['bad'] for ax in range(2) if mask[ax]):blocked+=1;continue
            sample['windows'].append(dict(idx=b['idx'],t=t,hash=w,forced_prefix=forced,teacher=bool(m in fail and (t>r['begin'] or forced)),
                     offset=len(sample['windows']),handoff=r.get('end',0),tail=r.get('tail',r['T'])))
    sample['windows'].sort(key=lambda v:(not(v['t']==r.get('begin',0) and not v['forced_prefix']),
                            abs(v['t']-v['handoff']) if m in fail else v['t']))
    samples.append(sample)
 ce=[]
 for i,b in enumerate(base.values()):
    ww=windows(b,k,rng)
    if ww:ce.append((b['m'],-i-1,ww))
 assert sim.count==len(history)==sum(ledger.values())<=600 and all(m in pool for m in ids)
 for v in rec:
    z=selected.get(v['m'])
    if z:v.update(teaching=z['idx'],start=z.get('begin'),end=z.get('end'),tail=z.get('tail'),axis=axis_status.get(z['m']))
 # All real trajectories, including rejected trials. No simulator states from direction probes are used as labels.
 packed=dict(k=k,run=RUN,actor=d,request=request,records=rec,due=due,teachers=teachers,pairs=pairs,teach=samples,rank=rank,ce=ce,gate=gg)
 atom(J/f'packet/raw_{k}.pt',history);atom(dst,packed)
 meta=dict(k=k,run=RUN,actor=d,sha=sha(dst),raw_sha=sha(J/f'packet/raw_{k}.pt'),cost=sim.count,frames=sim.frames,slots=sim.calls,
     seconds=time.time()-start,ledger=dict(ledger),cost_s=times,version_loads=1+loads+int(k>0),center=len(good),records=rec,
     due=due,teachers=teachers,events=events,sentinel=sentinfo,gate=gg,blocked=blocked,
     rank=Counter(b['side'] for b in rank),pairs=len(pairs),valid3=sum(int(b['ok'][1]) for b in pairs),
     roots=[{key:p[key] for key in ('m','ax','tag','id','content','t','error','speed','y')} for p in pairs],
     teach=[dict(m=u['m'],group=u['group'],src=u['source'],axis=u['mask'].tolist(),match=u['matched'],
              n=len(u['x']),pairs=len(u['pairs']),windows=len(u['windows'])) for u in samples],
     outcomes=[dict(m=r['m'],idx=r['idx'],steps=r['T'],y=r['y'],source=r['j']['src'],cat=r['category'],
           purpose=r['j'].get('purpose'),mask=r['j'].get('mask'),begin=r.get('begin'),end=r.get('end'),tail=r.get('tail'),
           root=r['j'].get('root'),prefix=r.get('pre'),interval=r['j'].get('interval')) for r in history])
 atom(dst.with_suffix('.json'),meta,True);status('sample',k,'ready',cost=sim.count)
 print('PACKET',k,ledger,len(pairs),len(rank),len(samples),len(good),time.time()-start)
 print('gate',gg['gate'],gg['noise'],'blocked',blocked)
 if not k:
    assert gg['noise'] is not None and any(v.get('significant') and not v['axis'] for v in gg['rows'])
    assert any(u['group']=='N' and u['windows'] for u in samples) and meta['valid3']
if __name__=='__main__':
    k=int(sys.argv[1])
    q=load(J/'request.pt') if k else dict(mem=empty(),k=0,actor=get_actor(0)[1])
    build(k,q)
