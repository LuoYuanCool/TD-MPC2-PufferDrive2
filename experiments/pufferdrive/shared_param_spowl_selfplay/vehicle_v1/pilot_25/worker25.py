"""Sample a single, already successful path per map. Every target is on that same path."""
from sim25 import *
def history():
    return {int(v['map_id']):dict(file='cache/history/'+v['k']+'.pt',k=int(v['k']),group=v['layer']) for v in rows(HOME/'history/index.csv')}
def records(index,ids):
    by=defaultdict(list)
    for m in ids:by[index[m]['file']].append(m)
    result={}
    for p,ms in by.items():
        pack=get(p)
        for m in ms:
            r=pack[m];verifytraj(r);assert r['m']==m
            result[m]=r
    return result

import shutil
base=Path('fast/pairs')
class BaseF(Cycle):
 def run(self,jobs):
    assert all(j['m'] in allowed for j in jobs)
    return super().run(jobs)

def rank_memory(h,k):
 prev=records(h['idx'],h['recent'])
 score={}
 for m,v in prev.items():
    with torch.inference_mode():
        act=s.pi(s.encode(v['x']),s.m).numpy()
    score[m]=[float(np.sort(abs(act-v['a']).mean(1))[-4:].mean()),len(act)]
 ids=sorted(score)
 if ids:
    a=np.asarray([score[m] for m in ids])
    rank=lambda x:((x[:,None]>x).sum(1)+.5*(1+(x[:,None]==x).sum(1)))/len(x)
    val=rank(a[:,0])+rank(a[:,1])
    for m,q in zip(ids,val):score[m].append(float(q*.5))
 pools={n:sorted(ids,key=lambda m:-score[m][j])[:16] for j,n in enumerate(['D','T','joint'])}
 pools['random']=rng(k,0,1).permutation(ids).tolist()[:16]
 due=h['due'].pop(k,[])
 seen=h['seen'];q=h['queue']
 old=sorted(h['idx'],key=lambda m:(seen.get(m,0),m))
 pending=sorted(q,key=lambda m:(m not in h['help'], -q[m],seen.get(m,0),m))
 ls=[]
 for n,o in [(16,pools['joint']),(8,list(dict.fromkeys(due))),(8,pending),(8,old)]:
    ls.extend([m for m in o if m not in ls][:n])
 ls.extend([m for m in old if m not in ls][:40-len(ls)])
 plan=dict(score=score,shadow=pools,retest=ls,rotate=old,order=rng(k,0,2).permutation(sorted(allowed)).tolist())
 dest=base/f'{k}.priority.json'
 if dest.exists():assert rd(dest)==json.loads(json.dumps(plan))
 else:write(dest,plan)
 return plan

def setup(k,v):
 if k==100000:
    pre=get(HOME/'history/archive99.pt')['hist']
    idx=history()
    h=dict(idx=idx,repeat={m:t for m,t in idx.items() if pre[m]['streak']>=2},help={},failure={},last={m:t['y'] for m,t in pre.items() if m in allowed},seen={m:t['seen'] for m,t in pre.items() if m in allowed},recent=[],due={},switch={m:t['switches'] for m,t in pre.items() if m in allowed},queue={m:100000 for m in idx if pre[m]['y']},attempt={},stall={},cool={},uses={},entry={})
    priority=rank_memory(h,k)
    p=get(HOME/'history/100000.pt')
    for n in ['mem','hist']:p[n]={m:t for m,t in p[n].items() if m in allowed}
    p.update(guards=[],ehist={})
    for e in ['.json','.trace.json','.ce.json','.success.pt']:shutil.copyfile(HOME/f'history/100000{e}',base/f'100000{e}')
    auto={r['m']:r for r in rd(base/'100000.trace.json') if r['how']=='auto'}
    for m,r in get(base/'100000.success.pt').items():
        assert eq(auto[m],r);auto[m]=r
 else:
    prev=get(base/f'{k-1000}.pt');h=prev.pop('memory25')
    priority=rank_memory(h,k)
    path=base/f'{k}.base.pt'
    c=BaseF(ARM,path,k,prev,v)
    c.out=base;c.pool=sorted(allowed);c.finish()
    p=get(path);auto=c.base
 assert p['sha']==v and set(auto)<=allowed and set(p['mem'])<=allowed and set(p['hist'])<=allowed
 assert all(r['m'] in allowed for r in rd(base/f'{k}.trace.json')) and all(x[0] in allowed for g in p['ce'] for x in g) and all(r['m'] in allowed and r['verified'] for r in p['pairs'])
 return p,auto,h,priority

def candidate(m,i):
 rg=rng(k,m,3,i);dist,ang=angle(m)
 if i==0:return sample(m,0,3,'near',.18*np.array([math.cos(ang*.01745),math.sin(ang*.01745)],'f'))
 if i==1:return sample(m,0,3,'wide',rg.uniform(-1,1,2).astype('f'))
 if i==2:return sample(m,0,8,'explore',rg.uniform(-1,1,2).astype('f'))
 if i==3:return sample(m,0,min(55,8+int(dist*.65)),'explore',np.array([.85,np.clip(ang/35,-1,1)],'f'))
 return dict(sample(m,3 if i==6 else 0,12,'dynamic',np.zeros(2,'f')),kind=i-4)
def trace(r):
 return dict(**ident(r['m']),t=r['t'],L=r['L'],T=r['T'],y=r['y'],kind=r['how'],trace=r['hash'])
class Queries:
 def __init__(self,n,auto):
    self.limit=n;self.log=[];self.cache={};self.hits=0;self.auto=auto;self.forks=[]
 def left(self):return self.limit-len(self.log)
 def run(self,jobs,task):
    before=time.monotonic();todo={};ks=[]
    for j in jobs:
        assert j['m'] in allowed
        key=(j['m'],j['how'],j.get('kind'),j['t'],j['L'],None if j['action'] is None else hasher(j['action']))
        if key not in self.cache:todo[key]=j
        ks.append(key)
    assert len(todo)<=self.left()
    self.hits+=len(jobs)-len(todo)
    out=drive(list(todo.values()));seconds=time.monotonic()-before
    for (key,j),r in zip(todo.items(),out):
        self.cache[key]=r
        if j['how']=='auto':
            if r['m'] in self.auto:assert eq(r,self.auto[r['m']])
            self.auto[r['m']]=r
        self.log.append(dict(**trace(r),task=task,template=j.get('kind'),changes=changes(r),seconds=seconds/len(todo)))
        self.forks.append(r)
    return [self.cache[i] for i in ks]
 def test(self,ids,task):
    js=[sample(m) for m in ids if m not in self.auto or 'x' not in self.auto[m]]
    self.hits+=len(ids)-len(js)
    return self.run(js,task)
def verify_choices(z,winners,limit,task):
 js=[full(r['m'],r['a'][r['t']:r['t']+r['L']],'mix',r['t']) for r in winners[:limit]]
 for r,t in zip(winners,z.run(js,task+'-mix')):
    same(r,t,r['t']);r['robust']=yes(t)
def choose(opts,m):
 best=min(opts,key=lambda r:(not r.get('robust',False),changes(r),r['i']))
 return dict(best,version=k,weight=1. if best.get('robust') else .25)
def explore(z,h,pr,n):
 start=z.left();left=lambda:n-(start-z.left())
 order=pr['order']
 fresh=[m for m in order if m not in h['idx'] and m in z.auto and not yes(z.auto[m])]
 fresh.sort(key=lambda m:(m in h['help'],h['attempt'].get(m,0)))
 if len(fresh)<n//8:
    ids=[m for m in order if m not in h['idx'] and m not in z.auto][:min(n//8,n)]
    z.test(ids,'explore-screen')
    fresh.extend(m for m in ids if not yes(z.auto[m]))
 ids=fresh[:(left()+7)//8]
 js=[(m,i) for m in ids for i in range(8)][:left()]
 # Reserve perturbation checks inside the same exploration quota.
 if left()>=16:js=js[:max(8,left()-4)]
 rr=z.run([candidate(m,i) for m,i in js],'explore')
 wins=[dict(r,i=i,source='conditional') for (m,i),r in zip(js,rr) if yes(r) and changes(r)]
 for m in ids:h['attempt'][m]=k
 verify_choices(z,wins,left(),'explore')
 return {m:choose([t for t in wins if t['m']==m],m) for m in sorted({r['m'] for r in wins})}
def locate(b,old):
 n=min(b['T'],old['T']);x=b['a'][:n];y=old['a'][:n]
 conflict=(abs(x-y).max(1)>.05)
 t=np.flatnonzero((x*y<-.4).any(1)| (conflict & np.r_[conflict[1:],False]))
 return max(0,(int(t[0]) if len(t) else n-1)-2)
def rescue(z,h,pr,skip):
 def order(m):return (h['attempt'].get(m,0)>k-6000,h['attempt'].get(m,0),h['queue'].get(m,k),m)
 cand=sorted([m for m in set(h['queue'])|set(z.auto) if (m in h['idx'] or m in h['help']) and m not in skip and (m not in z.auto or not yes(z.auto[m])) and h['cool'].get(m,0)<=k],key=order)
 ids=cand[:min(8,z.left()//2)]
 old=records({**h['idx'],**h['help']},ids)
 z.test(ids,'recover-screen')
 ids=[m for m in ids if not yes(z.auto[m])]
 tasks={};detail=[];work={};opts=defaultdict(list)
 for m in ids:
    b=z.auto[m];o=old[m];a=o['a'];q=locate(b,o)
    prev=h['help'].get(m,{});end=min(len(a),prev.get('end',len(a)))
    if end<=q:end=len(a)
    tape=a[q:end]
    t=prev.get('iter',0)
    # One student-state intervention, a known successful prefix boundary, then earlier releases.
    ls=[full(m,tape,'deviation',q),full(m,a[:end],'prefix')]
    short=[1,3,6,12]
    tail=[tape[:-1],a[max(0,q-1):end],np.clip(tape*.9,-1,1),a[q+1:end]]
    if len(tail[t%4]):ls.append(full(m,tail[t%4],'deviation',q))
    ls.extend(full(m,a[:end-j],'prefix') for j in short[t%4:]+short[:t%4] if j<end)
    tasks[m]=ls;work[m]=dict(m=m,entry=q,last=end,wait=(k-h['queue'].get(m,k))//1000,gap=(k-h['attempt'].get(m,94000))//1000,tests=[])
    h['attempt'][m]=k
 for j in range(7):
    orderids=sorted(ids,key=lambda m:(not opts[m],order(m)))
    todo=[];meta=[]
    for m in orderids:
        log=work[m]['tests']
        if len(log)>=6 or len(todo)>=z.left():continue
        unchecked=next((r for r in opts[m] if 'robust' not in r),None)
        if unchecked is not None:
            t=unchecked['t'];job=full(m,unchecked['a'][t:t+unchecked['L']],'mix',t)
        elif tasks[m]:job=tasks[m].pop(0)
        else:continue
        meta.append((m,unchecked));todo.append(job)
    if not todo:break
    rr=z.run(todo,'recover')
    for r,(m,check) in zip(rr,meta):
        log=work[m]['tests'];log.append((r['how'],r['t'],r['L'],r['y']))
        if r['t']>0:same(z.auto[m],r,r['t'])
        if check is not None:check['robust']=yes(r)
        elif yes(r) and changes(r):opts[m].append(dict(r,i=j,source='deviation' if r['t'] else 'handoff'))
 labels={}
 for m in ids:
    log=work[m];oldhelp=h['help'].get(m,{})
    if opts[m]:
        r=labels[m]=choose(opts[m],m)
        log.update(chosen=r['source'],change=changes(r),mix=r.get('robust'),end=min(r['T'],r['t']+r['L']))
    progress=m in labels and (log['change']<oldhelp.get('changes',log['last']) or (log['mix'] and not oldhelp.get('robust')))
    h['stall'][m]=0 if progress else h['stall'].get(m,0)+1
    if h['stall'][m]>=2:h['cool'][m]=k+4000;h['stall'][m]=0
    log['cool']=h['cool'].get(m,0);detail.append(log)
 return labels,detail

def positions(r,n,j):
 m=r['m'];a=r['a'];T=len(a);rg=rng(k,m,11,j)
 turn=int(np.argmax(abs(a[:,1])))
 flip=int(np.argmax(abs(np.diff(a,axis=0)).sum(1)))+1 if T>1 else 0
 half=[int(rg.choice(q)) for q in np.array_split(np.arange(T),min(T,n//2))]
 t=r['t'];end=t+r['L']
 middle=[t,flip,min(T-1,end-1),min(T-1,end)] if r['L'] else [flip,turn]
 ids=list(dict.fromkeys((middle if n==4 or r['L'] else [])+half+rg.permutation(T).tolist()))[:n]
 valid=len(ids);ids+=[ids[-1]]*(n-valid)
 return ids,valid
def make_batches(h,auto,chosen,k,pr):
 idx=h['idx'];live={m for m,r in auto.items() if yes(r)}
 A={};K={};prevnow={m for m in idx if h['last'].get(m)==0 and m not in chosen}
 for m in prevnow:
    e=idx[m];A[m]=e['source'] if e['k']==k else 'historical'
    K[m]=e['k']==k and e['source'] in ('first','regained')
 for m,r in chosen.items():A[m]=r['source'];K[m]=True
 new=[m for m in chosen if m not in idx]
 rec=[m for m in chosen if m in idx]
 q=pr['order'];idxq={m:i for i,m in enumerate(q)}
 categories=[list(h['repeat'].keys() & prevnow),[m for m in prevnow if m not in h['repeat'] and idx[m]['k']>=k-3000],[m for m in live if h['switch'].get(m,0)>0]]
 viable=sorted(prevnow)
 def validcat(m):return m in prevnow and idx[m]['k']==h['repeat'].get(m,{}).get('k')
 categories[0]=[m for m in categories[0] if validcat(m)]
 buckets=[sorted([m for m in prevnow if idx[m]['k']>=k-2000 and not validcat(m)]),sorted([m for m in prevnow if h['switch'].get(m,0)>0]),sorted(categories[0])]
 times=list(ticks(k));plan=[[] for _ in times];roles=[];anchor=[];shadow=[]
 for quarter in range(4):
    js=[j for j,t in enumerate(times) if (t-k-1)//250==quarter]
    used=set()
    for a,ls in enumerate([new,rec]):
        for i,m in enumerate(sorted(ls,key=idxq.get)[:len(js)]):
            j=js[int((i+(.25 if not a else .75))*len(js)/len(ls))%len(js)]
            if len(plan[j])>=2:j=next(j for j in js if len(plan[j])<2)
            plan[j].append(m);used.add(m)
    def key(m):return (h['uses'].get(m,0)//4+(k-idx[m]['k'])//5000, (idxq[m]+quarter*181)%len(q))
    pools=[sorted(u,key=key) for u in buckets]+[sorted(viable,key=key)]
    for j in js:
        while len(plan[j])<8:
            i=max(0,len(plan[j])-2)//2
            order=[i]+[a for a in range(4) if a!=i]
            m=next(m for a in order for m in pools[a] if m not in used)
            plan[j].append(m);used.add(m)
    assert len(used)==len(js)*8
 for j,teach in enumerate(plan):
    rg=rng(k,0,20,j);taken=set(teach);g=[];use=[]
    for pool,n in zip(categories,[8,4,4]):
        a=[m for m in rg.permutation(sorted(pool)).tolist() if m not in taken][:n]
        taken.update(a);g+=a;use.append(len(a))
    fill=[m for m in rg.permutation(viable).tolist() if m not in taken]
    g+=fill[:16-len(g)];side=[m for m in fill if m not in g][:12]
    assert len(set(teach+g+side))==36
    anchor.append(g+side);roles.append(use)
 allids=set(sum(plan+anchor,[]))
 data=records(idx,allids-set(chosen));data.update(chosen)
 logs=[];batches=[]
 for j,(t,ls,g) in enumerate(zip(times,plan,anchor)):
    x=[];y=[];mask=[];markers=[]
    for i,m in enumerate(ls+g):
        r=data[m];verifytraj(r)
        assert m in allowed and r['m']==m and r['hash']==hasher(r['x'],r['a'])
        n=8 if i<8 else 4;ids,l=positions(r,n,j)
        x.append(r['x'][ids]);y.append(r['a'][ids]);mask.extend([1]*l+[0]*(n-l))
        if i<8:
            markers.append(dict(**ident(m),origin=A[m],role='N' if K[m] else 'K',weight=r.get('weight',1.),version=k if m in chosen else idx[m]['k'],t=r['t'],end=min(r['t']+r['L'],r['T']),times=ids[:l],T=r['T'],trace=r['hash'],assist=int(m in chosen)))
            h['uses'][m]=h['uses'].get(m,0)+1
    batches.append(dict(x=torch.from_numpy(np.concatenate(x)),y=torch.from_numpy(np.concatenate(y)),mask=torch.tensor(mask).bool(),items=markers,watch=g))
    logs.append(dict(step=t,quarter=(t-k-1)//250,items=markers,anchors=g[:16],reserve=g[16:],matched=roles[j]))
 path=base/f'{k}.seq.pt';save(path,dict(plan=plan,batches=batches,k=k))
 write(base/f'{k}.schedule.json',logs)
 return set(sum(plan,[])),sha(path)
def main():
 global k,allowed
 l=lock('worker');begin=time.monotonic()
 assert 100000<=k<140000 and k%1000==0
 st=get(HOME/'evidence/parent_policy.pt') if k==100000 else get(f'fast/online/{k}.pt')['model']
 v=digest(st);init(st);allowed=set(scope()['train'])
 marker=base/f'{k}.done.json'
 if marker.exists():assert rd(marker)['version']==v;return
 assert k>100000 or WORK=='P25A'
 p,auto,h,pr=setup(k,v)
 n=min(144,max(0,696-p['info']['runs']))
 ret,exp,rec=[a*n//144 for a in (40,56,48)]
 diff=n-ret-exp-rec;ret+=int(diff>0);exp+=int(diff>1)
 z=Queries(n,auto)
 todo=pr['retest'][:ret];z.test([m for m in todo if m not in auto],'retest')
 z.hits+=sum(m in auto and m not in {a['map_id'] for a in z.log} for m in todo)
 ids=[m for m in pr['rotate'] if m not in auto][:ret-len(z.log)]
 z.test(ids,'rotate')
 new=explore(z,h,pr,exp)
 fix,notes=rescue(z,h,pr,new)
 extra=[m for m in pr['rotate'] if m not in auto][:z.left()]
 z.test(extra,'backfill')
 chosen={**new,**fix};live={m:r for m,r in auto.items() if yes(r)}
 for m,r in auto.items():
    old=h['last'].get(m);h['seen'][m]=k
    h['switch'][m]=h['switch'].get(m,0)+int(old is not None and (old==0)!=yes(r))
    if yes(r):
        source='first' if m not in h['idx'] else 'regained' if old!=0 else 'stable'
        d=dict(file=str(base/f'{k}.success25.pt'),k=k,source=source,group=source)
        h['idx'][m]=d
        if old==0:h['repeat'][m]=d
        h['queue'].pop(m,None);h['help'].pop(m,None)
    else:
        h['failure'][m]=dict(k=k,y=r['y'],trace=r['hash'],full='x' in r)
        if m in h['idx'] or m in chosen:h['queue'].setdefault(m,k)
    h['last'][m]=r['y']
 for m,r in chosen.items():
    assert not yes(auto[m]) and yes(r)
    h['help'][m]=dict(file=str(base/f'{k}.assist.pt'),k=k,end=min(r['T'],r['t']+r['L']),changes=changes(r),robust=r.get('robust',False),iter=h['help'].get(m,{}).get('iter',0)+1)
    h['queue'][m]=k
 save(base/f'{k}.success25.pt',live)
 save(base/f'{k}.fail.pt',{m:r for m,r in auto.items() if not yes(r)})
 save(base/f'{k}.assist.pt',chosen)
 save(base/f'{k}.queries.pt',z.forks)
 taught,bhash=make_batches(h,auto,chosen,k,pr)
 h['recent']=sorted(taught&set(live))
 for delta in [5000,10000]:h['due'].setdefault(k+delta,[]).extend(sorted(taught))
 save(base/f'{k}.pt',dict(p,memory25=h,version25=v))
 write(base/f'{k}.monitor.json',dict(version=v,k=k,auto={m:dict(y=r['y'],T=r['T'],trace=r['hash']) for m,r in auto.items()},queue=h['queue'],assist=[dict(**trace(r),source=r['source'],weight=r['weight'],changed=changes(r)) for r in chosen.values()],notes=notes,forks=z.log,taught=sorted(taught),recent=h['recent']))
 info=dict(k=k,version=v,base=p['info']['runs'],frames0=p['info']['steps'],extra=p['info']['extra'],budget=n,queries=len(z.log),hits=z.hits,frames=sum(t['T'] for t in z.log),stable=len(h['repeat']),success=len(live),new=len(new),recover=len(fix),unique=len(taught),batch_hash=bhash,seconds=time.monotonic()-begin)
 print(info);write(marker,info)
if __name__=='__main__':
 k=int(sys.argv[1]);main()
