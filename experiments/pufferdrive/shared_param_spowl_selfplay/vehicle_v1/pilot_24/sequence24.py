"""Sample a single, already successful path per map. Every target is on that same path."""
from sim24 import *
def history():
    return {int(v['map_id']):dict(file='cache/history/'+v['k']+'.pt',k=int(v['k']),group=v['layer']) for v in rows('tables/index.csv')}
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
def batches(index,live,k,num,path,probe=False):
    rg=np.random.default_rng([20261226 if probe else 20261227,k])
    allm=sorted(set(index)|set(live));assert set(allm)<=set(rd('rosters/legal.json')['train'])
    bins=[[],[],[],[]];counter=Counter()
    for m in rg.permutation(allm).tolist():
        tag=live[m]['group'] if m in live else index[m]['group']
        j=0 if tag in ['first','never','new'] else 1 if tag in ['regressed','switch','recover'] else 2 if tag=='recent' else 3
        bins[j].append(m)
    for v in bins:v.sort(key=lambda m:m not in live)
    # Choose distinct maps. In P1 use the fresh verified paths multiple times, four at most.
    quota=8 if probe else 4
    plan=[];more=[]
    for batch in range(num):
        ids=[]
        for j in [0,1,2,3]*2:
            order=[j]+[o for o in (1,2,3,0) if o!=j]
            for slot in order:
                bucket=bins[slot]
                if not bucket:continue
                if probe and batch%32==0 and slot==1:
                    bucket.sort(key=lambda m:(m not in live,counter[m]))
                m=next((n for n in bucket if n not in ids and counter[n]<quota),None)
                if m is not None:
                    ids.append(m);counter[m]+=1;bucket.remove(m)
                    if counter[m]<quota:
                        if m in live and not probe:bucket.insert(min(24,len(bucket)),m)
                        else:bucket.append(m)
                    more.append((batch,m,j,slot));break
        assert len(set(ids))==len(ids)==8
        plan.append(ids)
    trajectories=records(index,set(counter)-set(live))
    trajectories.update({m:v for m,v in live.items() if m in counter})
    extra={(i,m):(req,actual) for i,m,req,actual in more}
    batches=[];log=[];times=Counter()
    for i,ids in enumerate(plan):
        features=[]
        for m in ids:
            r=trajectories[m];verifytraj(r);T=r['T'];a=r['a'];x=r['x']
            assert r['m']==m and np.isfinite(a).all()
            first,end=r.get('interval',(0,0))
            def strat(n):
                return np.minimum(T-1,((np.arange(n)+rg.random(n))*T/n).astype(int))
            if end>first:
                section=np.arange(max(0,first-1),min(T,end+1))
                ts=np.r_[rg.choice(section,4,replace=len(section)<4),strat(4)]
            else:ts=strat(8)
            offsets=ts[:,None]+1+np.arange(12);mask=offsets<T
            target=np.zeros((8,12,2),dtype='f');target[mask]=a[offsets[mask]]
            assert np.allclose(x[ts,-2]*90,90-ts,atol=1.e-4)
            assert np.array_equal(target[mask],a[offsets[mask]]) and np.isfinite(target).all()
            features.append((x[ts],a[ts],target,mask))
            req,actual=extra[i,m];times[m]+=1
            log.append(dict(**ident(m),batch=i,step=i+1 if probe else k+1+(-k)%16+16*i,request=req,actual=actual,uses=times[m],n=T,origin=r.get('source','auto'),version=r.get('version',index.get(m,{}).get('k',k)),trace=r['hash'],interval=[first,end],positions=ts.tolist(),future=int(mask.sum())))
        batches.append(tuple(torch.from_numpy(np.concatenate(v)) for v in zip(*features)))
    s.table(path.with_suffix('.csv'),log)
    obj=dict(k=k,plan=plan,batches=batches,frames=num*64,future=sum(r['future'] for r in log),unique=len(counter),maxuse=max(counter.values()),quota=dict(Counter(r['actual'] for r in log)),empty=sum(r['request']!=r['actual'] for r in log))
    save(path,obj)
    print('BATCHES',k,{k:y for k,y in obj.items() if k not in ('batches','plan')})
    return obj
class Simulation:
    def __init__(self,key,budget,allowed):
        self.key=key;self.limit=budget;self.allowed=set(allowed);self.done={};self.runs=0;self.frames=0;self.log=[];self.hits=0
        self.dir=Path('fast')/('forks_'+key);self.dir.mkdir(exist_ok=True)
        self.sha=digest(s.m)
    def run(self,js,tag):
        req={};keys=[]
        for j in js:
            m=j['m'];assert m in self.allowed
            a=j['action'];key=(m,j['t'],j['how']=='mix',j['L'],hasher(a) if a is not None else '')
            keys.append(key)
            if key not in self.done:req[key]=j
        self.hits+=len(js)-len(req)
        if req:
            p=self.dir/f'{self.runs}.pt'
            assert self.runs+len(req)<=self.limit
            if p.exists():
                v,kk,ret=get(p);assert v==self.sha and kk==list(req)
            else:
                ret=drive(list(req.values()));save(p,(self.sha,list(req),ret))
            for key,r in zip(req,ret):
                r['changes']=changes(r);self.done[key]=r
                self.log.append(dict(**ident(r['m']),stage=tag,how=r['how'],q=r['t'],L=r['L'],changed=r['changes'],hash=r['hash'],y=r['y'],T=r['T'],file=str(p),version=self.sha))
                self.frames+=r['T'];self.runs+=1
        return [self.done[key] for key in keys]
def handover(sim,bank,failed,state,k):
    # Re-test the old frontier. Keep the result of every query, including nonmonotone ones.
    ids=list(failed);z={m:min(state.get(m,{}).get('b',bank[m]['T']),bank[m]['T']) for m in ids}
    tests={m:{0:failed[m]} for m in ids}
    for step in [0,'whole',1,3,6,12]:
        jobs=[];where=[]
        for m in ids:
            n=bank[m]['T']
            if step=='whole':
                if z[m]==n or yes(tests[m][z[m]]):continue
                z[m]=n
            j=z[m] if step=='whole' else z[m]-step
            if j<=0 or j in tests[m] or len(jobs)+sim.runs>=sim.limit:continue
            jobs.append(full(m,bank[m]['a'][:j]));where.append((m,j))
        for (m,j),r in zip(where,sim.run(jobs,'handover')):
            assert r['T']>=j and np.array_equal(r['a'][:j],bank[m]['a'][:j])
            tests[m][j]=r
    labels={};report=[]
    for m,v in tests.items():
        keys=[j for j,r in v.items() if yes(r)]
        y={j:r['y'] for j,r in v.items()}
        if keys:
            b=min(keys);a=max(j for j in v if j<b and not yes(v[j]))
            labels[m]=dict(v[b],interval=(a,b),group='recover',source='release',version=k)
            state.setdefault(m,{}).update(b=b)
        else:a=b=None
        report.append(dict(map_id=m,k=k,tests=y,a=a,b=b,prior=z[m],T=bank[m]['T']))
    return labels,report
def make_probe():
    l=lock('probe_data');f=Path('fast/probe/batches.pt')
    freeze('probe_data',['sequence24.py','sim24.py','fast/archive99.pt','tables/index.csv','search24.py'])
    if Path('evidence/probe_data.json').exists():return
    init(get('fast/parent.pt'),False);sc=scope();index=history()
    rg=np.random.default_rng(20261226)
    gs=[m for m,x in index.items() if x['group']=='regressed']
    ids=rg.permutation(gs).tolist()[:80]
    sim=Simulation('P0',650,sc['train'])
    b=sim.run([sample(m) for m in ids],'P0_auto')
    failed={r['m']:r for r in b if not yes(r)}
    teachers=records(index,failed)
    live={r['m']:dict(r,group='recent',source='current',version=100000) for r in b if yes(r)}
    assisted,diagnosis=handover(sim,teachers,failed,{},100000)
    live.update(assisted)
    # Same-map unmastered trajectories from the parent's *training* packet only.
    pre=get('fast/archive99.pt')['hist'];trace=rd('bulk/history/100000.trace.json')
    base={r['m']:r for r in trace if r['how']=='auto'}
    js=[]
    for r in trace:
        m=r['m']
        if r['how'] in ['near','wide','explore'] and not r['y'] and base[m]['y'] and 'tape' not in pre.get(m,{}) and m not in live:
            js.append(sample(m,r['t'],r['L'],r['how'],np.array(r['action'],'f')))
    for r in sim.run(js,'P0_new'):
        if yes(r):live.setdefault(r['m'],dict(r,group='new',source='conditional',version=100000))
    o=batches(index,live,100000,512,f,True)
    selected=[m for m in assisted if any(m in g for g in o['plan'])][:16]
    save('fast/probe/handover.pt',{m:assisted[m] for m in selected})
    write('tables/probe_handover.json',diagnosis)
    s.table(Path('tables/probe_forks.csv'),sim.log)
    write('evidence/probe_data.json',dict(batch=sha(f),schedule=sha(f.with_suffix('.csv')),ids=selected,sim=sim.runs,frames=sim.frames,solved=len(assisted),failed=len(failed),data=len(live),init=digest(with_plan(get('fast/parent.pt')))))
if __name__=='__main__':make_probe()
