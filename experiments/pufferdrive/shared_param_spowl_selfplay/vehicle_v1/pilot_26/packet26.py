"""Round k uses exactly the frozen P26B actor. Train-side WOMD only."""
from rankdata26 import *
from itertools import zip_longest
from core09 import mu
def cycle(groups):
 return [m for col in zip_longest(*groups) for m in col if m is not None]
def feedback(m,v,mask):
 return sample(m,0,90,'feedback',np.asarray(mask,'f')[:,None]*np.asarray(v,'f'))
def brief(r):
 return dict(**ident(r['m']),T=r['T'],y=r['y'],trace=r['hash'],changed=int((abs(r['pi']-r['a']).max(1)>1.e-6).sum()),
    mean_delta=abs(r['pi']-r['a']).mean(0).tolist())
def distinct(a,b):
 return min(a['T'],b['T'])>0 and (a['T']!=b['T'] or not np.array_equal(a['a'],b['a']))
def explore(k,ids,h,version):
 g=rng(k,0,101);past=h['hist'];perm=g.permutation(ids).tolist()
 seen=[m for m in perm if m in past and past[m]['y']]
 back=[m for m in seen if 'first' in past[m]]
 new=[m for m in seen if 'first' not in past[m]]
 order=lambda ms:sorted(ms,key=lambda m:past[m]['seen'])
 expired=[m for m,d in h['hold'].items() if d==k and m in ids]
 uniform=perm[:64]
 chunks=[uniform]
 rem=set(uniform)
 for group in [order(back),order(new)]:
    sub=[m for m in group if m not in rem][:32]
    rem.update(sub);chunks.append(sub)
 chunks.append([m for m in perm if m not in rem][:128-len(rem)])
 selected=sum(chunks,[]);assert len(selected)==len(set(selected))==128
 auto={r['m']:r for r in drive([sample(m) for m in selected])}
 raw=np.concatenate([r['mu'] for r in auto.values()])
 med=np.median(abs(raw),axis=0)
 scale=np.clip(med/[22.86,.0625],[.05,.25],1.)
 dirs=np.array([np.asarray(v)*sign*scale for v in ((3,.0475),(6,-.095),(6,.095),(12,-.19)) for sign in (1,-1)],'f')
 buckets=[[m for m in group if auto[m]['y']] for group in chunks]
 fail=cycle(buckets[(k//1000)%3:3]+buckets[:(k//1000)%3]+buckets[3:])[:16]
 # Deferred maps reenter only after a new, verified trial. No dependence on follow-up outcomes.
 extra=[m for m in expired if m not in auto]
 auto.update({r['m']:r for r in drive([sample(m) for m in extra])})
 due=[m for m in expired if auto[m]['y'] and m not in fail]
 jobs=[feedback(m,v,np.ones(90)) for m in fail+due for v in dirs]
 branches=drive(jobs);dirs_log=[];found={}
 for i,r in enumerate(branches):
    j=i%8;m=r['m'];d=brief(r);dirs_log.append(dict(**d,dir=j,expiry=m in due))
    if yes(r) and d['changed']:
        found.setdefault(m,[]).append((float(np.linalg.norm(dirs[j]/(scale*[6,.095]))),j,r))
 choices={m:min(opts,key=lambda z:z[:2]) for m,opts in found.items()}
 exams=[];specs={};t=np.arange(90)
 for m in [a for a in fail if a in choices][:8]+[a for a in due if a in choices]:
    _,i,r=choices[m];T=r['T'];cuts=[T*j//4 for j in range(5)]
    seg=np.searchsorted(cuts[1:4],t,side='right')
    opts=[('delete'+str(j),(seg!=j)*1.) for j in range(4)]+[('release'+str(j),(t<cuts[j])*1.) for j in (1,2,3)]+[('half',np.full(90,.5)),('switch',(t>=auto[m]['T']//2)*1.)]
    seen={np.ones(90).tobytes(),np.zeros(90).tobytes()};tests={}
    for name,mask in opts:
        if mask.tobytes() in seen:continue
        seen.add(mask.tobytes());exams.append(feedback(m,dirs[i],mask));tests[name]=mask
    specs[m]=(cuts,tests)
 results=iter(drive(exams));candidates={};proof={};verify=[];cost=0
 for m,(cuts,tests) in specs.items():
    _,i,r=choices[m];variants={};delw=np.ones(4);trace={r['hash']}
    if m not in due:cost+=len(tests)
    for name,mask in tests.items():
        alt=next(results);assert alt['m']==m
        verify.append(dict(**brief(alt),name=name,duplicate=alt['hash'] in trace,expiry=m in due))
        if name.startswith('delete') and not yes(alt):delw[int(name[-1])]=2
        if yes(alt) and alt['hash'] not in trace:
            variants[name]=alt
        trace.add(alt['hash'])
    # A deduplicated mask still proves release success (delete3 == release3).
    for j in (1,2,3):
        if not 0<cuts[j]<r['T']:continue
        mask=(t<cuts[j])*1.
        cached=next((alt for n,alt in variants.items() if n in tests and np.array_equal(tests[n],mask)),None)
        if cached is not None:variants['release'+str(j)]=cached
    name=next((n for n in ['release1','release2','release3'] if n in variants),'full')
    chosen=variants.get(name,r)
    if 'switch' in variants:
        j=auto[m]['T']//2;sw=variants['switch']
        assert j<sw['T'] and np.array_equal(sw['x'][:j+1],auto[m]['x'][:j+1]) and np.array_equal(sw['a'][:j],auto[m]['a'][:j])
    help_n=cuts[int(name[-1])] if name!='full' else r['T']
    old=m in past and 'first' in past[m]
    label=str(int(old))+'_'+('short' if help_n<=30 else 'long')
    if m not in h['assigned']:
        pos=h['strata'][label];block=pos//4
        pick=int(rng(block,int(old),103,int(help_n>30)).integers(1 if block==0 else 0,4))
        delayed=pos%4==pick
        h['strata'][label]+=1
        h['assigned'][m]=dict(k=k,old=old,label=label,position=pos,delayed=delayed)
        if delayed:h['hold'][m]=k+10000
    proof[m]=dict(full=r,variants=variants,chosen=name,cuts=cuts,weights=delw,dir=i,help=help_n,old=old,assigned=h['assigned'][m])
    if h['hold'].get(m,0)<=k:candidates[m]=proof[m]
 main=128+8*len(fail)+cost;assert main<=328
 info=dict(version=version,chunks=chunks,fail=fail,med=med.tolist(),directions=dirs.tolist(),sat=(abs(np.tanh(raw))>=.999).mean(0).tolist(),
   auto=[brief(r) for r in auto.values()],trials=dirs_log,tests=verify,solved=[m for m in fail if m in found],supply=list(candidates),
   selected=[dict(m=m,name=p['chosen'],weights=p['weights'].tolist(),duration=p['help'],**p['assigned']) for m,p in proof.items()],
   runs=main,frames=sum(r['T'] for r in [*auto.values(),*branches])+sum(r['T'] for r in verify),expiry_extra=len(extra)+8*len(due)+len(exams)-cost)
 return auto,proof,candidates,info
def timeline(k,candidates):
 groups=[[m for m,p in candidates.items() if p['old']==g] for g in (False,True)]
 order=cycle(groups[::1 if k%2000==0 else -1]);slots=list(ticks(k))
 n=min(len(slots),16*len(order))
 return {slots[int(i)]:order[j%len(order)] for j,i in enumerate(np.linspace(0,len(slots)-1,n).round())}
def packet(k):
 start=time.monotonic();st=online(k);d=digest(st);dest=root/'packets';p=dest/f'{k}.pt'
 if p.exists():
    assert get(p)['sha']==d and rd(dest/f'{k}.json')['version']==d
    print('PACKET_REUSE',k);return
 legal,watch=roster();init(st)
 prev=get(dest/f'{k-1000}.pt') if k else {}
 h=prev.get('memory',dict(hist={},hold={},assigned={},strata=Counter()))
 blocked={m for m,v in h['hold'].items() if v>=k}
 rankprev=dict(hist={m:z for m,z in h['hist'].items() if m not in blocked},pairs=[r for r in prev.get('pairs',[]) if r['m'] not in blocked])
 q=Cycle(ARM,p,k,rankprev,d);q.pool=sorted(legal-blocked);q.finish()
 assert set(q.base)<=legal-blocked
 print('RANK',k,len(q.pairs),dict(q.stats))
 if not k:
    ref=drive([sample(m) for m in sorted(watch)])
    save(dest/'watch.pt',{r['m']:r for r in ref})
    write(root/'proof/watch.json',dict(k=0,version=d,rows=list(map(brief,ref))))
 auto,proof,candidates,info=explore(k,sorted(legal-set(q.base)-{m for m,v in h['hold'].items() if v>k}),h,d)
 scheduled=timeline(k,candidates)
 assert all(m in legal and h['hold'].get(m,0)<=k for m in scheduled.values())
 memory=h['hist'];records={}
 for m,r in {**q.base,**auto}.items():
    if h['hold'].get(m,0)>k:continue
    z=memory.setdefault(m,dict(streak=0,switches=0))
    z['switches']+=int('y' in z and (z['y']==0)!=yes(r))
    z.update(seen=k,y=r['y'],streak=z['streak']+1 if yes(r) else 0)
    if not yes(r):
        if 'first' in z:z['lost']=k
        continue
    z.setdefault('first',k);z.update(tape=r['a'],last=k)
    if z['streak']>=2:z.setdefault('stable',k)
    records[m]={a:r[a] for a in ['m','T','x','a','hash','y']}
 save(dest/f'{k}.auto.pt',records)
 save(dest/f'{k}.solutions.pt',proof)
 write(dest/f'{k}.rank.json',dict(trace=q.trace,clean=q.ceproof,assisted=q.assist))
 rinfo=dict(k=k,ce=sum(map(len,q.ce)),**dict(q.stats),pairs=[{a:b for a,b in r.items() if not isinstance(b,np.ndarray)} for r in q.pairs])
 info.update(k=k,rank=rinfo,schedule=scheduled,seconds=time.monotonic()-start,K=len(records),history=len(memory),held=sum(v>k for v in h['hold'].values()),source=modules())
 write(dest/f'{k}.json',info)
 save(p,dict(k=k,run=RUN,sha=d,pairs=q.pairs,ce=q.ce,memory=h,schedule=scheduled,info=info))
 print('PACKET',k,len(q.pairs),len(candidates),len(records),len(scheduled),info['seconds'])
if __name__=='__main__':packet(int(sys.argv[1]))
