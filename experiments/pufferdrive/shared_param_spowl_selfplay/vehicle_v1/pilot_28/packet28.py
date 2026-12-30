"""Generate training-only assistance tests and real transition pairs, keyed by immutable version."""
from sim28 import *
from collections import Counter
from collections import defaultdict
SCALE=np.array([.20,.04],'f')
def proposal(ctr,pi,wm):
 # Two real-executed probes, one follows a three-step event gradient.
 seq=np.stack([r['x'][0] for r in ctr])
 z=pi.e(torch.tensor(seq))
 a=pi.head(z).tanh().detach().requires_grad_()
 u=a;obj=0.;live=1.
 for i in range(3):
    r,e=wm['read'](z,u)
    pn,pg,pc,pb=e.softmax(-1).split(1,-1)
    obj=obj+live*(r+1.5*pg-pc-pb)
    live=live*.95*pn
    z=wm['dyn'](torch.cat([z,u],-1),1.);u=pi.head(z).tanh()
 g=torch.autograd.grad(obj.sum(),a)[0]
 return (torch.tanh(g/(g.square().mean(0).sqrt()+1e-6))*torch.tensor(SCALE)).numpy()
def make(k):
 start=time.time();d=Driver(k);gen=np.random.default_rng(281201+k)
 wm=load(J/'state/proposal.pt');assert wm['k']==k and wm['run']==RUN
 hist=load(J/f'packets/{k-1000}.hist') if k else {}
 def draw(t,n,ban=()):
    ids=sorted(set(t)-set(ban))
    return gen.permutation(ids)[:n].tolist()
 def owned(key):return [m for m,h in hist.items() if h.get(key)]
 # Revisit partly solved maps first and refresh records under the current policy.
 ids=draw(owned('pending'),12)
 ids+=draw(owned('lost'),24,ids)
 ids+=draw([m for m,h in hist.items() if not h.get('ever')],24,ids)
 ids+=draw(owned('ok'),20,ids)
 ids+=draw(pool,128-len(ids),ids)
 assert len(ids)==128 and len(set(ids))==128
 center=d.drive([free(m) for m in ids]);auto={r['m']:r for r in center}
 passed=[];lost=[];new=[];poolK=[];repairs=[];labels=[];audit=[]
 for m,r in auto.items():
    h=hist.setdefault(m,{});ok=r['y']==0
    if ok:
        h.update(ok=True,ever=True,lost=False,pending=None,streak=h.get('streak',0)+1)
        h['last']=k
        if h['streak']>=3:h['stable']=k
        r.update(group='K',begin=0,origin=k);poolK.append(r);passed.append(m)
    else:
        h.update(ok=False,lost=h.get('ever',False),streak=0)
        (lost if h['lost'] else new).append(m)
    h.update(visit=k)
 # Prefer the fresh unreachable states as well as the re-solves.
 pend=[m for m in new+lost if hist[m].get('pending')]
 chosen=draw(pend,10)
 chosen+=draw(lost,4,chosen)
 chosen+=draw(new,6,chosen)
 remain=sorted(set(new)-set(chosen))
 # Reserve room for short examples to bootstrap when the random Actor is weak.
 chosen+=sorted(remain,key=lambda m:initial(HOME/'maps',m)['initial_distance'])[:min(4,24-len(chosen))]
 chosen+=draw(new+lost,24-len(chosen),chosen)
 preview=proposal([auto[m] for m in chosen],d.pi,wm) if chosen else []
 jobs=[];types=[]
 for j,m in enumerate(chosen):
    r=auto[m];T=r['T'];t=max(0,T-int(gen.integers(5,20)))
    h=hist[m]
    for i in range(12):
        v=np.zeros((90,2),'f');b=None;w=None
        sign=1 if i%2==0 else -1
        if i<4:
            off=0 if i<2 else t
            v[off:off+12,i//2]=sign*SCALE[i//2]
        elif i<8:
            a=0 if i<6 else t
            step=int(gen.choice([3,6,12])) if i%2==0 else step
            b=np.zeros_like(v);w=np.zeros(90,'f')
            end=min(a+step,90);after=min(end+step,90)
            w[a:after]=1
            b[a:end]=[sign,sign*.23];b[end:after]=[-sign*.65,-sign*.17]
        elif i==8 and h.get('pending'):
            b,w=h['pending']
        elif i==8 and h['lost'] and h.get('prev') is not None:
            b=h['prev'];w=np.ones(len(b),'f')
        elif i<10:v[:]=[sign*.84,sign*.12]
        else:v[:12]=sign*preview[j]
        jobs.append((m,b,w,v));types.append(i)
 branches=d.drive(jobs)
 solved=defaultdict(list)
 for i,r in enumerate(branches):
    if r['y']==0 and (abs(r['p']-r['a'])>1e-6).any():
        r['how']=types[i];solved[r['m']].append(r)
 def quality(r):
    return (int(r['how']!=8 or not hist[r['m']].get('pending')),int(np.sum((abs(r['a']-r['p'])>1e-5).any(1))),float(np.mean(((r['a']-r['p'])/SCALE)**2)))
 for m in passed:hist[m]['prev']=auto[m]['a'].copy()
 # Success perturbation and actual post-error responses.
 stress=[];meta=[]
 for m in draw(passed,8):
    r=auto[m];t=int(gen.integers(max(1,r['T']-4)))
    for a in range(4):
        v=np.zeros((90,2),'f');v[t,a//2]=(.5 if a%2==0 else -.5)*SCALE[a//2]
        stress.append((m,None,None,v));meta.append((m,t,v))
 stressed=d.drive(stress);bad=[]
 for (m,t,v),r in zip(meta,stressed):
    if r['T']<t+2 or np.max(abs(r['a'][t]-r['p'][t]))<1e-6:continue
    if r['y']==0:
        r.update(group='K',begin=t+1,origin=k,stress=True);repairs.append(r)
    else:bad.append((m,t,v,r))
 # First required block. If a lower setting fails, try recovery from ITS prefix.
 target=sorted(solved,key=lambda m:(m not in pend,chosen.index(m)))[:14]
 jobs=[];part=[]
 for m in target:
    r=min(solved[m],key=quality)
    diff=(np.max(abs(r['a']-r['p']),1)>1e-6)
    t=int(np.flatnonzero(diff)[0]);end=min(t+6,r['T'])
    b=r['a'];mask=diff.astype('f')
    # Prefer the original absolute tape and residual coefficient when revalidating.
    if r['how']==8 and hist[m].get('pending'):
        b,mask=hist[m]['pending'];mask=mask.copy()
    for al in (0,.25,.5,.75,1.):
        w=mask.copy();w[t:end]*=al;jobs.append((m,b,w,None))
    part.append((m,t,end,r,b,mask))
 attempts=d.drive(jobs)
 retry=[];rr=[]
 for j,(m,t,end,ref,b,mask) in enumerate(part):
    choices=attempts[j*5:j*5+5]
    if choices[-1]['y']!=0 or choices[-1]['T']!=ref['T'] or not np.allclose(choices[-1]['a'],ref['a'],atol=2e-6):
        hist[m]['pending']=None
        audit.append(dict(m=m,unreproducible=True,ends=[a['y'] for a in choices]))
        continue
    q=next(i for i,u in enumerate(choices) if u['y']==0)
    good=choices[q];w=mask.copy();w[t:end]*=q/4
    used=(abs(good['a']-good['p']).max(1)>1e-6)
    if not used.any():continue
    t1=int(np.flatnonzero(used)[0]);grp='R' if hist[m].get('ever',False) else 'N'
    hist[m]['pending']=(b.copy(),w)
    good.update(group=grp,begin=t1,origin=k,alpha=q/4)
    labels.append(good)
    audit.append(dict(m=m,group=grp,prior=ref['how'],length=good['T'],entry=t,after=t1,frames=int(used.sum()),l1=float(abs(good['a']-good['p']).sum()),ends=[a['y'] for a in choices],alpha=q/4))
    if q and choices[q-1]['T']>end:
        # Same failed prefix, now retry at the actual deviated state.
        low=choices[q-1];ww=w.copy();ww[t:end]*=(q-1)/q
        for direction in [-1,0,1]:
            v=np.zeros((90,2),'f');v[end:end+6]=[direction*.35,(direction or 1)*.07]
            retry.append((m,b,ww,v));rr.append((grp,end,low))
 for r,(grp,t,low) in zip(d.drive(retry),rr):
    if r['y']==0 and r['T']>t and np.allclose(r['x'][t],low['x'][t],atol=2e-6):
        r.update(group=grp,begin=t,origin=k,repair=True);labels.append(r)
 # A retained success that was made fragile by a perturbation.
 rescue=[];ri=[]
 for m,t,v,r in bad[:2]:
    for i in range(4):
        off=v.copy();off[t+1:t+7,i//2]=SCALE[i//2]*(1 if i%2 else -1)
        rescue.append((m,None,None,off));ri.append((t,r))
 for r,(t,low) in zip(d.drive(rescue),ri):
    if r['y']==0 and r['T']>t+1 and np.allclose(r['x'][t+1],low['x'][t+1],atol=2e-6):
        r.update(group='R',begin=t+1,origin=k,repair=True,stress=True);labels.append(r)
 # Two siblings share the exact autonomous prefix. Nonterminal transitions only for relative dynamics.
 forks=[];steps=[]
 extra=[r for r in labels if not r.get('stress') and not r.get('repair')]
 for r in extra[:16]:
    m=r['m'];t=r['begin']
    if t<auto[m]['T']-1 and t<r['T']-1:
        b=r['a'];w=np.zeros(r['T'],'f');w[t]=1
        forks.extend([(m,b,w,None),free(m)]);steps.append(t)
 for m in draw([m for m,r in auto.items() if r['T']>=3],32-len(steps)):
    t=int(gen.integers(0,auto[m]['T']-1))
    v=np.zeros((90,2),'f');v[t]=SCALE*gen.choice([-1,1],size=2)
    forks.extend([(m,None,None,v),(m,None,None,-v)]);steps.append(t)
 forked=d.drive(forks)
 pairs=[];rank=[]
 for i,t in enumerate(steps):
    l,r=forked[2*i:2*i+2]
    assert min(l['T'],r['T'])>t and np.array_equal(l['x'][t],r['x'][t])
    if np.max(abs(l['a'][t]-r['a'][t]))<1e-6:continue
    if (l['y']==0)!=(r['y']==0):
        g,f=(l,r) if l['y']==0 else (r,l);rank.append((g['x'][t],g['a'][t],f['a'][t]))
    if min(l['T'],r['T'])<=t+1:continue
    def score(u):
        # Matched horizons, actual immediate drive reward and time-aligned goal progress.
        return float(u['q'][t,9]-.02*u['dist'][t])
    g,f=sorted([l,r],key=score,reverse=True)
    pairs.append((g['x'][t],g['a'][t],f['a'][t],g['x'][t+1],f['x'][t+1],abs(score(g)-score(f))))
 assert len(pairs)>0
 # Track unique clean actions separately from intervened experience.
 rows=[r for r in center if r['T']>=4]
 explored=[r for r in branches+forked+stressed if r['T']>=4]
 # Thin exploration stream without conditioning on its terminal outcome.
 idx=draw(range(len(explored)),96)
 train=rows+[explored[i] for i in idx]
 metric=dict(k=k,run=RUN,actor=d.sha,counts=np.bincount([r['y'] for r in center],minlength=4).tolist(),calls=d.count,
    solve=len(solved),searched=len(chosen),N_search=sum(m in new for m in chosen),N_solve=sum(m in new for m in solved),
    N=len({r['m'] for r in labels if r['group']=='N'}),R=len({r['m'] for r in labels if r['group']=='R'}),
    K=len(passed),K_recovery=len(repairs),perturbed=len(stressed),pairs=len(pairs),rank=len(rank),model_probes=len(preview)*2,
    seconds=round(time.time()-start,3),tests=audit,auto={str(m):r['y'] for m,r in auto.items()})
 assert d.count<=640
 out=dict(version=k,actor=d.sha,run=RUN,train=train,nauto=len(rows),pair=pairs,rank=rank,new=labels,old=poolK+repairs)
 atom(J/f'packets/{k}.hist',hist)
 atom(J/f'packets/{k}.pt',out)
 atom(J/f'packets/{k}.json',metric,True)
 print({a:b for a,b in metric.items() if a not in ('tests','auto')},flush=True)
if __name__=='__main__':make(int(sys.argv[1]))
