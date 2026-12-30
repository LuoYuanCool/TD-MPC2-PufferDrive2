"""Diagnostic only. Not CoVa's partner-specific attribution experiment or an evaluator."""
from probe_retries import s,seed,axes,Change
from probe_actor import *
from collections import Counter
import sys
sys.path.insert(0,str(Path.home()/'tdmpc2/tdmpc2'))
from common import layers
from types import SimpleNamespace
from C_v8.cv8_model import decode
def ap(y,score):
    # Noninterpolated average precision, exact tie grouping.
    i=np.argsort(-score,kind='mergesort')
    end=np.r_[np.where(np.diff(score[i])!=0)[0],len(y)-1]
    hit=y[i].astype(np.int64).cumsum()[end]
    if not hit[-1]:return None
    return float(np.sum(np.diff(np.r_[0,hit])*hit/(end+1))/hit[-1])
def get_heads(d):
    ck=J/'ck/full_130000.pt'
    meta=js(ck.with_suffix('.json'))
    assert sha(ck)==meta['sha'] and meta['actor']==d
    state=torch.load(ck,map_location='cpu',mmap=True,weights_only=False)
    assert state['actor']==d and state['k']==130000
    h=layers.Ensemble([layers.mlp(546,[512,512],93) for _ in range(5)]).cpu()
    h.load_state_dict({n[12:]:v for n,v in state['model'].items() if n.startswith('task_values.')},strict=True)
    return h.eval()
def go():
    assert sha(J/'snap/130000.pt')==js(Z.parent/'export_check.json')['checkpoint_sha256']
    actor,d=s.get_actor(130000)
    h=get_heads(d)
    ag=SimpleNamespace(mode='joint',bins=torch.arange(93),goal_weights=.99**torch.arange(90).float())
    def val(x):
        z=actor.e(x)
        a=actor(x).tanh()
        v=h(torch.cat((z,a),-1))
        return decode(ag,z,v)[1].flatten()
    def values(x):
        return torch.cat([val(v) for v in x.split(256)]).numpy()
    sim=s.Simulator(actor)
    maps=np.random.default_rng(seed).choice(sorted(s.pool),384,replace=False).tolist()
    base=sim.drive([s.job(m) for m in maps])
    assert {str(k):v for k,v in Counter(r['y'] for r in base).items()}==js(Z/'retry_probe.json')['base']
    pos=[(r,i) for r in base for i in range(r['T'])]
    x=torch.tensor(np.stack([r['x'][i] for r,i in pos]))
    p=values(x)
    assert np.isfinite(p).all() and ((p<=1.00001)&(p>=0)).all()
    report=dict(actor=d,seed=seed,n=len(base),frames=len(pos),scope='in-sample training scenes, max risk over up to 4 nearest slots, labels refer to ego only')
    print('factual',report,flush=True)
    # Maximum hidden-slot uplift, no physical deletion. SDC traffic comes from logs.
    m=x[:,8:225].view(-1,31,7).numpy()
    xy=m[:,:,:2]*50.
    dist=np.linalg.norm(xy,axis=2)
    ok=m[:,:,3]>0
    dist[~ok]=np.inf
    ii,jj=np.indices((len(m),4))
    slots=dist.argsort(1,kind='stable')[:,:4]
    i,j=np.where(ok[ii,slots])
    a=slots[i,j]
    prs=np.zeros((len(m),4))
    for t in range(0,len(i),1024):
        sl=slice(t,t+1024);w=x[i[sl]].clone()
        w[:,8:225].view(-1,31,7)[torch.arange(len(w)),torch.from_numpy(a[sl])]=0
        prs[i[sl],j[sl]]=values(w)-p[i[sl]]
    peak=prs.max(1).clip(min=0)
    v=m[:,:,4:6]*(100*m[:,:,6:7])
    v[:,:,0]-=x[:,2:3].numpy()*100
    t=(-(v*xy).sum(2)/(np.square(v).sum(2)+1e-6)).clip(0,1)
    dca=np.linalg.norm(xy+t[:,:,None]*v,axis=2)
    dca[~ok]=np.inf
    scores=dict(mask_max=peak,one_minus_success=1-p,nearest=-np.minimum(100,dist.min(1)),closest_1s=-np.minimum(100,dca[ii,slots].min(1)))
    by={};q=0
    for r in base:
        by[r['m']]=p[q:q+r['T']];q+=r['T']
    assert q==len(pos)
    report['starting_success']=dict(predicted=float(np.mean([u[0] for u in by.values()])),actual=float(np.mean([r['y']==0 for r in base])),brier=float(np.mean([(by[r['m']][0]-(r['y']==0))**2 for r in base])))
    report['near_collision_ap']={}
    for lead in [1,5,10]:
        # Remove rows where an episode ends before the lower look-ahead.
        incl=np.array([r['T']-i>=lead for r,i in pos])
        y=np.array([r['y']==1 and lead<=r['T']-i<lead+10 for r,i in pos])[incl]
        report['near_collision_ap'][str(lead)]=dict(n=int(incl.sum()),pos=int(y.sum()),prevalence=float(y.mean()),**{k:ap(y,v[incl]) for k,v in scores.items()})
    print(report['near_collision_ap'])
    # Matched number of attempts against fixed lookbacks in the other probe.
    fail=[r for r in base if r['y']]
    cond={str(j):(k,1+d*[.10,.15,.10][k]) for j,(k,d) in enumerate(axes)}
    for name,(k,v) in cond.items():sim.actors[name]=Change(actor,k,v).eval()
    req=[];look=[]
    for r in fail:
        u=by[r['m']];T=len(u)
        ts=np.array([t for t in range(0,T,5) if 5<=T-t<=60] or [0])
        thr=.5*(max(u[ts])+u[-1])
        t=max([int(j) for j in ts if u[j]>=thr] or [int(ts[0])])
        look.append(T-t)
        for name in cond:req.append(s.job(r['m'],name,interval=(t,90)))
    fixed=Counter();raw={r['m']:r for r in base}
    good=set()
    for i in range(0,len(req),48):
        for j,z in zip(req[i:i+48],sim.drive(req[i:i+48])):
            t=j['interval'][0];b=raw[j['m']]
            assert np.array_equal(z['x'][:t+1],b['x'][:t+1]) and np.array_equal(z['a'][:t],b['a'][:t])
            if not z['y'] and j['m'] not in good:
                good.add(j['m']);fixed[b['y']]+=1
    report['value_root']=dict(eligible=len(fail),n_fixed=len(good),recovered_by_event=dict(fixed),attempts=len(req),median_lag=float(np.median(look)),lag_le10=sum(l<=10 for l in look),lag_hist=dict(Counter(look)),total_episodes=sim.count)
    save('pressure_probe.json',report)
    print(report['value_root'])
if __name__=='__main__':
    with torch.no_grad():go()
