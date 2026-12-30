"""Frozen closed-loop probes, training SDC log traffic only. No optimizer or new weights."""
import sys,os,json,hashlib,csv
from pathlib import Path
from collections import Counter
import numpy as np, torch
import sim29 as s
from probe_actor import Z,js,save,J,sha
s.s.model11.env._private_bridge.__globals__['BUILD']=Path(os.environ['TMPDIR'])
seed=291307
axes=[(k,d) for k in range(3) for d in (-1,1)]
class Change(torch.nn.Module):
    def __init__(self,pi,k,v):
        super().__init__()
        self.pi=pi
        self.k=k
        self.v=v
    def forward(self,x):
        y=x.clone()
        y[:,1121+self.k]=self.v
        return self.pi(y)
def go():
    meta=js(Z.parent/'export_check.json')
    assert sha(J/'snap/130000.pt')==meta['checkpoint_sha256']
    actor,d=s.get_actor(130000)
    assert d==meta['state_sha256']
    sim=s.Simulator(actor)
    selected=np.random.default_rng(seed).choice(sorted(s.pool),384,replace=False).tolist()
    cond={str(j):(k,1+d*[.10,.15,.10][k]) for j,(k,d) in enumerate(axes)}
    for name,(k,v) in cond.items():sim.actors[name]=Change(actor,k,v).eval()
    base=sim.drive([s.job(m) for m in selected])
    assert all(np.all(b['x'][:,1121:1124]==1) for b in base)
    print('factual',Counter(b['y'] for b in base),flush=True)
    raw={b['m']:b for b in base}
    counts=Counter(b['y'] for b in base)
    def trial(cases,lag,cs):
        requests=[]
        for b in cases:
            # 0-based first modified action. Base executed T actions.
            t=max(0,5*((b['T']-lag)//5))
            for h in cs:requests.append(s.job(b['m'],h,interval=(t,90)))
        rec={}
        for ix in range(0,len(requests),48):
            js=requests[ix:ix+48]
            for z,j in zip(sim.drive(js),js):
                m=z['m'];t=j['interval'][0];b=raw[m]
                assert np.array_equal(z['x'][:t+1],b['x'][:t+1]) and np.array_equal(z['a'][:t],b['a'][:t])
                rec[m,j['src']]=[int(z['y']),int(z['T'])]
        return rec
    fail=[b for b in base if b['y']]
    trials={30:trial(base,30,cond)}
    print('lag30 complete',sim.count,flush=True)
    for lag in (10,50,25,35):
        trials[lag]=trial(fail,lag,cond)
        print(lag,sim.count,flush=True)
    def works(m,l,h):return trials[l][m,h][0]==0
    def recovered(b,lags):return any(all(works(b['m'],l,h) for l in lags) for h in cond)
    out=dict(anchor=d,seed=seed,conditions=cond,scope='training SDC log traffic only, evaluation of teacher availability, not a benchmark score',base=dict(counts),episodes=sim.count,ego_steps=sim.frames)
    out['recovered']={str(lags):{y:sum(recovered(b,lags) for b in fail if b['y']==y) for y in sorted(counts) if y} for lags in [[10],[30],[50],[30,25,35]]}
    out['per_change_lag30']={h:dict(fixed=sum(works(b['m'],30,h) for b in fail),lost=sum(not works(b['m'],30,h) for b in base if b['y']==0),robust=sum(all(works(b['m'],l,h) for l in (30,25,35)) for b in fail)) for h in cond}
    out['lost_any_30']=sum(any(not works(b['m'],30,h) for h in cond) for b in base if b['y']==0)
    out['rescued_any_10_30_50']=sum(any(recovered(b,[l]) for l in (10,30,50)) for b in fail)
    out['counts_by_axis_30']=[sum(any(works(b['m'],30,str(h)) for h in (2*k,2*k+1)) for b in fail) for k in range(3)]
    out['condition_coverage_30']={h:sum(any(works(b['m'],30,k) for k in cond if k!=h) for b in fail) for h in cond}
    save('retry_probe.json',out)
    print(json.dumps(out))
if __name__=='__main__':
    with torch.inference_mode():go()
