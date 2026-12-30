"""Train-only six-step reference clips. Check the proposed Adam displacement in action space."""
import numpy as np
import torch
from pathlib import Path
from pilot_09_policy_keep.core09 import save,get,pi,table,dump,load
from traj17 import windows,errors,native_check
import collect17 as sim
from learn18 import turn

NAMES=['turn_pos','turn_neg','small','long','new']
METRICS=['mae_u','mae_s','p6','v6','yaw6','abs_bias']
KEYS=['z','a','motion','length','terminal']
def kind(row):
    if float(row['initial_distance'])>=100:return 'long'
    if not turn(row):return 'small'
    return 'turn_pos' if float(row['bearing_deg'])>0 else 'turn_neg'

def clips(source,b,limit):
    # One real nonterminal six-tick window per selected success. Half start at t=0.
    rng=np.random.default_rng([18002,b])
    ii=[];mids=[];starts=[]
    offsets=(source['n'].cumsum(0)-source['n']).tolist()
    for j in rng.permutation(len(offsets)):
        n=int(source['n'][j])
        if n<=6:continue
        t=int(rng.integers(n-6)) if len(mids)%2 else 0
        ii.extend(range(offsets[j]+t,offsets[j]+t+6))
        starts.append(t)
        mids.append(int(source['mid'][j]))
        if len(mids)==limit:break
    return dict(mid=mids,starts=starts,**{k:source[k][ii] for k in KEYS}) if mids else None

def prepare(groups,cache,first,m,target):
    # Re-run only selected training successes under this run's EMA, with no teacher actions.
    bank=[]
    for k,label in enumerate(NAMES[:4]):
        good=[i for i in sim.train if cache['base'][i]==0 and kind(groups[i])==label]
        ids=np.random.default_rng(18010+k).permutation(good)[:88].tolist()
        success=[]
        for j in range(0,len(ids),40):
            part=ids[j:j+40]
            u=sim.drive(part,m,record=True)
            for a,i in enumerate(part):
                if not u['y'][a] and u['end'][a]>6:success.append(sim.segment(u,a,i,0,int(u['end'][a])))
        ref=clips(sim.pack_segments(success),10+k,48)
        assert len(ref['mid'])==48
        bank.append(ref)
    bank.append(clips(first['new'],0,48))
    assert len(bank[-1]['mid'])==48
    save(target,bank)

def panel(bank,parts):
    groups=bank[:4]
    extra=[bank[4]]
    for b,r in enumerate(parts[1:],1):
        more=clips(r['new'],b,16)
        if more:extra.append(more)
    groups=groups+[dict(mid=sum([v['mid'] for v in extra],[]),starts=sum([v['starts'] for v in extra],[]),
                         **{k:torch.cat([v[k] for v in extra]) for k in KEYS})]
    ns=[len(g['mid']) for g in groups]
    ids=sum([g['mid'] for g in groups],[])
    assert len(ids)==len(set(ids))
    d={k:torch.cat([q[k] for q in groups]) for k in KEYS}
    d['n']=torch.full((len(ids),),6,dtype=torch.long)
    assert not d['terminal'].any()
    w=windows(d)
    native_check(d,w)
    return d,w,ns,groups

class Guard:
    """The A run measures ordinary drift. C/D apply a behavior-bounded effective Adam LR."""
    def __init__(self,bank,parts,w,limits=None):
        self.d,self.win,self.ns,self.groups=panel(bank,parts)
        self.before=self.values(w)
        self.sample=[self.before]
        self.trace=[]
        self.cases=[]
        self.limits=limits
        if limits:
            self.eps=torch.tensor(limits['level'])
            self.slack=torch.tensor(limits['increment'])
            assert (self.slack>0).all()
    @torch.no_grad()
    def values(self,w):
        a=pi(self.d['z'],w)
        e=(a-self.d['a']).view(-1,6,2)
        p,v,h=errors(a.view(-1,6,2),self.win)
        all_rows=torch.column_stack((e.abs().mean(1),p[:,-1],v[:,-1].abs(),
                         torch.atan2(h[:,-1].sin(),h[:,-1].cos()).abs(),e[:,:,1].mean(1)))
        means=torch.stack([x.mean(0) for x in all_rows.split(self.ns)])
        means[:,-1]=means[:,-1].abs()
        assert torch.isfinite(means).all()
        return means

    @torch.no_grad()
    def step(self,w,opt,j):
        if self.limits:
            origin=[p.clone() for p in w.values()]
        opt.step()
        raw=now=self.values(w)
        if self.limits:
            # Outside the measured level allow at most a normal one-step increase.
            # Adam's first and second moments are updated once, just as for a smaller LR.
            cap=torch.maximum(self.eps,self.before+self.slack)
            ratio=1.
            if (raw>cap).any():
                delta=[p-o for p,o in zip(w.values(),origin)]
                while (now>cap).any():
                    ratio*=.5
                    if ratio<2.**-20:raise RuntimeError('No admissible positive Adam step')
                    for p,o,t in zip(w.values(),origin,delta):p.copy_(o+ratio*t)
                    now=self.values(w)
            self.trace.append(dict(step=j+1,scale=ratio,violations=int((raw>cap).sum()),
                    max_excess=float((raw-cap).max()),max_after=float((now-cap).max())))
            self.cases.append(torch.stack([self.before,raw,cap,now]))
        self.before=now
        self.sample.append(now)

    def finish(self,folder,b):
        vec=torch.stack(self.sample)
        ids=[dict(group=label,map_id=i,start=t) for label,g in zip(NAMES,self.groups) for i,t in zip(g['mid'],g['starts'])]
        table(folder/f'panel{b}.csv',ids)
        if self.limits:
            table(folder/f'guard{b}.csv',self.trace)
            save(folder/f'moves{b}.pt',torch.stack(self.cases))
        else:
            limits=dict(groups=NAMES,metrics=METRICS,level=torch.quantile(vec,.95,dim=0).tolist(),
                      increment=torch.quantile(vec.diff(dim=0).abs(),.5,dim=0).tolist())
            dump(folder/'limits.json',limits)
            save(folder/'calibration_steps.pt',vec)
