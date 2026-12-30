from base26 import *
from proof import Shadow,checked,cos
from collections import deque
from torch.nn import functional as F
def vector(xs):
    return torch.cat([g.detach().flatten() for g in xs])
def norm(xs):
    return torch.stack([t.norm() for t in xs]).norm()
def features(ag,x,real,a,b0):
    with torch.no_grad():
        z=ag.model.encode(real if b0 else x,None)
        if not b0:
            for j in range(3):z=ag.model.next(z,a[:,j],None)
    return z
def values(ag,z,a,label):
    logits=ag.predictions(z,a,'task_values')
    remain=(90*z[:,-1:]).round()
    allowed=(ag.bins<remain)|(ag.bins>=90)
    assert bool(allowed.gather(1,label[:,None]).all()) and bool((remain>0).all())
    logp=logits.masked_fill(~allowed,-torch.inf).log_softmax(-1)
    ce=-logp.gather(2,label[None,:,None].expand(5,-1,1)).mean(0).squeeze(-1)
    tail=(logp.exp().mean(0)[:,:90]*ag.goal_weights).sum(-1)
    return ce,tail
def from_windows(ag,records,b0=False):
    counts=Counter(r[0] for r in records)
    xs=[];rs=[];acts=[];ys=[];ws=[]
    for mid,uid,windows in records:
        for version,x,r,a,label,plan in windows:
            xs.append(x);rs.append(r);acts.append(a);ys.append(label)
            ws.append(1/(len(counts)*counts[mid]*len(windows)))
    x,r,a,y,w=[v.to(ag.device) for v in (torch.stack(xs),torch.stack(rs),torch.stack(acts),torch.tensor(ys),torch.tensor(ws))]
    z=features(ag,x,r,a,b0)
    ce,_=values(ag,z,a[:,3],y)
    return w@ce

def schedule(pairs,k):
    # Place the shorter side at even intervals. The larger side fills all remaining slots first.
    sides=[[p for p in pairs if p['side']==s] for s in ('rescue','break')]
    sides.sort(key=len)
    small,big=sides
    if not small or len(pairs)<4:
        plan=[[] for _ in range(16)]
        if pairs:
            for j in range(4*len(pairs)):plan[j*16//(4*len(pairs))].append(pairs[j%len(pairs)])
        return plan
    assert len(big)<=4
    ix=[i*16//(4*len(small)) for i in range(4*len(small))]
    other=[i for i in range(16) if i not in ix]
    extra=4*len(big)-len(other)
    other=sorted(other+[ix[i*len(ix)//extra] for i in range(extra)])
    plan=[[] for _ in range(16)]
    for slots,pool in [(ix,small),(other,big)]:
        for j,i in enumerate(slots):plan[i].append(pool[j%len(pool)])
    assert all(plan)
    return plan

def rank(ag,p):
    x=torch.as_tensor(p['x'],device=ag.device)
    with torch.no_grad():
        z=ag.model.encode(x[-1:],None)
        if len(x)==4:
            v=ag.model.encode(x[:1],None)
            for a in torch.as_tensor(p['prefix'][-3:],device=ag.device):
                v=ag.model.next(v,a[None],None)
            z=torch.cat([z,v])
    n=len(z);a=torch.as_tensor(np.stack([p['good'],p['bad']]),device=ag.device)
    z=z.repeat_interleave(2,0)
    logits=ag.predictions(z,a.repeat(n,1),'task_values')
    remain=(90*z[:,-1:]).round()
    assert logits.shape==(5,2*n,93) and bool((remain>p['R1']).all())
    logp=logits.masked_fill(~((ag.bins<remain)|(ag.bins>=90)),-torch.inf).log_softmax(-1)
    goal=torch.logsumexp(logp[:,:,:90],(0,2))
    fail=torch.logsumexp(logp[:,:,90:],(0,2))
    scores=(goal-fail).view(n,2)
    return F.softplus(scores[:,1]-scores[:,0]).mean(),scores.detach()


class Value:
    def __init__(self,l,rep,k,state):
        self.ag=ag=l.agent;self.mode='P26B';self.enabled=True
        self.q=deque();self.count=Counter()
        self.rng=rng(0,0,6);self.legal=roster()[0]
        self.exclude=set(range(10000))-self.legal
        self.clear_rank=self.clear_ce=False
        self.used=Counter()
        if state is not None:
            self.q=deque(state['q']);self.rng.bit_generator.state=state['rng'];self.count=state['count'];self.used=state['used']
        else:
            assert k==0
            init=get(root/'packets/initial.pt')
            assert init['sha']==digest(deploy(ag))
            for i in self.rng.permutation(len(init['rows'])):
                u=init['rows'][i];T=u['T'];y=u['y']
                assert u['mid'] in self.legal
                if T>3:self.q.append((u['mid'],-100000-int(i),[(0,u['x'][0].clone(),u['x'][3].clone(),u['a'][:4].clone(),T-4 if y==0 else y+89,0)]))
            self.count.update(initial=len(self.q),initial_steps=init['steps'])
        self.params=list(ag.model.task_values.parameters())
        assert all(a is b for a,b in zip(self.params,ag.optim.param_groups[-1]['params'],strict=True))
        self.coef=ag.cfg.value_coef*.1
        self.buf,self.rb,self.base,self.total=[[torch.zeros_like(p) for p in self.params] for _ in range(4)]
        self.scale=torch.zeros((),device=ag.device)
        self.ema=torch.tensor(float(state['ema'] if state else 0),device=ag.device)
        self.seq=torch.tensor(k,device=ag.device,dtype=torch.long)
        self.witness=torch.zeros_like(self.scale)
        rep.extra=self
        ag.optim.register_step_pre_hook(self.merge)
    def state(self):
        return dict(q=list(self.q),rng=self.rng.bit_generator.state,count=self.count,used=self.used,ema=float(self.ema))
    def packet(self,p,k):
        self.exclude=(set(range(10000))-self.legal)|{m for m,t in p['memory']['hold'].items() if t>p['k']}
        assert all(r['verified'] and r['m'] not in self.exclude and r['sha']==p['sha'] and r['d']>=1e-6 for r in p['pairs'])
        assert all(t[0] not in self.exclude for g in p['ce'] for t in g)
        self.q=deque(r for r in self.q if r[0] not in self.exclude)
        self.plan=schedule(p['pairs'],k);self.info=p;self.ce=p['ce']
        if k%1000==0:self.used.clear()
    def enqueue(self,td,row,flags):
        if not self.enabled:return
        mid=int(td['map_id'][0])
        if mid in self.exclude:
            self.count['heldout']+=1;return
        x,a,labels,_,_,uid=row
        n=len(a)-3
        if n<=0:self.count['early']+=1;return
        ticks=td['collection_world_step'];windows=[]
        for chunk in np.array_split(np.arange(n),min(4,n)):
            t=int(self.rng.choice(chunk));v=int(ticks[t+3])-10000
            assert int(ticks[t+4])==v+10016 and v>=0
            if flags is not None and ((flags[t+1:len(a)+1]&8)!=0).any():
                self.count['filtered_plan']+=1;continue
            windows.append((v,x[t].clone(),x[t+3].clone(),a[t:t+4].clone(),int(labels[t+3]),0))
        if windows:
            self.q.append((mid,uid,windows))
            self.count.update(clean=len(windows),trajectories=1)

    @torch.no_grad()
    def merge(self,optim,args,kwargs):
        # All operands have fixed addresses and are device tensors even during graph replay.
        g=[p.grad for p in self.params]
        torch._foreach_copy_(self.base,g)
        b=norm(g);r=norm(self.rb)
        self.ema.copy_(torch.where(self.seq==0,b,.95*self.ema+.05*b))
        self.scale.copy_(torch.where((r>1e-10)&(self.ema>1e-10),(.2*self.ema/r.clamp_min(1e-10)).clamp(max=10),0.))
        torch._foreach_add_(g,self.buf)
        torch._foreach_add_(g,torch._foreach_mul(self.rb,self.scale))
        torch._foreach_copy_(self.total,g)
        self.witness.copy_(self.buf[0].flatten()[0])
        self.seq.add_(1)
    def ordinary(self,k):
        jobs=[];ages=[];womd=[]
        for _ in range(min(16,len(self.q))):
            mid,uid,w=self.q.popleft()
            good=[r for r in w if k-r[0]<=2000]
            self.count['expired']+=len(w)-len(good)
            if good:jobs.append((mid,uid,good))
        # Each uniform trajectory is used once. Keep map siblings together.
        ix=k%1000
        if ix%8==0:
            for group in self.ce[ix//8::125]:womd.extend(group)
        if jobs or womd:
            allrows=jobs+womd
            ages=[k-r[0] for _,_,ws in allrows for r in ws]
            assert min(ages)>=0 and max(ages)<=2000 and not any(r[-1] for _,_,ws in allrows for r in ws)
            loss=sum(from_windows(self.ag,x) for x in (jobs,womd) if x)
            g=list(torch.autograd.grad(self.coef*loss,self.params))
            gn=norm(g);factor=(self.ag.cfg.grad_clip_norm/(gn+1e-6)).clamp(max=1.)
            torch._foreach_copy_(self.buf,g);torch._foreach_mul_(self.buf,factor)
            self.row.update(ce_g=checked(gn*factor),ce_loss=float(loss.detach()),ce_clip=float(factor),ce_maps=[x[0] for x in allrows],
                min_age=min(ages),max_age=max(ages),planned=0,womd=len(womd),windows=len(ages))
            self.count.update(ce=1,windows=len(ages),womd=len(womd))
            self.clear_ce=True
        elif self.clear_ce:
            torch._foreach_zero_(self.buf);self.clear_ce=False
            self.row.update(empty=True)

    def prepare_rank(self,k):
        pairs=self.plan[(k%1000)//64]
        self.row.update(k=k//1000*1000,ids=[p['id'] for p in pairs],sha=self.info['sha'])
        self.used.update(self.row['ids']);assert max(self.used.values())<=4
        torch._foreach_zero_(self.rb)
        for p in pairs:
            loss,scores=rank(self.ag,p)
            g=list(torch.autograd.grad(loss*.5,self.params))
            d=p['side']
            self.row.update({d+'_loss':float(loss.detach()),d+'_score':scores.tolist(),'g_'+d:checked(norm(g))})
            torch._foreach_add_(self.rb,g)
        self.shadow=Shadow(self.ag.optim,self.params)
        self.clear_rank=True


    def before(self,k):
        self.row={};self.shadow=None
        self.ordinary(k)
        if k%1000%64==0 and self.plan[(k%1000)//64]:self.prepare_rank(k)
        elif self.clear_rank:torch._foreach_zero_(self.rb);self.clear_rank=False
    @torch.no_grad()
    def after(self,k):
        r=self.row
        if self.shadow:
            rk=torch._foreach_mul(self.rb,self.scale)
            off=torch._foreach_add(self.base,self.buf)
            assert all(torch.equal(x,y) for x,y in zip(self.total,torch._foreach_add(off,rk)))
            impact,noise,move=self.shadow.measure(self.total,off,k+1,allow_noop=True)
            pairs=self.plan[(k%1000)//64]
            # Evaluate scores on the same, updated world features. Both queries use this step's Adam moments.
            from copy import deepcopy
            from types import SimpleNamespace
            task=self.ag.model.task_values
            if not hasattr(self,'dummy'):self.dummy=deepcopy(task).eval()
            no,_,_=self.shadow.calc(off)
            torch._foreach_copy_(list(self.dummy.parameters()),no)
            other=SimpleNamespace(device=self.ag.device,model=self.ag.model,bins=self.ag.bins,
                predictions=lambda z,a,kind:self.dummy(torch.cat((z,a),-1)))
            gap=lambda ag,p:float(rank(ag,p)[1].diff(dim=1).neg().mean())
            delta=[gap(self.ag,p)-gap(other,p) for p in pairs]
            r.update(norm_rank=float(norm(self.rb)),applied=float(norm(rk)),base=float(norm(self.base)),ema=float(self.ema),ratio=float(norm(rk)/self.ema.clamp_min(1e-10)),
                factor=float(self.scale),cos=cos(self.base,rk),impact=impact,noise=noise,adam_move=move,score_delta=delta,
                sides=[p['side'] for p in pairs],maps=[p['m'] for p in pairs],age=k-self.info['k'])
        return r
