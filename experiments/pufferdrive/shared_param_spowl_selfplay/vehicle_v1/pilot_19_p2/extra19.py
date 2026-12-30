"""P2. The inherited learner still owns both optimizers and its CUDA graph."""
import torch,os,json,time
import numpy as np
from collections import Counter,deque
from pathlib import Path
from torch.nn import functional as F
root=Path(__file__).resolve().parent

def load(p):
    return torch.load(p,map_location='cpu',weights_only=False)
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
def from_windows(ag,records,b0):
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
def branch_loss(ag,rows):
    n=len(rows)
    x,r,a,y,T=[torch.stack([o[k] for o in rows]).to(ag.device) for k in ('x','r','a','y','T')]
    ok=T>3
    # Short outcomes never enter the network, CE, or either side of a difference.
    yi=y[ok]
    ti=T[ok]
    label=torch.where(yi==0,ti-4,yi+89)
    z=features(ag,x[:,None,:].expand(-1,3,-1)[ok],r[ok],a[ok],False)
    per,v=values(ag,z,a[ok][:,3],label)
    c=per.new_zeros(n,3).masked_scatter(ok,per)
    ce=(c.sum(-1)/ok.sum(-1).clamp_min(1)).sum()/ok.any(1).sum().clamp_min(1)
    val=v.new_zeros(n,3).masked_scatter(ok,v)
    target=(y==0)*(.99**(T-4).clamp_min(0).float())
    err=val-target
    mask=ok[:,:1]&ok[:,1:]
    flip=(y[:,:1]==0)^(y[:,1:]==0)
    weight=mask/mask.sum(-1,keepdim=True).clamp_min(1)/mask.any(1).sum().clamp_min(1)
    square=weight*(err[:,1:]-err[:,:1]).square()
    return ce,(square*flip).sum(),(square*~flip).sum(),dict(n_maps=n,pairs=int(mask.sum()),flips=int((mask&flip).sum()),early=int((~ok).sum()))

class Extra:
    def __init__(self,learner,replay,saved,out):
        self.ag=ag=learner.agent
        self.owner=learner
        self.arm=os.environ['ARM']
        self.mode=os.environ.get('MODE',self.arm)
        self.enabled=self.mode!='Off'
        self.q=deque();self.c=deque()
        self.count=Counter()
        self.rng=np.random.default_rng(20261223)
        self.out=out
        self.log=out/'logs/aux.jsonl'
        self.branchdir=root/self.arm
        split=json.loads((root/'split.json').read_text())
        self.exclude=set(split['dev']+split['diagnostic'])
        self.cohort=None
        self.offset=saved['gradient_updates']
        if 'extra19' in saved:
            st=saved['extra19']
            self.q=deque(st['q']);self.c=deque(st['c'])
            self.rng.bit_generator.state=st['rng']
            self.count=Counter(st['count'])
            self.cohort=st['cohort']
            assert st['k']==self.offset
            if st['stage']==str(out.name) and self.log.exists():
                with self.log.open('r+b') as h:
                    assert self.log.stat().st_size>=st['bytes']
                    h.truncate(st['bytes'])
        else:
            assert not self.offset
            if self.log.exists():self.log.write_text('')
            if self.enabled:
                init=load(root/'initial.pt')
                rows=init['rows']
                for i in self.rng.permutation(len(rows)):
                    u=rows[i]
                    t,y=u['T'],u['y']
                    if t>3:
                        self.q.append((u['mid'],-1-int(i),[(0,u['x'][0].clone(),u['x'][3].clone(),u['a'][:4].clone(),t-4 if y==0 else 89+y,0)]))
                self.count.update(initial=len(self.q),initial_steps=init['steps'])
        self.k=self.offset
        self.file=self.log.open('a',buffering=1)
        self.params=list(ag.model.task_values.parameters())
        self.buf=[torch.zeros_like(p) for p in self.params]
        self.check=torch.zeros((),device=ag.device)
        self.coef=ag.cfg.value_coef*.1
        self.prev=False
        replay.extra=self
        ag.optim.register_step_pre_hook(self.merge)
        print('AUX',self.mode,'start',self.offset,len(self.q),self.coef,dict(self.count),flush=True)

    def state(self):
        self.file.flush()
        return dict(q=list(self.q),c=list(self.c),rng=self.rng.bit_generator.state,count=dict(self.count),
            k=self.k,stage=self.out.name,bytes=self.file.tell(),cohort=self.cohort,arm=self.arm)

    def enqueue(self,td,row,flags):
        if not self.enabled:return
        mid=int(td['map_id'][0])
        if mid in self.exclude:
            self.count['heldout']+=1
            return
        x,a,labels,_,_,uid=row
        n=len(a)-3
        if n<=0:
            self.count['early']+=1
            return
        ticks=td['collection_world_step']
        windows=[]
        for chunk in np.array_split(np.arange(n),min(4,n)):
            t=int(self.rng.choice(chunk))
            version=int(ticks[t+3])-10000
            assert int(ticks[t+4])==version+10016 and version>=0
            planned=int(((flags[t+1:len(a)+1]&8)!=0).sum()) if flags is not None else 0
            windows.append((version,x[t].clone(),x[t+3].clone(),a[t:t+4].clone(),int(labels[t+3]),planned))
            self.count['span']+=int(ticks[len(a)])-16-10000-version
        self.q.append((mid,uid,windows))
        self.count.update(trajectories=1,eligible=n,windows=len(windows))

    @torch.no_grad()
    def merge(self,optim,args,kwargs):
        # Inside the captured graph buf holds fixed addresses. All zeros on empty updates.
        g=[p.grad for p in self.params]
        if self.k==0:self.g0=vector(g)
        torch._foreach_add_(g,self.buf)
        self.check.copy_(self.buf[0].flatten()[0])
        if self.k==0:self.g1=vector(g)

    def before(self,k,batch):
        assert self.k==k
        self.detail=None
        if k==0 or (k==10000 and self.mode.startswith('C')):
            self.entry=vector(self.params)
            self.original=[v.detach().cpu().clone() for v in batch if torch.is_tensor(v)]
        if not self.enabled:return
        if self.mode.startswith('C') and k in (10000,20000,30000,40000) and k!=self.cohort:
            assert not self.c
            raw=load(root/'branches'/('shared' if k==10000 else self.mode)/f'{k}.pt')
            assert raw['k']==k
            self.cohort=k
            self.c.extend(q for q in raw['rows'] if q['T'].max()>3)
            self.count.update(branches=len(self.c),sim_steps=raw['steps'],missing=raw['missing'])
        jobs=[]
        ages=[]
        sources=[]
        for _ in range(min(16,len(self.q))):
            m,i,w=self.q.popleft()
            fresh=[r for r in w if k-r[0]<=2000]
            self.count['expired']+=len(w)-len(fresh)
            if fresh:
                jobs.append((m,i,fresh))
                ages.extend(k-v[0] for v in fresh)
                sources.extend(v[-1] for v in fresh)
        cs=[self.c.popleft() for _ in range(min(16,len(self.c)))]
        if not (jobs or cs):
            if self.prev:torch._foreach_zero_(self.buf)
            self.prev=False
            return
        self.prev=True
        self.begin=time.perf_counter()
        detail=dict(step=k+1,nt=len(jobs),ages=ages,planner_calls=sources,episodes=[v[1] for v in jobs],
                    mids=[v[0] for v in jobs],stage=self.out.name,mode=self.mode)
        loss=0.
        if jobs:
            assert min(ages)>=0
            loss=from_windows(self.ag,jobs,self.mode=='B0')
            detail['B']=float(loss.detach())
            self.count.update(b_updates=1,used=len(ages),used_traj=len(jobs),planned=sum(v>0 for v in sources))
        if cs:
            assert 0<=k-self.cohort<=2000
            ce,flip,same,meta=branch_loss(self.ag,cs)
            detail.update(**meta,ce=float(ce.detach()),flip=float(flip.detach()),same=float(same.detach()),c_age=k-self.cohort,cmaps=[r['mid'] for r in cs])
            for key,v in [('ce',ce),('flip',flip),('same',same),('delta',flip+same)]:
                detail['g_'+key]=float(norm(torch.autograd.grad(v,self.params,retain_graph=True)))
            if self.mode=='C1' and detail['g_delta']>0 and not self.count['delta_first']:
                self.count['delta_first']=k+1
            loss=loss+ce+(flip+same if self.mode=='C1' else 0.)
            self.count.update(c_updates=1,c_used=len(cs),pairs=meta['pairs'],flips=meta['flips'])
        grads=torch.autograd.grad(self.coef*loss,self.params)
        pre=norm(grads)
        factor=torch.clamp(self.ag.cfg.grad_clip_norm/(pre+1e-6),max=1.)
        torch._foreach_copy_(self.buf,list(grads))
        torch._foreach_mul_(self.buf,factor)
        detail.update(loss=float(loss.detach()),grad=float(pre),clipped=float(pre*factor))
        assert np.isfinite(detail['grad'])
        self.check.fill_(float('nan'))
        self.detail=detail
        self.count['nonzero']+=int(detail['grad']>0)
        self.count['aux_us']+=int((time.perf_counter()-self.begin)*1e6)

    def after(self,k,stats):
        self.k=k+1
        if self.detail is not None:
            assert torch.equal(self.check,self.buf[0].flatten()[0]), 'Adam pre-hook not applied'
            self.detail.update(graph=self.owner._wm_update_captured.graph is not None and self.owner.task_diag is None,
                               base_grad=float(stats['grad_norm']),count=dict(self.count))
            self.file.write(json.dumps(self.detail,allow_nan=False)+'\n')
        if k==0 or (k==10000 and self.mode.startswith('C')):
            ag=self.ag
            p=self.params
            state=ag.optim.state
            assert all(int(state[x]['step'])==k+1 for x in p)
            s=dict(step=k+1,entry=self.entry,batch=self.original,after=vector(p),grad=vector(self.buf),
                m=vector([state[x]['exp_avg'] for x in p]),v=vector([state[x]['exp_avg_sq'] for x in p]),
                diag=self.detail,base_norm=float(stats['grad_norm']),rng=torch.cuda.get_rng_state(),model=ag.model.state_dict())
            if k==0:s.update(raw=self.g0,total=self.g1)
            torch.save(s,self.branchdir/f'update{k+1}.pt')
            del self.entry,self.original
            if k==0:del self.g0,self.g1
        if self.k%5000==0:print('AUX_PROGRESS',self.k,self.mode,dict(self.count),flush=True)
