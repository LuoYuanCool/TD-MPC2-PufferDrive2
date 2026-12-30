"""H1 actor path and independent Adam counterfactuals."""
from base26 import *
from world26 import Dual
from cv12_model import task_scores,safety_members,masked_mean,valid_actor_states,v9
from C_v11.imagination import fixed_dynamics,integrate
from proof import Shadow,flat
from core26 import control_next,frozen_call,interval_loss
from torch.func import functional_call
from torch import nn
from value26 import norm
def edge(s):
 return s in (1,2,16,17,32,256,1000,350000) or any(x-2<=s<=x+3 for x in (100000,300000,310000,330000))
def raw(ag,x,params=None):
 if params is None:return ag.model._pi(ag.ec['state'](x))[...,:2]
 hp,ep=params
 def run(mod,v,z):
    if v is None:return mod(z)
    return functional_call(mod,dict(zip([n for n,p in mod.named_parameters() if p.requires_grad],v,strict=True)),(z,))
 return run(ag.model._pi,hp,run(ag.ec['state'],ep,x))[...,:2]
def clip(g,limit):
 n=norm(g);return list(torch._foreach_mul(g,(limit/(n+1e-6)).clamp(max=1)))
def cot(a,b):
 return sum((u*v).sum() for u,v in zip(a,b))/(norm(a)*norm(b)).clamp_min(1e-25)
def split(g,n):return (g[:n],g[n:])
def worst(x):return float(x.abs().max())
@torch.no_grad()
def audit_aux(ag,s,ps,shadows,merged,aux,batch,full):
 alt=clip(merged,ag.cfg.grad_clip_norm)
 n=len(shadows[0].params)
 counter=[q.calc(v)[0] for q,v in zip(shadows,split(alt,n))]
 x,target,w,_=batch;u=raw(ag,x);same=raw(ag,x,full);off=raw(ag,x,counter)
 a=u.tanh();b=off.tanh();noise=worst(a-same.tanh());change=worst(a-b)
 mag=float((flat(ps)-flat(counter[0]+counter[1])).norm())
 err=lambda pred:((pred-target).abs()*w[:,None]).sum(0)
 gain=err(b)-err(a)
 wrong=(b.abs()>=.999)&(b*target<0)
 return dict(audited=1,parameter=mag,mu=worst(u-off),noise=noise,action=change,
  effect=int(change>5*noise and mag>0),axis_gain=gain.tolist(),gain=float(gain.mean()),
  improve=int(change>5*noise and float(gain.mean())>5*noise),off_error=err(b).tolist(),after_error=err(a).tolist(),
  wrong=wrong.sum(0).tolist(),exit=(wrong&(a.abs()<.999)).sum(0).tolist(),turn=(wrong&(a*target>0)).sum(0).tolist(),
  smaller=((b-target).abs()>(a-target).abs()).sum(0).tolist())
class Actor(Dual):
 def objective(self,x,w,packed,s,bridge,diag):
    ag=self.agent;mod=ag.model
    valid=valid_actor_states(packed[...,:1].bool()|packed[...,3:4].bool())
    clean=torch.cat([packed[...,5:6],packed[-1:,:,8:9]],0);amp=packed[:1,:,6:7]
    w=torch.where(valid,w.detach(),0.)
    c=torch.where(valid,ag.ec['state'](x),0.)
    a,info=mod.pi(c,None)
    with torch.no_grad():
        drive=mod.Q(w,a,None,return_type='avg',detach=True);sg=task_scores(ag,w,a)[0]
        ag.scale.update((drive+clean*amp*sg)[0])
    eps=torch.randn_like(a)
    with fixed_dynamics(mod):
        r,e=self.online.read(w,a)
        wp=mod.next(w,a,None);alive=ag.before_deadline(wp)
        cp=control_next(c,w,wp,bridge.M,bridge.b)
        wn=torch.where(alive,wp,0.);cn=torch.where(alive,cp,0.)
        def tail_pi(v):
            mu,sd=frozen_call(mod._pi,v).chunk(2,-1)
            return (mu+eps*v9.math.log_std(sd,mod.log_std_min,mod.log_std_dif).exp()).tanh()
        an=tail_pi(cn)
        q=mod.Q(wn,an,None,return_type='avg',detach=True)
        t=task_scores(ag,wn,an)[0]
        p=safety_members(ag,wn,an,detach=True)[0].mean(0)
        if not self.which[1]:p=p.detach()
        jd,jt,jp=integrate([(r,e,alive)],valid&ag.before_deadline(w),clean,lambda:(q,t,p))
    obj=ag.cfg.entropy_coef*info['scaled_entropy']+ag.scale(jd+amp*jt)
    reward=-(masked_mean(obj,valid,(1,2))*self._rho_pi).mean();cost=masked_mean(jp,valid)/self.pid.scale
    pid=self.pid.step();lam=pid['lambda_eff']
    assert self.which==(True,s>100000) and (s>100000 or lam==0)
    loss=(reward+lam*(cost-pid['d_k']))/(1+lam) if lam else reward
    record={}
    if diag:
        da,dc,dn=torch.autograd.grad(loss,[a,c,cn],retain_graph=True)
        via=torch.autograd.grad(cn,a,dn.detach(),retain_graph=True)[0]
        with torch.no_grad():
            zero=torch.cat([c[...,:-1],wp[...,-1:]],-1)
            delta=an-tail_pi(torch.where(alive,zero,0.))
        record.update(root=float(da.norm()),control=float(dc.norm()),tail_input=float(dn.norm()),via=float(via.norm()),zero_delta=worst(delta),alive=int(alive.sum()))
    if lam and (not self.first_risk or edge(s)):
        g=torch.autograd.grad(cost,self.pi_params,retain_graph=True)
        record['risk_applied']=float(norm(g)*lam/(1+lam));self.note_risk(s,lam,record['risk_applied'])
    return loss,record
 def actor(self,x,z,packed,s,bridge,batches,st,row):
    ag=self.agent;mod=ag.model;params=self.pi_params;n=len(self.head_params)
    mod.train();mod.target_task_values.eval();mod.target_cost_values.eval()
    diag=(s-1)%64==0 or edge(s)
    with torch.random.fork_rng(devices=[ag.device]):
        torch.cuda.set_rng_state(self.imagination_rng,ag.device)
        loss,record=self.objective(x,z,packed,s,bridge,diag)
        self.imagination_rng=torch.cuda.get_rng_state(ag.device)
    rl=list(torch.autograd.grad(loss,params))
    assert all(p.grad is None for p in params)
    groups=[self.head_params,self.ec_params];parts=split(rl,n)
    basis=torch.stack([norm(v) for v in parts]);ema=st['ema']
    ema.copy_(basis if s==1 else .95*ema+.05*basis)
    aux={};measure={};audit=[]
    for label,(xx,aa,weights,meta) in batches.items():
        y=raw(ag,xx);term=(interval_loss(y,aa).mean(-1)*weights).sum()
        g=torch.autograd.grad(term,params)
        gs=split(g,n);gn=torch.stack([norm(v) for v in gs])
        cap=(.1 if label=='K' else .15)*ema.clamp_min(1e-10)
        factor=(cap/gn.clamp_min(1e-30)).clamp(max=1)
        aux[label]=[t for j,v in enumerate(gs) for t in torch._foreach_mul(v,factor[j])]
        sim=torch.stack([cot(v,b) for v,b in zip(gs,parts)])
        values=torch.stack([gn,cap,factor,gn*factor,sim]).detach().cpu().tolist()
        live=any(v>0 for v in values[3])
        measure[label]=dict(sampled=1,maps=meta,frames=len(xx),loss=float(term.detach()),nonzero=int(live),norms=values,
            audited=0,effect=0,improve=0,reason='sampled_only' if live else 'inside_interval' if float(term.detach())==0 else 'zero_grad')
        if label=='N' or (s-1)%16==0 or s%1000==0 or edge(s) or live and not st['Kfirst']:audit.append(label)
    def combine(drop=None):
        out=list(rl)
        for key,v in aux.items():
            if key!=drop:out=list(torch._foreach_add(out,v))
        return out
    before=[flat(q) for q in groups]
    if audit:shadows=[Shadow(ag.pi_optim,list(q)) for q in groups]
    for p,g in zip(params,combine()):p.grad=g
    gn=nn.utils.clip_grad_norm_(params,ag.cfg.grad_clip_norm,error_if_nonfinite=True)
    if audit:fullg=[p.grad for p in params]
    ag.pi_optim.step()
    delta=torch.stack([(flat(q)-v).norm() for q,v in zip(groups,before)])
    if audit:
        full=[]
        for j,(shadow,part) in enumerate(zip(shadows,split(fullg,n))):
            now,m,v=shadow.calc(part);full.append(now)
            assert torch.equal(flat(now),flat(groups[j])) and torch.equal(flat(m),flat([ag.pi_optim.state[p]['exp_avg'] for p in groups[j]])) and torch.equal(flat(v),flat([ag.pi_optim.state[p]['exp_avg_sq'] for p in groups[j]]))
        row['adam_reproduction']=0.
        for label in audit:
            rec=measure[label]
            rec.update(audit_aux(ag,s,params,shadows,combine(label),aux,batches[label],full))
            if rec['effect']:rec['reason']='observed'
            elif rec['nonzero']:rec['reason']='no_action_above_noise'
            if label=='K' and rec['nonzero']:st['Kfirst']=st['Kfirst'] or s
        if diag or s%1000==0:
            with torch.no_grad():
                x0=bridge.watch;old=[q.p for q in shadows]
                f=lambda values:raw(ag,x0,values).tanh()
                ref=f(old)
                record['drift']={n:(f(a)-ref).abs().mean(0).tolist() for n,a in [('Ec',(old[0],None)),('pi',(None,old[1])),('both',(None,None))]}
    ag.pi_optim.zero_grad(set_to_none=True)
    with torch.no_grad():
        mod.lagrange_multiplier.fill_(self.pid.readings['lambda_eff'])
        mod.actor_update_count.add_(1)
        mod.soft_update_target_Q();ag.soft_update_cost()
        mod.target_task_values.params.lerp_(mod.task_values.params.data,ag.cfg.tau)
    mod.eval()
    row.update(aux=measure,objective=float(loss.detach()),rl=basis.tolist(),rl_ema=ema.tolist(),clip_before=float(gn),move=delta.tolist(),
       lam=self.pid.readings['lambda_eff'],lr=[g['lr'] for g in ag.pi_optim.param_groups],h1diag=record,version=bridge.version)
    if not (torch.isfinite(delta).all() and torch.isfinite(loss) and (delta>0).all()):raise FloatingPointError((s,row))
