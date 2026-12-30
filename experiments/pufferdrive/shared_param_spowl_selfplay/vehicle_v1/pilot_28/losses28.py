"""Joint loss. The original CV9 TD body is adapted for a common, deterministic encoder and policy."""
from setup28 import *
from net28 import *
from C_v9.cv9_model import (safety_members,valid_actor_states,targets,task_target,PHYSICAL,ensemble_ce,errors,
 mc_targets,options,task_error,outcome_loss)
from C_v11.imagination import integrate
from torch.func import functional_call
def dynamics(ag,z,a,dom):
    return ag.model._dynamics(torch.cat([z,a],-1),dom)
def group(x):
    return x[...,:512].reshape(*x.shape[:-1],64,8)
def center(x):
    return x-x.mean(-1,keepdim=True)
def fy(u,y):
    return (torch.logaddexp(u,-u)-u*y+.005*F.relu(u.abs()-4.).square()).mean(-1)
def world(ag,ev,obs,action,reward,packed,domain,task=None,outcome=None):
    reached, _truncated, cost, time_limit = packed[..., :4].split(1, dim=-1)
    done_value = reached.bool() | time_limit.bool()
    valid = valid_actor_states(done_value)[:-1]
    with torch.no_grad():
        next_z = ag.model.encode(obs[1:], task)
        next_a = ag.model._pi(next_z).tanh()
        rq=ag.model.Q(next_z,next_a,task,return_type="min",target=True)
        y=reward-packed[...,4:5]+ag.discount*torch.where(done_value,0.,rq)
        p,x,q=safety_members(ag,next_z,next_a,target=True)
        target=targets(ag,cost,done_value,p,x,q)
        yc=cost+.997*torch.where(done_value,0.,q.mean(0))
        task_y = task_target(ag,next_z,next_a,packed)
    ag.model.train()
    ag.model.target_task_values.eval()
    ag.model.target_cost_values.eval()
    z = ag.model.encode(obs[0], task)
    path = [z]
    for a in action.unbind(0):
        z = dynamics(ag,z,a,domain)
        path.append(z)
    zs = torch.stack(path)
    rho = ag.cfg.rho ** torch.arange(ag.cfg.horizon, device=ag.device)
    mask = valid.squeeze(-1)

    def weighted(err):
        per_step = torch.where(mask, err, 0).sum(-1) / mask.sum(-1).clamp_min(1)
        return (rho * per_step).mean()

    consistency = weighted((zs[1:, ..., :PHYSICAL] - next_z[..., :PHYSICAL]).square().mean(-1))
    rew = weighted(ensemble_ce(ag.model.reward(zs[:-1], action, task), reward, ag.cfg))
    value = weighted(ensemble_ce(ag.model.Q(zs[:-1], action, task, return_type="all"), y, ag.cfg).mean(0))
    term_pred = ag.model.termination(zs[1:], task, unnormalized=True)
    termination = (torch.where(valid, F.binary_cross_entropy_with_logits(term_pred, reached, reduction="none"), 0).sum()
                   / valid.sum().clamp_min(1))
    instant_logits = ag.predictions(zs[:-1], action, "cost_heads")
    instant = ensemble_ce(instant_logits, cost, ag.cfg).mean(0)
    cost_loss = weighted(instant * torch.where(cost.squeeze(-1) > ag.safe["minimal_cost"], ag.safe["cost_imb_weight"], 1.))
    p_error,x_error=errors(ag.predictions(zs[:-1],action,'cost_values'),target)
    p_td,x_td=weighted(p_error),weighted(x_error)
    p_mc=x_mc=p_td.new_zeros(())
    if outcome is not None:
        task_out,(xo,ao,go,w)=outcome
        zo=ag.model.encode(xo.to(ag.device),None)
        out=ag.predictions(zo,ao.to(ag.device),'cost_values')
        ep,ex=errors(out,mc_targets(ag,go.to(ag.device)[:,None]))
        p_mc,x_mc=w*ep.sum(),w*ex.sum()
    td_cost=options['td']*(options['probability_coef']*p_td+options['cost_coef']*x_td)
    mc_cost=options['mc']*(options['probability_coef']*p_mc+options['cost_coef']*x_mc)
    cost_value=td_cost+mc_cost
    loss=(ag.cfg.consistency_coef*consistency+ag.cfg.reward_coef*rew+ag.cfg.value_coef*value+
          ag.cfg.termination_coef*termination+ag.safe['cost_coef']*cost_loss+cost_value)
    keep=mask & packed[...,5].bool()
    errs=task_error(ag,zs[:-1],action,task_y)
    td=(rho*((errs*keep).sum(-1)/keep.sum(-1).clamp_min(1))).mean()
    outcome_loss_value=td.new_zeros(())
    combined=td
    if outcome is not None:
        outcome_loss_value=outcome_loss(ag,task_out)
        combined=.5*(td+outcome_loss_value)

    # Real joint readout, no pre-fit or frozen prior.
    z0=ag.model.encode(obs[:-1],None)
    drive,event=ev(z0,action,domain)
    code=2*(packed[...,7]!=0).long()+packed[...,0].long()
    ce=F.cross_entropy(event.flatten(0,1),code.flatten(),reduction='none').view_as(code)
    rloss=weighted((drive.squeeze(-1)-reward.squeeze(-1)+packed[...,4]).square())+weighted(ce)
    return loss+ag.cfg.value_coef*combined+rloss,z0,valid,td,rloss
def response(ag,pair,rank):
    x,ap,am,xp,xm,diff=pair
    m=ag.model
    z=m.encode(x,None)
    with torch.no_grad():
        yp,ym=group(m.encode(torch.stack([xp,xm]),None)).unbind()
        truth=center((yp+1e-6).log()-(ym+1e-6).log())
    dl=m._dynamics.logits(z,ap)-m._dynamics.logits(z,am)
    pred=center(dl)
    delta=F.smooth_l1_loss(pred,truth)
    # Match absolute next state too, so weak true differences cannot be fit by collapsing.
    absolute=(m._dynamics.logits(z,ap).softmax(-1)-yp).square().mean()
    rx=z.new_zeros(())
    if rank is not None:
        xx,g,b=rank
        root=m.encode(xx,None)
        # Unforced suffix only. At the same root contrast the predicted safety of arrival.
        def score(a):
            logits=ag.predictions(root,a,'task_values')
            return (torch.logsumexp(logits[...,:90],-1)-torch.logsumexp(logits[...,90:],-1)).mean(0)
        rx=F.softplus(score(b)-score(g)).mean()
    return 2*delta+2*absolute+.1*rx,delta,rx,F.cosine_similarity(pred.flatten(1),truth.flatten(1),dim=-1).mean()
def proposal(ag,ev,z,valid,packed,dom,rms):
    m=ag.model
    with torch.no_grad():
        a=m._pi(z.detach()).tanh()
    a.requires_grad_(True);root=z.detach()
    r,e=ev(root,a,dom)
    zp=dynamics(ag,root,a,dom)
    alive=ag.before_deadline(zp)
    zn=torch.where(alive,zp,0.)
    an=m._pi(zn).tanh()
    q=m.Q(zn,an,None,return_type='avg',detach=True)
    task=task_scores(ag,zn,an)[0];risk=safety_members(ag,zn,an,detach=True)[0].mean(0)
    jd,jt,jp=integrate([(r,e.softmax(-1),alive)],valid&ag.before_deadline(root),packed[...,5:6],lambda:(q,task,risk))
    value=jd+packed[...,6:7]*jt
    with torch.no_grad():ag.scale.update(value[0].detach())
    goal=ag.scale(value)-.1*jp/B_P
    g,=torch.autograd.grad(goal.sum(),a)
    with torch.no_grad():
        sq=g.square().mean((0,1))
        rms.lerp_(sq,.03)
        y=(a+a.new_tensor([.2,.04])*torch.tanh(g/(rms.sqrt()+1e-6))).clamp(-1.,1.)
    u=m._pi(z)
    # Loss difference removes the target-only entropy for diagnostics.
    loss=(fy(u,y)*valid.squeeze(-1)).sum()/valid.sum().clamp_min(1)
    return loss,g.detach().norm(),(y-a.detach()).abs().mean(),jp.detach().mean()
def pathloss(pi,dyn,x,y,mask,cut=False):
    z=pi.e(x[:,0])
    with torch.no_grad():ref=pi.e(x)
    loss=z.new_zeros(())
    for i in range(3):
        ctrl=pi.head(z).tanh()
        root=z.detach() if i==0 or cut else z
        delta=center(dyn.logits(root,ctrl)-dyn.logits(ref[:,i],y[:,i]).detach())
        g=group(ref[:,i+1]).clamp_min(1e-12)
        logp=(g.log()+2*(delta/2).tanh()).log_softmax(-1)
        live=mask[:,i+1]
        loss=loss+(((g*(g.log()-logp)).sum(-1).mean(-1))*live).sum()
        z=torch.cat([logp.exp().flatten(-2),ref[:,i+1,512:]],-1)
        if cut:z=z.detach()
    return loss/mask[:,1:].sum().clamp_min(1)
def norm(gs):
    return torch.stack(torch._foreach_norm(list(gs))).norm()
def sliced(g,n):return g[:n],g[n:]
def vecnorm(g,n):return torch.stack([norm(t) for t in sliced(g,n)])
def scale(g,n,s):
    return list(torch._foreach_mul(g[:n],s[0]))+list(torch._foreach_mul(g[n:],s[1]))
def add(a,b):return list(torch._foreach_add(a,b))
@torch.no_grad()
def virtual(optim,gs,s,limit=20):
    # Mirror Adam with one independent set of moments per group. No mutation.
    v=[];off=0
    g=torch._foreach_mul(gs,(limit/(norm(gs)+1e-6)).clamp(max=1))
    for group_ in optim.param_groups:
        ps=group_['params'];b1,b2=group_['betas'];lr=group_['lr'];eps=group_['eps']
        a=g[off:off+len(ps)];off+=len(ps)
        if s==1:
            m=torch._foreach_mul(a,1-b1);u=torch._foreach_mul(torch._foreach_mul(a,a),1-b2)
        else:
            m=torch._foreach_lerp([optim.state[p]['exp_avg'] for p in ps],a,1-b1)
            u=torch._foreach_mul([optim.state[p]['exp_avg_sq'] for p in ps],b2)
            torch._foreach_addcmul_(u,a,a,value=1-b2)
        den=torch._foreach_sqrt(u);torch._foreach_div_(den,(1-b2**s)**.5);torch._foreach_add_(den,eps)
        v.extend(torch._foreach_addcdiv(ps,m,den,value=-lr/(1-b1**s)))
    return v
def eval_virtual(pi,params,v,x,live):
    mapping={id(p):(p+(q-p).detach() if live else q) for p,q in zip(params,v)}
    return functional_call(pi,{n:mapping[id(p)] for n,p in pi.named_parameters()},(x,))
def update(ag,pi,ev,basebatch,outcome,bank,s,aux):
    m=ag.model;device=ag.device
    obs,a,r,pk,task=basebatch
    real,pair,rank,teach,lens,ids,terminal=bank.get(s,device)
    assert task is None and obs.shape==(4,256,1126)
    # Preserve equal recent/global counts from the native FIFO.
    mb=[torch.cat([v[:,:96],v[:,128:224],w],1) for v,w in zip([obs,a,r,pk],real)]
    domain=obs.new_zeros((256,1));domain[-64:]=1
    hp=list(pi.head.parameters());ep=list(pi.e.parameters());params=hp+ep;n=len(hp)
    diag=s<=3 or s%256==0 or s%1000 in [0,1]
    ag.optim.zero_grad(set_to_none=True);ag.pi_optim.zero_grad(set_to_none=True)
    wm,z,valid,td,rd=world(ag,ev,*mb,domain,outcome=outcome)
    # Actual final event and final action. No reset frame and no assisted suffix label.
    last,act_end,info_end,end=terminal
    ze=m.encode(last,None)
    rew_end,l_end=ev(ze,act_end)
    native=2*(info_end[:,7]!=0).long()+info_end[:,0].long()
    # A real timeout is a separate task class, not an arrival or collision.
    label=torch.where(end==0,0,torch.where(end==3,92,end.long()+89))
    tl=task_error(ag,ze,act_end,(label[:,None]==ag.bins).float()).mean()
    el=F.cross_entropy(l_end,native)+F.mse_loss(rew_end.squeeze(-1),info_end[:,9]-info_end[:,4])
    wm=wm+.025*(el+ag.cfg.value_coef*tl)
    resp,paired,rx,cos=response(ag,pair,rank)
    m.eval()
    rl,gpi,wdelta,risk=proposal(ag,ev,z,valid,mb[-1],domain,aux['rms'])
    baseg=list(torch.autograd.grad(rl,params,retain_graph=True))
    (wm+resp).backward()
    genc=[t.grad.detach() for t in ep]
    for t in ep:t.grad=None
    basis=vecnorm(baseg,n)
    ema=aux['ema'];ema.lerp_(basis,1. if s==1 else .04)
    ref=ema.clamp_min(.01)
    encscale=(.7*ref[1]/(norm(genc)+1e-9)).clamp(max=1.)
    combined=baseg[:n]+add(baseg[n:],torch._foreach_mul(genc,encscale))
    terms={};metrics=dict(terminal_event=el,terminal_task=tl,td=td,wm=wm,pair=paired,cos=cos,rank=rx,rd=rd,wm_action_grad=gpi,wm_action_move=wdelta,risk=risk,
        base_head=basis[0],base_enc=basis[1],wm_to_enc=norm(genc)*encscale)
    def put(name,loss,weight,budget):
        nonlocal combined
        grad=list(torch.autograd.grad(loss,params))
        factor=(ref*budget/(vecnorm(grad,n)+1e-8)).clamp(max=weight)
        used=scale(grad,n,factor)
        terms[name]=used
        combined=add(combined,used)
        metrics[name+'_h'],metrics[name+'_e']=vecnorm(used,n).unbind()
        metrics[name+'_loss']=loss
    px,pa,_,_,_,df=pair
    # Always include a real one-step preference, independently of long trajectory positives.
    pw=(df>1e-6).float()
    put('local',(fy(pi(px),pa)*pw).sum()/pw.sum().clamp_min(1),.25,.20)
    na,nr,nk=lens
    if teach is not None:
        x,y,mask=teach
        for name,off,cnt,weight,budget in [('N',0,na,1.,1.),('R',na,nr,.6,.65)]:
            if cnt:
                seg=slice(off,off+cnt);mx=mask[seg]
                val=fy(pi(x[seg]),y[seg])*mx
                t=(val.sum(1)/mx.sum(1).clamp_min(1)).mean()
                # Per-map concentration control, not a cap on how often a valid sample is seen.
                pop=len(getattr(bank,name));share=min(1.,(pop/16)**.5)
                put(name,t,weight,budget*share)
        cut=na+nr+min(nk,4)
        pl=pathloss(pi,m._dynamics,x[:cut],y[:cut],mask[:cut])
        put('path',pl,.25,.4)
        if nk:
            oldx,oldy,vm=x[-nk:],y[-nk:],mask[-nk:]
            v=virtual(ag.pi_optim,combined,s)
            q=eval_virtual(pi,params,v,oldx,True)
            val=(fy(q,oldy)*vm).sum(1)/vm.sum(1)
            with torch.no_grad():
                direct=(fy(pi(oldx),oldy)*vm).sum(1)/vm.sum(1)
                diff=val.detach()-direct
                idx=diff.topk(min(nk,4)).indices
                metrics['interference']=diff[idx].mean()
            put('K',.5*val[idx].mean()+.5*val[:4].mean(),.5,.6)
    # Shadow ablations share the full update's inputs and Adam moments, and are never applied.
    if diag:
        with torch.no_grad():
            probe=torch.cat([px,x[:,0]],0) if teach is not None else px
            pre=pi(probe).tanh()
            def shadow(gs):return eval_virtual(pi,params,virtual(ag.pi_optim,gs,s),probe,False).tanh()
            check=shadow(combined)
            variants={t:shadow(list(torch._foreach_sub(combined,g))) for t,g in dict(terms,world_value=baseg).items()}
            before=[q.detach().clone() for q in params]
    for p,g in zip(params,combined):p.grad=g
    other=ag.optim.param_groups[0]['params']
    metrics['gradW']=nn.utils.clip_grad_norm_(other,20.)
    metrics['gradP']=nn.utils.clip_grad_norm_(params,20.)
    # One transaction at the common version. The optimizers are disjoint.
    ag.optim.step();ag.pi_optim.step()
    with torch.no_grad():
        m.actor_update_count.add_(1);m.soft_update_target_Q();ag.soft_update_cost()
        m.target_task_values.params.lerp_(m.task_values.params.data,ag.cfg.tau)
        if diag:
            post=pi(probe).tanh()
            metrics['shadow_error']=(post-check).abs().max()
            metrics['change']=(post-pre).abs().mean()
            metrics['delta_head'],metrics['delta_enc']=vecnorm(torch._foreach_sub(params,before),n).unbind()
            for t,b in variants.items():metrics[t+'_effect']=(b-post).abs().mean()
            if teach is not None:
                pos=len(px)
                for label,count in zip(['N','R','K'],lens):
                    if count>0:
                        tar=y[pos-len(px):pos-len(px)+count,0]
                        metrics[label+'_gain']=(abs(pre[pos:pos+count]-tar)-abs(post[pos:pos+count]-tar)).mean()
                    pos+=count
    metrics={key:v.detach().float().reshape(()) for key,v in metrics.items()}
    return metrics,ids,lens
