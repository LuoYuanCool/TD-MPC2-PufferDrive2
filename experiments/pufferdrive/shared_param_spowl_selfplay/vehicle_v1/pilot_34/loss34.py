"""Pilot34. Original stochastic actor graph, dynamic loss terms outside graph capture."""
from setup34 import *
from clock34 import tick
from calibrate34 import gate
from pilot34_core import dual_step,context
from C_v9.cv9_model import PHYSICAL,valid_actor_states,task_target,targets,ensemble_ce,errors,options,mc_targets,task_error,outcome_loss
from torch.optim import _functional as optimfun
from motion34 import point_loss,response_loss
from contextlib import contextmanager
from phase34 import stage,D_END
def norm(gs):return torch.stack(torch._foreach_norm(list(gs))).norm()
def vec(gs):return torch.cat([g.detach().flatten() for g in gs])
def cosine(a,b):return (a@b)/(a.norm()*b.norm()).clamp_min(1e-25)
def grads(loss,params,retain=False):
    return list(torch.autograd.grad(loss,params,retain_graph=retain))
@contextmanager
def freeze(ps):
    try:
        for p in ps:p.requires_grad_(False)
        yield
    finally:
        for p in ps:p.requires_grad_(True)
def mu(model,z):
    return model._pi(z).chunk(2,-1)[0]
class BackwardGraph:
    """Capture gradient production only. Auxiliary gradients, clipping, Adam and clocks stay outside."""
    def __init__(self):self.graph=None
    def run(self,fn,args,ps):
        if self.graph is None:
            self.args=tuple(t.clone() for t in args)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out=fn(*self.args)
                self.grads=[p.grad for p in ps]
        else:
            for x,y in zip(self.args,args):x.copy_(y)
        self.graph.replay()
        for p,g in zip(ps,self.grads):p.grad=g
        return self.out
@torch.no_grad()
def shadow(opt,ps,gs):
    # Counterfactual Adam writes on cloned parameters/moments only.
    lookup={id(p):i for i,p in enumerate(ps)};new=[p.detach().clone() for p in ps]
    for g in opt.param_groups:
        ix=[lookup[id(p)] for p in g['params'] if id(p) in lookup]
        if not ix:continue
        st=[opt.state.get(ps[i],{}) for i in ix]
        def buf(name):
            return [e[name].clone() if e else torch.zeros_like(new[i]) for i,e in zip(ix,st)]
        steps=[e['step'].clone() if e else torch.zeros((),device=new[i].device if g['capturable'] or g['fused'] else 'cpu') for i,e in zip(ix,st)]
        assert not g['amsgrad']
        optimfun.adam([new[i] for i in ix],[gs[i] for i in ix],buf('exp_avg'),buf('exp_avg_sq'),[],steps,
           foreach=g['foreach'],capturable=g['capturable'],fused=g['fused'],amsgrad=False,beta1=g['betas'][0],beta2=g['betas'][1],
           lr=g['lr'],weight_decay=g['weight_decay'],eps=g['eps'],maximize=g['maximize'])
    return new
@torch.no_grad()
def substitute(ps,values,call):
    now=[p.detach().clone() for p in ps]
    try:
        torch._foreach_copy_(ps,values)
        return call()
    finally:torch._foreach_copy_(ps,now)

def tensor(a,dev):return torch.as_tensor(a,device=dev)
def wm_readout_loss(head,p_nom,z_pred0,z_pred1,z_real0,z_real1,valid):
    def read(z):return head(torch.cat((p_nom.detach(),z),-1))[...,:2].tanh()
    with torch.no_grad():y=read(z_real1)-read(z_real0)
    pred=read(z_pred1)-read(z_pred0)
    loss=F.smooth_l1_loss(pred,y,reduction='none',beta=.1).mean(-1)
    return (loss*valid).sum()/valid.sum().clamp_min(1)
def dynamics(m,data):
    root,seq,real,ok=data
    with torch.no_grad():
        y=m.encode(real,None)
        z=m.encode(root,None).unsqueeze(1).expand(-1,2,-1)
    future=[]
    for i in range(3):
        z=m.next(z,seq[:,:,i],None)
        if i!=1:future.append(z)
    pred=torch.stack(future,2)
    return pred,y
def f_terms(m,data):
    # Equivalent to the two p31_fast.response_d losses plus common-physical-context readout.
    pred,y=dynamics(m,data)
    with torch.no_grad():truth=mu(m,y).tanh()
    u=mu(m,pred);a=u.tanh();ok=data[3];n=len(ok)
    h=response_loss(a[:,0],a[:,1],truth[:,0],truth[:,1],ok[...,None].expand(-1,-1,2))
    w=ok[:,None,:,None].expand(-1,2,-1,1).reshape(n,4,1)
    level=point_loss(u[...,:1].reshape(n,4,1),truth[...,:1].reshape(n,4,1),w)
    p0=y[:,0,:,:4].reshape(-1,4)
    e=[v[:,j,:,4:].reshape(-1,544) for v in (pred,y) for j in range(2)]
    scene=wm_readout_loss(m._pi,p0,*e,ok.reshape(-1))
    return dict(F_response=h,F_level=level,F_scene=scene)
def episode(m,read,z,head,delta,mask,first=None):
    # [...,role,state]. No access to logged future observations, survival or label.
    c=context(z[...,:4],z[...,547:548]);alive=torch.ones_like(c[...,:1])
    features=[z,c]
    for t in range(3):
        center=first if t==0 and first is not None else head(z)[...,:2].tanh()
        a=(center+delta).clamp(-1.,1.)
        if t==0:a0=a
        features.append(alive*a)
        pn=read(z,a)[1][...,:1]
        z=m.next(z,a,None)
        alive=alive*pn*(z[...,547:548]>0)
        features.append(alive*z)
    features.append(alive*context(z[...,:4],z[...,547:548]))
    return m.outcome34(torch.cat(features,-1),mask[...,None]),a0
def historical(m,read,X,sources):
    predictions=[]
    z=m.encode(X['root'],None)
    # The branch generator is pinned to its raw packet version including K.
    for sl,gen in zip([slice(i,i+len(z)//len(sources)) for i in range(0,len(z),len(z)//len(sources))],sources.values()):
        first=gen(X['root'][sl]).tanh().unsqueeze(1)
        zd=z[sl,None].expand(-1,2,-1,-1)
        y,_=episode(m,read,zd,gen.head,X['delta'][sl],X['mask'][sl,None],first)
        predictions.append(y)
    return torch.cat(predictions,0)
def difference(pred,Y):
    a=Y[:,0]-Y[:,1];d=pred[:,0]-pred[:,1]
    true=a[:,:2].sum(-1);p=d[:,:2].sum(-1)
    rank=F.softplus(-true.sign()*p/.5);mask=(true!=0).float()
    loss=F.smooth_l1_loss(d,a)+.5*(mask*rank).sum()/mask.sum().clamp_min(1)
    return loss,true,p
def behavior(pi,x):
    u=pi(x['x']);p,q=u.chunk(2);a,b=x['a'].chunk(2)
    axis=F.one_hot(x['ax'],2).bool()
    point=point_loss(p[:,None],a[:,None],(axis&(x['fam']==0)[:,None])[:,None])
    resp=response_loss(p.tanh()[:,None],q.tanh()[:,None],a[:,None],b[:,None],(axis&(x['fam']==2)[:,None])[:,None])
    return dict(E_new=point,E_response=resp)
def rms(store,name,n):
    v=n.detach().square()
    if name not in store:store[name]=v.clone()
    else:
        prev=store[name]
        prev.copy_(torch.where(v>0,torch.where(prev>0,prev*.99+v*.01,v),prev))
    return store[name].sqrt()
def normalized(ps,items,mem,base_name,coef,metrics):
    base=[p.grad for p in ps]
    total=norm(base);ref=rms(mem['rms'],base_name,total)
    metrics[base_name]=total;metrics[base_name+'_rms']=ref
    parts={}
    for name,gs in items.items():
        mag=norm(gs);den=rms(mem['rms'],name,mag)
        scale=coef[name]*ref/(den+1e-8)*(den>1e-8)
        add=list(torch._foreach_mul(gs,scale))
        parts[name]=add
        metrics.update({name+'_grad':mag,name+'_rms':den,name+'_scale':scale,name+'_added':norm(add)})
    merged=base
    for part in parts.values():merged=torch._foreach_add(merged,part)
    for q,v in zip(ps,merged):q.grad=v
    metrics[base_name+'_delta']=norm(torch._foreach_sub(merged,base))
    return parts
@torch.no_grad()
def optimize(opt,params,groups,metrics,tag,probe,clip):
    # One global clip and Adam. Off-path Adam copies only at the packet probe.
    plans={}
    if probe:
        for group,(ps,parts) in groups.items():
            plans[group]=([p.detach().clone() for p in ps],{})
            for name,part in parts.items():
                if not float(norm(part)):continue
                alt=torch._foreach_sub([p.grad for p in ps],part)
                replace={id(p):g for p,g in zip(ps,alt)}
                alt_norm=norm([replace.get(id(p),p.grad) for p in params if p.grad is not None])
                alt_g=torch._foreach_mul(alt,(clip/(alt_norm+1.e-6)).clamp(max=1.))
                plans[group][1][name]=shadow(opt,ps,alt_g)
    grad=nn.utils.clip_grad_norm_(params,clip,foreach=True)
    metrics[tag+'_norm']=grad
    for group,(ps,parts) in groups.items():
        for name in parts:metrics[name+'_clipped']=metrics[name+'_added']*(clip/(grad+1.e-6)).clamp(max=1.)
    opt.step();opt.zero_grad(set_to_none=True)
    if probe:
        for group,(ps,parts) in groups.items():
            before,alts=plans[group]
            metrics[group+'_adam']=norm(torch._foreach_sub(ps,before))
            for name,vals in alts.items():metrics[name+'_written']=norm(torch._foreach_sub(ps,vals))
    return plans
def matrix(X,u,rows):
    # Same algebra as point_rows/response_rows with fixed [32,517,2], no dynamic indexing.
    f=rows['fam'];valid=f>=0;axis=F.one_hot(rows['ax'],2).to(X)
    mask=F.one_hot(f.clamp_min(0),3).to(X)*valid[:,None]
    n=mask.sum(0)
    p,q=u[:32],u[32:64];a,b=rows['a'].chunk(2)
    width=(f==1)[:,None]*u.new_tensor([.15,.06])
    target=torch.maximum(a-width,torch.minimum(a+width,p.tanh()))
    dp=torch.where((p.tanh()-a).abs()>width,target.clamp(-.995,.995).atanh()-p,0.)
    dr=a.clamp(-.995,.995).atanh()-b.clamp(-.995,.995).atanh()-(p-q)
    raw=(torch.where((f==2)[:,None],.2*dr,.25*dp)*axis).sum(-1).clamp(-.12,.12)
    D=X[:32]-X[32:64]*(f==2)[:,None]
    w=mask@torch.sqrt(u.new_tensor([1.,1.,.5])/n.clamp_min(1))
    return D[:,:,None]*axis[:,None,:]*w[:,None,None],raw*w,mask
@torch.no_grad()
def joint(pi,bank,x,metrics,probe):
    obs=torch.cat([x['x'],bank.dx]);X,u=pi.parts(obs);u=u[:,:2]
    Q,b,mask=matrix(X,u,x)
    # Only true point states, response states and fixed drift probes can constrain the radius.
    valid=torch.cat((x['fam']>=0,x['fam']==2,torch.ones(len(bank.dx),device=X.device,dtype=torch.bool)))
    ref=X*valid[:,None]
    delta,r=dual_step([(Q,b)],ref)
    K=pi.head.K;old=K.clone();K.add_(delta)
    actual=K-old;v=pi(obs)
    # Two full FP32 dot products can lose digits when subtracted. Account for both
    # magnitudes, check the exact rounded write separately and retain raw errors.
    err=((v-u)-X@actual).abs()
    size=X.abs()@(old.abs()+K.abs())+u.abs()+v.abs()
    metrics.update(K_write_error=(K-(old+delta)).abs().amax(),
                   K_rounding=(X@(actual-delta)).abs().amax(),
                   K_forward_ratio=(err/(2.e-5+16.*torch.finfo(torch.float32).eps*size)).amax())
    da=(v.tanh()-u.tanh()).abs()*valid[:,None]
    metrics.update(K_delta=actual.norm(),K_norm=K.norm(),K_bound=(ref@delta).abs().max(),
                   K_error=((v-u)-X@delta).abs().max(),K_long=da[:,0].max(),K_turn=da[:,1].max(),
                   drift_d=torch.quantile(v[64:,0]-bank.du[:,0],.5),K_rhs=b.norm(),K_residual=r.norm())
    for j,n in enumerate(['new','old','response']):
        w=mask[:,j];metrics[n+'_rows']=w.sum();metrics[n+'_nz']=((b!=0)*w).sum()
        metrics[n+'_rhs']=(b*w).norm();metrics[n+'_after']=(r*w).norm()
        if probe:
            l=1.-w
            ablated,_=dual_step([(Q*l[:,None,None],b*l)],ref)
            metrics[n+'_K_effect']=(ablated-delta).norm()
            metrics[n+'_action_effect']=((u+X@ablated).tanh()-v.tanh()).abs().mul(valid[:,None]).max()
            metrics[n+'_without_drift']=((ref[:32]@ablated).norm(dim=-1)*w).sum()/w.sum().clamp_min(1.)
            metrics[n+'_with_drift']=((ref[:32]@actual).norm(dim=-1)*w).sum()/w.sum().clamp_min(1.)
    # Immutable binary before / after solve. Gate is transacted independently.
    with (J/'logs/K.f32').open('ab') as file:file.write(torch.stack((old,K)).cpu().numpy().tobytes())
class Step:
    def __init__(self,learner,pi,ordinary,baseline):
        self.lr=learner;self.agent=ag=learner.agent;self.pi=pi;self.ordinary=ordinary
        self.enc=list(ag.model._encoder.parameters())
        self.dyn=list(ag.model._dynamics.parameters());self.task=list(ag.model.task_values.parameters())
        self.actor=list(learner.pi_params)
        self.wm=[p for g in ag.optim.param_groups for p in g['params']]
        self.baseline=baseline
        self.graphW=BackwardGraph();self.graphA=BackwardGraph()
        self.capturable=True;self.after=48
    def world(self, obs, action, reward, packed, task=None, outcome=None, probe=False):
        ag = self.agent
        reached, _truncated, cost, time_limit = packed[..., :4].split(1, dim=-1)
        done_value = reached.bool() | time_limit.bool()
        valid = valid_actor_states(done_value)[:-1]
        with torch.no_grad():
            next_z = ag.model.encode(obs[1:], task)
            next_a, _ = ag.model.pi(next_z, task)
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
            z = ag.model.next(z, a, task)
            path.append(z)
        zs = torch.stack(path)
        rho = ag.cfg.rho ** torch.arange(ag.cfg.horizon, device=ag.device)
        mask = valid.squeeze(-1)

        def weighted(err):
            per_step = torch.where(mask, err, 0).sum(-1) / mask.sum(-1).clamp_min(1)
            return (rho * per_step).mean()

        consistency = weighted((zs[1:, ..., 4:4+PHYSICAL] - next_z[..., 4:4+PHYSICAL]).square().mean(-1))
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
        loss=loss+ag.cfg.value_coef*combined
        loss.backward()
        return loss.detach(),consistency.detach(),combined.detach()
    def actor_grad(self,z,packed,lam,d):
        (r,p),_,_,local,_=self.lr.objectives(z,packed)
        loss=(r+lam*(p-d))/(1.+lam)
        if getattr(self.agent,'trace34',False):
            ag=self.agent
            a0,sg,drive,pred=ag.h3
            self.main_temporal=[grads(q.sum(),[a0],True)[0].norm() for q in (sg,drive,pred,ag.last_reward,p)]
            del ag.h3,ag.last_reward
        loss.backward()
        valid,a,info=local[:3]
        # Graph outputs on CUDA replay, not a Python counter during capture.
        n=valid.sum().clamp_min(1)
        entropy=(info['scaled_entropy'].detach()*valid).sum()/n
        sat=((a.detach().abs()>.95)&valid).sum((0,1))/n
        return loss.detach(),r.detach(),p.detach(),entropy,sat[0],sat[1],n
    def call(self,s,batch,outcome,bank):
        ag=self.agent;m=ag.model;lr=self.lr
        obs,actions,rew,packed,task,*_=batch
        ti=tick(s);k=bank.k;check=s==k+1
        assert ti.packet_start==k and task is None and obs.shape==(4,256,1126)
        bp=m._pi.net[0].B;bf=m._dynamics.net[0].B;aux=list(m.outcome34.parameters())
        metrics={};row=dict(step=s,stage=stage(s),packet_start=k,cursor=ti.cursor,
            mc=int(outcome is not None),batch=256,lr=ag.pi_optim.param_groups[0]['lr'],probe=int(check),w=bank.mem['w'])
        x,pairs=bank.sample(s)
        row.update(group_refresh=int(bank.g['start']==s),pair_count=len(pairs),drift_n=len(bank.dx),
            solve_rows=int((x['fam']>=0).sum()),joint_pairs=sum(len(p['cars'])>1 for p in pairs),
            flip=sum(p['kind']=='flip' for p in pairs),incident=sum(p['kind']=='incident' for p in pairs))
        before=vec(self.actor);wold=vec(self.dyn)
        with torch.no_grad():init_action=self.pi(bank.dx).tanh()
        if outcome is not None:lr.joint_count+=1
        m.eval()
        if self.capturable and s>self.after and outcome is None:
            vals=self.graphW.run(self.world,(obs,actions,rew,packed),self.wm)
            row['wg']=1
        else:
            vals=self.world(obs,actions,rew,packed,task,outcome)
            row['wg']=0
        metrics.update(world_loss=vals[0],consistency=vals[1],task_loss=vals[2])
        m.eval()
        ce,ns,nw=self.ordinary.loss(ag,bank,s)
        row.update(ordinary=ns,raw_ce=nw)
        if ce is not None:
            cg=grads(ce,self.task);torch._foreach_add_([p.grad for p in self.task],cg)
            metrics.update(ce=ce.detach(),ce_grad=norm(cg))
        metrics['BF_grad']=bf.grad.norm()
        clip=ag.cfg.grad_clip_norm
        with freeze(self.actor):
            yh=historical(m,lr.online.read,x,bank.sources)
            pair_loss,net,pred=difference(yh,x['Y'])
            allg=grads(pair_loss,self.enc+self.dyn+aux)
            ne,nf=len(self.enc),len(self.dyn)
            eg,fg,hg=allg[:ne],allg[ne:ne+nf],allg[ne+nf:]
            for p,g in zip(aux,hg):p.grad=g
            metrics.update(pair_loss=pair_loss.detach(),outcome_grad=norm(hg),direction_hits=((net*pred.detach())>0).sum(),
                           response_h1=x['ok'][:,0].sum(),response_h3=x['ok'][:,1].sum())
            eparts=dict(E_pair=eg);fparts=dict(F_pair=fg)
            # The role-0 real sequence and post-intervention observations are never passed to the outcome MLP.
            fdata=(x['root'][:,0],x['seq'],x['real'],x['ok'])
            for pars,terms,parts in [(self.enc,behavior(self.pi,x),eparts),(self.dyn,f_terms(m,fdata),fparts)]:
                for idx,(key,L) in enumerate(terms.items()):
                    parts[key]=grads(L,pars,idx+1<len(terms));metrics[key+'_loss']=L.detach()
        assert not any(p.grad is not None for p in self.actor)
        co=dict(E_pair=.03,E_new=.03,E_response=.03,F_pair=.1,F_response=.1,F_level=.02,F_scene=.02)
        groups={'O':(aux,{})}
        for name,ps,parts in [('E',self.enc,eparts),('F',self.dyn,fparts)]:
            groups[name]=(ps,normalized(ps,parts,bank.mem,name+'_base',co,metrics))
        metrics['query_grad']=self.pi.e.query.weight.grad.norm()
        plans=optimize(ag.optim,self.wm,groups,metrics,'wm',check,clip)
        row.update(wm_commit=1,pair_step=int(len(pairs)>0))
        metrics['F_actual']=(vec(self.dyn)-wold).norm()
        with torch.no_grad():
            if check:
                def fprobe():
                    h=historical(m,lr.online.read,x,bank.sources)
                    v,real=dynamics(m,fdata)
                    return torch.stack([difference(h,x['Y'])[0],((v-real).square().mean(-1)*x['ok'][:,None]).sum()/(x['ok'].sum()*2).clamp_min(1.)])
                loss_after,err_after=fprobe()
                metrics.update(pair_after=loss_after,successor_after=err_after)
                for name,group in plans['F'][1].items():
                    l,e=substitute(self.dyn,group,fprobe)
                    metrics[name+'_loss_without']=l;metrics[name+'_state_without']=e
                for name,group in plans['E'][1].items():
                    a=substitute(self.enc,group,lambda:self.pi(x['x']).tanh())
                    metrics[name+'_action']=(a-self.pi(x['x']).tanh()).abs().max()
            z=m.encode(obs,None)
            refz=m.encode(x['root'],None)
            world_action=self.pi(bank.dx).tanh()
            metrics['E_action']=(world_action-init_action).abs().max()
        lr.online.update(z[...,4:],actions,packed,rew)
        row['readout_commit']=int(lr.online.updates==s)
        m.train();m.target_task_values.eval();m.target_cost_values.eval()
        pid=lr.pid.step()
        lam=lr._lam_buf.fill_(pid['lambda_eff']).detach()
        budget=lr._d_buf.fill_(pid['d_k']).detach()
        row.update(lam=pid['lambda_eff'],budget=pid['d_k'])
        ag.trace34=check
        with torch.random.fork_rng(devices=[ag.device]):
            rng=lr.imagination_rng
            torch.cuda.set_rng_state(rng,ag.device)
            if self.capturable and s>self.after and not check:
                loss,r,p,ent,satl,satt,nvalid=self.graphA.run(self.actor_grad,(z,packed,lam,budget),self.actor)
                row['ag']=1
            else:
                loss,r,p,ent,satl,satt,nvalid=self.actor_grad(z,packed,lam,budget)
                row['ag']=0
            lr.imagination_rng=torch.cuda.get_rng_state(ag.device)
        metrics.update(actor_loss=loss,main_reward_loss=r,risk=p,Bpi_grad=bp.grad.norm(),scale=ag.scale.value.reshape(()))
        metrics.update(entropy=ent,sat_long=satl,sat_turn=satt,valid=nvalid)
        assert not any(p.grad is not None for p in self.wm)
        m.eval()
        row.update(main3=int(lr.h==3 and lr.which==(True,True)),entropy_calls=int(ent.numel()==1))
        if check:
            for v,g in zip(('goal3','q3','risk3','reward3','risk_all'),self.main_temporal):metrics['main_'+v+'_first']=g
            ag.trace34=False
        with freeze(self.dyn+aux):
            mask=x['mask'];valid=(net!=0).float()
            current,a0=episode(m,lr.online.read,refz,m._pi,torch.zeros_like(x['delta'][:,0]),mask)
            with torch.no_grad():
                reference=historical(m,lr.online.read,x,bank.sources)[:,0]
            gap=current-reference
            value=gap[:,0]+gap[:,1]-gap[:,2]
            L=-(value*valid).sum()/valid.sum().clamp_min(1.)
            if check:
                metrics['dir3_unmasked_first']=grads(value.sum(),[a0],True)[0].norm()
                metrics['dir3_unmasked_technical']=norm(grads(-value.mean(),self.actor,True))
            g1=grads(L,self.actor)
        metrics['deterministic_loss']=L.detach()
        assert not any(p.grad is not None for p in self.wm)
        dparts=normalized(self.actor,dict(dir3=g1),bank.mem,'main',dict(dir3=bank.mem['w']),metrics)
        adams=optimize(ag.pi_optim,self.actor,{'A':(self.actor,dparts)},metrics,'pi',check,clip)
        row.update(pi_commit=1,dir3_calls=int(len(value)==len(pairs)),dir3_valid=row['flip'])
        with torch.no_grad():
            a=self.pi(bank.dx).tanh()
            if check and 'dir3' in adams['A'][1]:
                alt=substitute(self.actor,adams['A'][1]['dir3'],lambda:self.pi(bank.dx).tanh())
                metrics['dir3_action']=(alt-a).abs().max()
            metrics.update(pi_change=(vec(self.actor)-before).norm(),pi_action=(a-world_action).abs().max(),
                adam_long=(a-init_action)[:,0].abs().max(),adam_turn=(a-init_action)[:,1].abs().max())
        joint(self.pi,bank,x,metrics,check)
        row.update(joint_solve=1,drift_step=1)
        flat=torch.stack([q.detach().reshape(()) for q in metrics.values()])
        row.update(zip(metrics,flat.tolist()))
        assert all(maths.isfinite(row[v]) for v in metrics),(s,row)
        row.update(dir3_applied=int(row['main_delta']>0 and row['dir3_added']>0))
        assert row['K_write_error']==0 and row['K_forward_ratio']<=1. and row['K_bound']<=.10002 and row['solve_rows']>0
        if check:
            row.update(count=int(m.actor_update_count)+1,pid=lr.pid.total['n'],rd=lr.online.updates,entropy_coef=ag.cfg.entropy_coef,
                       root=lr.objectives.__func__.__module__,bptt=lr.which,imagine_h=lr.h)
            assert row['count']==row['pid']==row['rd']==s
            if s==1:
                for key,opt in [('wm',ag.optim),('pi',ag.pi_optim)]:
                    assert len(opt.state)==sum(len(g['params']) for g in opt.param_groups)
                    assert all(int(t['step'])==1 for t in opt.state.values())
                    row[key+'_adam']=1
                assert row['valid'] and row['main_goal3_first']>0 and row['main_risk_all_first']>0
                assert min(row[n] for n in ['A_adam','F_adam','E_adam','O_adam','outcome_grad','dir3_unmasked_technical'])>0
        gate(self.pi,bank,row)
        with torch.no_grad():
            m.lagrange_multiplier.copy_(lam)
            m.actor_update_count.add_(1);m.soft_update_target_Q();ag.soft_update_cost()
            m.target_task_values.params.lerp_(m.task_values.params.data,ag.cfg.tau)
        return row
    @torch.no_grad()
    def validate(self,bank):
        held=bank.held;true=[];pred=[]
        if held:
            x={n:tensor(np.stack([q[n] for q in held]),self.agent.device) for n in ('root','delta','mask','Y')}
            y=historical(self.agent.model,self.lr.online.read,x,{bank.k:bank.sources[bank.k]})
            _,a,b=difference(y,x['Y'])
            true=a.tolist();pred=b.tolist()
        def hit(sign):
            v=[int(x*y>0) for x,y in zip(true,pred) if sign*x>0]
            return dict(n=len(v),hits=sum(v),p=(sum(v)+8)/(len(v)+16))
        pos,neg=hit(1),hit(-1)
        n,h=pos['n']+neg['n'],pos['hits']+neg['hits']
        imbalance=max(pos['n'],neg['n'])>n*.75
        p=.5*(pos['p']+neg['p']) if imbalance else (h+8)/(n+16)
        w=.05+.20*max(0.,min(1.,(p-.50)/.15))
        bank.mem['w']=w
        return dict(k=bank.k,valid=n,hits=h,positive=pos,negative=neg,imbalanced=imbalance,
                   majority=max(pos['n'],neg['n'])/n if n else None,truth=true,prediction=pred,p=p,next_w=w)
