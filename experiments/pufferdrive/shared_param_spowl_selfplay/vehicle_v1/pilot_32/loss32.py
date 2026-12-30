"""Native main update + every-step, real all-car branches and joint behavior retention."""
from setup32 import *
import ops32,roles32
from contextlib import contextmanager
from C_v9.cv9_model import PHYSICAL,valid_actor_states,task_target,targets,ensemble_ce,errors,options,mc_targets,task_error,outcome_loss
D_END=226224
def stage(s):
    return next(name for n,name in [(100000,'common'),(D_END,'D'),(310000,'T1'),(330000,'R0'),(350000,'R0-LR')] if s<=n)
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
def add_cap(gs,params,q,tag,metrics):
    base=[p.grad for p in params]
    g=norm(gs);b=norm(base)
    scale=(q*b/g.clamp_min(1.e-25)).clamp(max=1.)
    metrics.update({tag+'_main':b,tag+'_raw':g,tag+'_cos':cosine(vec(gs),vec(base)),tag+'_scale':scale,tag+'_grad':g*scale})
    return list(torch._foreach_mul(gs,scale))
def apply(opt,ps,items,clip,tag,metrics):
    for name,(group,g) in items.items():
        torch._foreach_add_([p.grad for p in group],g)
        metrics[name+'_added']=norm(g)
    metrics[tag+'_merged_norm']=nn.utils.clip_grad_norm_(ps,clip,foreach=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
def group_terms(mu, teacher, frame_weight, tau=.20):
    """[group,role,time,axis] tensors. Same-scene synchronized windows.
    Include only active roles, with explicit weights for valid action coordinates.
    Use a stable excess loss per role, then a smooth maximum per group.
    """
    import torch
    import torch.nn.functional as F
    w=frame_weight.detach().expand_as(mu).float()
    u=torch.where(w>0,mu.float(),0.)
    y=torch.where(w>0,teacher.detach().float().clamp(-1,1),0.)
    p=(1+y)/2
    # Bernoulli KL. Its logit derivative wrt the pre-tanh mu equals tanh(mu)-y.
    residual=(p*F.softplus(-2*u)+(1-p)*F.softplus(2*u)+torch.xlogy(p,p)+torch.xlogy(1-p,1-p)).clamp_min(0.)
    n=w.sum((-2,-1))
    L=(w*residual).sum((-2,-1))/n.clamp_min(1e-8)
    m=n>0
    nr=m.sum(-1)
    Q=tau*(torch.logsumexp((L/tau).masked_fill(~m,-1e4),dim=-1)-nr.clamp_min(1).float().log())
    return torch.where(nr>0,Q,0.)

def gain(pi,g,stage,only_new=False):
    x,y,w,c,fresh=g
    if stage=='head':
        with torch.no_grad():z=torch.cat((state_from_obs(x),pi.e(x)),-1)
        u=pi.head(z).chunk(2,-1)[0]
    else:u=pi(x)
    q=group_terms(u,y,w)
    eligible=(w.sum((1,2,3))>0).float()
    if only_new:eligible=eligible*fresh
    return (q*c*eligible).sum()/eligible.sum().clamp_min(1)
def retention(pi,h):
    x,y,bad,valid,mask=h
    u=pi(x);membership=torch.eye(16,device=u.device)[:,None,:].expand(16,4,16).reshape(64,16)
    widths=torch.cat((torch.full_like(y[...,:1],.15),torch.full_like(y[...,:1],.06)),-1)
    ordinary=ops32.hold(u.reshape(-1,2),y.reshape(-1,2),widths.reshape(-1,2),membership*valid.reshape(64,1))
    crit=roles32.critical_hold(u,y,bad,mask)
    return ordinary+.1*crit,ordinary,crit
def trace3(ag,read,z,a=None):
    m=ag.model;events=[];clocks=[];states=[];controls=[]
    for t in range(3):
        v=mu(m,z).tanh() if a is None else a[:,t]
        controls.append(v)
        _,e=read(z,v)
        events.append(e)
        z=m.next(z,v,None);states.append(z);clocks.append(ag.before_deadline(z)[:,0])
    e=torch.stack(events,1)
    score=ops32.score3(e[:,:,1],e[:,:,0],torch.stack(clocks,1),m.tail32(z))
    return score,e,torch.stack(states,1),controls
def forecast(ag,read,br,probe=False):
    x,a,event,v,w,y,tx,ty=br;m=ag.model
    z=m.encode(x[:,:,0].flatten(0,1),None)
    score,e,p,_=trace3(ag,read,z,a.flatten(0,1))
    score=score.view(-1,2)
    full=v[:,:,2];pair=full.prod(1)
    # The second side is empty ONLY for ordinary, single C windows. No partial pair counts.
    single=full[:,0]*(1.-v[:,1,0])
    flip=pair*(y[:,0]!=y[:,1])
    absolute=((score-y).square().mean(1)*pair).sum()/pair.sum().clamp_min(1)
    pure=((score[:,0]-y[:,0]).square()*single).sum()/single.sum().clamp_min(1)
    both=ops32.outcome_pair(score,y,pair)
    branch=both-absolute+(absolute*pair.sum()+pure*single.sum())/(pair.sum()+single.sum()).clamp_min(1)
    # Real truncated traces train observed transitions and events, not a padded S3.
    with torch.no_grad():
        truth=m.encode(x[:,:,1:].flatten(0,1),None)
    err=(p[...,4:516]-truth[...,4:516]).square().mean(-1)
    cons=(err*w.flatten(0,1)).sum()/w.sum().clamp_min(1)
    early=v*(1.-pair-single)[:,None,None]
    observed=-e.clamp_min(1.e-8).log().gather(2,event.flatten(0,1).unsqueeze(-1)).squeeze(-1)
    evt=(observed*early.flatten(0,1)).sum()/early.sum().clamp_min(1)
    tail=m.tail32(m.encode(tx,None)).flatten()
    tail_bce=F.binary_cross_entropy_with_logits(tail,ty)
    total=.2*(branch+evt)+.2*tail_bce+.5*cons
    metrics=dict(pair_n=pair.sum(),single_n=single.sum(),flips=flip.sum(),early_events=early.sum(),
         pair_abs=absolute,pure_abs=pure,ranking=(both-absolute)*2,branch_cons=cons,partial_ce=evt,tail_bce=tail_bce,
         abs_signal=(((score-y)*(pair[:,None]+single[:,None]*full)).norm()),
         rank_signal=((torch.sigmoid(-4*(score[:,1]-score[:,0])*(y[:,1]-y[:,0]))*flip).norm()))
    if probe:
        probe_p=m._dynamics.net[0].B
        for name,l in [('pairF',absolute),('pureF',pure),('rankF',both-absolute),('consF',cons)]:
            metrics[name]=grads(l,[probe_p],True)[0].norm()
        metrics['tail_bce_grad']=grads(tail_bce,[m.tail32[-1].weight],True)[0].norm()
    return total,{k:v.detach() for k,v in metrics.items()}
class Graph:
    """Static FP32 auxiliary kernels. No sampling, RNG, Adam or counters inside."""
    def __init__(self):self.g=None
    def run(self,enabled,fn,*args):
        if not enabled:return fn(*args)
        if self.g is None:
            self.x=tuple(a.detach().clone() for a in args)
            self.g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):self.out=fn(*self.x)
        else:
            for x,y in zip(self.x,args):x.copy_(y)
        self.g.replay()
        return self.out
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
        self.blocks=(tuple(self.enc),tuple(self.actor))
        assert set(self.actor)==set(pi.head.parameters()) and set(self.enc)==set(pi.e.parameters())
        self.tails=list(ag.model.tail32.parameters())
        self.ext=self.enc+self.dyn+self.tails
        self.pre=Graph();self.post=Graph();self.auxW=Graph();self.auxP=Graph()
        self.trace=False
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
        if self.trace:
            ag=self.agent
            a0,sg,drive,pred=ag.h3
            self.main_temporal=torch.stack([grads(q.sum(),[a0],True)[0].norm() for q in (sg,drive,pred)])
            del ag.h3
        loss.backward()
        valid,a,info=local[:3]
        # Graph outputs on CUDA replay, not a Python counter during capture.
        n=valid.sum().clamp_min(1)
        entropy=(info['scaled_entropy'].detach()*valid).sum()/n
        sat=((a.detach().abs()>.95)&valid).sum((0,1))/n
        return loss.detach(),r.detach(),p.detach(),entropy,sat[0],sat[1],n
    @torch.no_grad()
    def before(self,*h):
        return tuple(tuple(p.detach().clone() for p in b) for b in self.blocks),retention(self.pi,h)[0],self.pi(h[0]).tanh()
    def correct(self,*args):
        old=args[:len(self.enc)+len(self.actor)]
        before=args[len(old)];g=args[len(old)+1:len(old)+6];h=args[-5:]
        old=(old[:len(self.enc)],old[len(self.enc):])
        after,ordinary,critical=retention(self.pi,h)
        new=gain(self.pi,g,'both',True)
        with torch.no_grad():
            proposed=tuple(tuple(p.detach().clone() for p in b) for b in self.blocks)
        d=ops32.correct(self.blocks,old,before,after,new)
        with torch.no_grad():
            end,plain,crit=retention(self.pi,h)
            ds=[norm(torch._foreach_sub(b,z)) for b,z in zip(self.blocks,proposed)]
            d.update(final=end,Rband=ordinary.detach(),Rcrit=critical.detach(),Rcrit_final=crit,enc_pull=ds[0],head_pull=ds[1],
                anchor_states=h[3].sum(),critical_states=h[4].sum(),fresh_loss=new.detach())
        return d
    def world_aux(self,*args):
        br=args[:8];g=args[8:]
        f,m=forecast(self.agent,self.lr.online.read,br,self.trace)
        gs=grads(f,self.ext)
        with freeze(self.actor):
            l=gain(self.pi,g,'enc')
            dg=grads(l,self.enc)
        m.update(forecast=f.detach(),branch_grad=norm(gs),branch_F_grad=norm(gs[len(self.enc):-len(self.tails)]),
                 tail_grad=norm(gs[-len(self.tails):]),EG=l.detach(),EG_grad=norm(dg))
        return gs,dg,m
    def actor_aux(self,*args):
        root=args[0];g=args[1:];ag=self.agent;m=ag.model
        with torch.no_grad():z=m.encode(root,None)
        with freeze(self.dyn+self.tails):
            score,e,h,a=trace3(ag,self.lr.online.read,z.detach())
            s3=-score.mean()
            metrics=dict(score3=-s3.detach())
            if self.trace:
                metrics['det3_first']=grads(m.tail32(h[:,-1]).sigmoid().sum(),[a[0]],True)[0].norm()
                metrics['event3_first']=grads(e[:,2,1].sum(),[a[0]],True)[0].norm()
            ds=grads(.2*s3,self.actor)
        term=gain(self.pi,g,'head')
        dg=grads(.3*term,self.actor)
        metrics.update(G=term.detach(),S3_raw=norm(ds),G_raw=norm(dg))
        return ds,dg,metrics
    def call(self,s,batch,outcome,bank):
        ag=self.agent;m=ag.model;lr=self.lr
        obs,actions,rew,packed,task,*_=batch
        k=bank.k
        assert task is None and obs.shape==(4,256,1126)
        br,g,h,info=bank.sample(s,ag.device)
        check=s==1 or s in (D_END+1,100001,300001,310001,330001,350000) or s==self.after+2
        self.trace=ag.trace32=check
        graph=self.capturable and s>self.after and not check
        aux=graph and g[0].size(1)==2
        bp=m._pi[0].B;bf=m._dynamics.net[0].B
        stats={};row=dict(step=s,stage=stage(s),packet_start=k,entropy_calls=1,base_applied=1,main3=1,det3=1,
            mc=int(outcome is not None),lr=ag.pi_optim.param_groups[0]['lr'],aux_capture=int(aux),**info)
        m.eval()
        old,r0,pre_act=self.pre.run(aux,self.before,*h)
        if check:
            inspect=[bp,bf,self.pi.e.partner.q.weight,self.pi.e.road.q.weight,m.tail32[-1].weight]
            names=['Bpi','BF','partner','road','tail']
            init=[p.detach().clone() for p in inspect]
            with torch.no_grad():before_act=self.pi(br[0][:,0,0]).tanh()
        if outcome is not None:lr.joint_count+=1
        if graph and outcome is None:
            vals=self.graphW.run(self.world,(obs,actions,rew,packed),self.wm)
            row['wg']=1
        else:
            vals=self.world(obs,actions,rew,packed,task,outcome)
            row['wg']=0
        stats.update(world_loss=vals[0],consistency=vals[1],task_loss=vals[2])
        m.eval()
        ce,ns,nw=self.ordinary.loss(ag,bank,s)
        row.update(ordinary=ns,raw_ce=nw)
        if ce is not None:
            cg=grads(ce,self.task);torch._foreach_add_([p.grad for p in self.task],cg)
            stats.update(ce=ce.detach(),ce_grad=norm(cg))
        w1,dg,zs=self.auxW.run(aux,self.world_aux,*br,*g)
        stats.update(zs)
        dg=add_cap(dg,self.enc,.1,'EG',stats)
        # Vpsi is new: no native gradient exists on this block.
        natively_trained=self.enc+self.dyn
        torch._foreach_add_([p.grad for p in natively_trained],w1[:len(natively_trained)])
        for p,gg in zip(self.tails,w1[len(natively_trained):]):p.grad=gg.clone()
        torch._foreach_add_([p.grad for p in self.enc],dg)
        stats.update(BF_grad=bf.grad[:,5:].norm(),partner_grad=self.pi.e.partner.q.weight.grad.norm(),
                     road_grad=self.pi.e.road.q.weight.grad.norm(),enc_grad=norm([p.grad for p in self.enc]))
        assert all(p.grad is None for p in self.actor)
        apply(ag.optim,self.wm,{},ag.cfg.grad_clip_norm,'wm',stats)
        with torch.no_grad():z=m.encode(obs,None)
        lr.online.update(z[...,4:],actions,packed,rew)
        m.train();m.target_task_values.eval();m.target_cost_values.eval()
        pid=lr.pid.step()
        lam=lr._lam_buf.fill_(pid['lambda_eff']).detach()
        budget=lr._d_buf.fill_(pid['d_k']).detach()
        row.update(lam=pid['lambda_eff'],budget=pid['d_k'])
        with torch.random.fork_rng(devices=[ag.device]):
            rng=lr.imagination_rng
            torch.cuda.set_rng_state(rng,ag.device)
            if graph:
                loss,r,p,ent,satl,satt,nvalid=self.graphA.run(self.actor_grad,(z,packed,lam,budget),self.actor)
                row['ag']=1
            else:
                loss,r,p,ent,satl,satt,nvalid=self.actor_grad(z,packed,lam,budget)
                row['ag']=0
            lr.imagination_rng=torch.cuda.get_rng_state(ag.device)
        stats.update(actor_loss=loss,main_reward_loss=r,risk=p,Bpi_grad=bp.grad[:,5:].norm(),scale=ag.scale.value.reshape(()))
        stats.update(entropy=ent,sat_long=satl,sat_turn=satt,valid=nvalid)
        assert not any(p.grad is not None for p in self.wm)
        m.eval()
        if check:
            stats.update(zip(('main_goal3_first','main_q3_first','main_risk3_first'),self.main_temporal))
        gs,gg,other=self.auxP.run(aux,self.actor_aux,br[0][:,0,0],*g)
        stats.update(other)
        ds=add_cap(gs,self.actor,.15,'S3',stats);dg=add_cap(gg,self.actor,.3,'G',stats)
        apply(ag.pi_optim,self.actor,dict(S3=(self.actor,ds),G=(self.actor,dg)),ag.cfg.grad_clip_norm,'pi',stats)
        assert all(p.grad is None for p in self.wm)
        post=self.post.run(aux,self.correct,*old[0],*old[1],r0,*g,*h)
        stats.update(post)
        with torch.no_grad():
            da=(self.pi(h[0]).tanh()-pre_act)*h[3]
            stats['anchor_act']=da.abs().sum()/(2*h[3].sum()).clamp_min(1)
            if check:
                for name,p,q in zip(names,inspect,init):
                    stats[name+'_step']=(p-q).norm()
                stats['root_act']=(self.pi(br[0][:,0,0]).tanh()-before_act).abs().mean()
                stats['wm_adam']=ag.optim.state[bf]['step'].to(bp.device)
                stats['pi_adam']=ag.pi_optim.state[bp]['step'].to(bp.device)
            m.lagrange_multiplier.copy_(lam)
            m.actor_update_count.add_(1);m.soft_update_target_Q();ag.soft_update_cost()
            m.target_task_values.params.lerp_(m.task_values.params.data,ag.cfg.tau)
        ag.trace32=False
        flat=torch.stack([q.detach().reshape(()) for q in stats.values()])
        if not check and s>17:return row,tuple(stats),flat
        row.update(zip(stats,flat.tolist()))
        assert all(maths.isfinite(row[key]) for key in stats),(s,row)
        if check:
            assert row['wm_adam']==row['pi_adam']==s
            assert row['relative_bound']<=.50001
            if s==1:
                for name in ['main_goal3_first','main_q3_first','main_risk3_first','det3_first','branch_F_grad','pureF','tail_bce_grad',
                    'S3_added','Bpi_step','BF_step','partner_step','road_step','tail_step','root_act','BF_grad','Bpi_grad','enc_step','head_step']:
                    assert row[name]>0,(name,row)
                if row['pair_n']:assert row['pairF']>0
                if row['teachers']:assert row['G_added']>0 and row['EG_grad']>0
                assert row['anchor_states'] or not bank.mem['anchors']
            print('CHECK',s,row)
        return row
