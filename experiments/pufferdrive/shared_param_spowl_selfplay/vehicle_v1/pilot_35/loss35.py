"""Pilot35. Every gradient uses the same uncommitted model. Evaluate Adam parameters functionally."""
from setup35 import *
from clock35 import clock,SHARES
import ops35
from torch.func import functional_call
from C_v9.cv9_model import PHYSICAL,valid_actor_states,task_target,targets,ensemble_ce,errors,options,mc_targets,task_error,outcome_loss
from torch.optim import _functional as optimfun
from contextlib import contextmanager
from phase35 import stage,D_END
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
def rms(store,name,n):
    v=n.detach().square()
    if name not in store:store[name]=v.clone()
    else:
        prev=store[name]
        prev.copy_(torch.where(v>0,torch.where(prev>0,prev*.99+v*.01,v),prev))
    return store[name].sqrt()
def blend(ps,items,mem,name,cover,metric):
    g0=[p.grad for p in ps]
    base=norm(g0);ref=rms(mem['rms'],name,base)
    metric[name+'_base']=base;metric[name+'_rms']=ref
    total=g0;parts={}
    for src,gs in items.items():
        key=name+'_'+src
        length=norm(gs);r=rms(mem['rms'],key,length)
        w=cover[src]*SHARES[name][src]*torch.minimum(ref/(r+1.e-8),2*base/(length+1.e-8))
        inc=list(torch._foreach_mul(gs,w));parts[src]=inc
        total=torch._foreach_add(total,inc)
        metric.update({key+'_grad':length,key+'_mult':w,key+'_add':norm(inc)})
    metric[name+'_merge']=norm(torch._foreach_sub(total,g0))
    for p,u in zip(ps,total):p.grad=u
    return parts
@torch.no_grad()
def propose(opt,ps,gs):
    # Fork all slots, including bias-correction counters, without ever mutating active parameters.
    assert isinstance(opt,torch.optim.Adam)
    loc={id(p):i for i,p in enumerate(ps)}
    vals=[p.detach().clone() for p in ps];states={}
    for g in opt.param_groups:
        ix=[loc[id(p)] for p in g['params'] if id(p) in loc]
        if not ix:continue
        assert not g['amsgrad'] and not g.get('differentiable',False)
        sq=[];avg=[];tm=[]
        for i in ix:
            cur=opt.state.get(ps[i])
            if cur:
                state={k:v.clone() for k,v in cur.items()}
            else:
                device=ps[i].device if g['fused'] or g['capturable'] else 'cpu'
                state=dict(step=torch.zeros((),device=device),exp_avg=torch.zeros_like(vals[i]),exp_avg_sq=torch.zeros_like(vals[i]))
            states[ps[i]]=state;avg.append(state['exp_avg']);sq.append(state['exp_avg_sq']);tm.append(state['step'])
        optimfun.adam([vals[j] for j in ix],[gs[j] for j in ix],avg,sq,[],tm,
             foreach=g['foreach'],capturable=g['capturable'],fused=g['fused'],amsgrad=False,beta1=g['betas'][0],
             beta2=g['betas'][1],lr=g['lr'],weight_decay=g['weight_decay'],eps=g['eps'],maximize=g['maximize'])
    assert len(states)==len(ps)
    return dict(zip(ps,vals)),states
@torch.no_grad()
def native_check(opt,values,states):
    # A one-step off-path native Adam including the real group/lr/eps settings.
    groups=[];pairs=[]
    for g in opt.param_groups:
        q={k:v for k,v in g.items() if k!='params'};q['params']=[]
        for p in g['params']:
            if p not in values:continue
            c=p.detach().clone();c.grad=p.grad.detach().clone();pairs.append((p,c));q['params'].append(c)
        if q['params']:groups.append(q)
    tmp=torch.optim.Adam(groups)
    for p,c in pairs:
        if p in opt.state:tmp.state[c]={k:v.clone() for k,v in opt.state[p].items()}
    tmp.step()
    delta=max(float((c-values[p]).abs().max()) for p,c in pairs)
    assert delta<=2.e-7 and all(torch.equal(tmp.state[c][z],v) for p,c in pairs for z,v in states[p].items()),delta
    return delta

def mix_params(model,values,alpha):
    if not alpha:return {}
    # Keep original dispatch of fused linear kernels. no_grad suppresses graph construction.
    def view(p):
        v=values[p] if alpha==1. else p.detach()+(values[p]-p.detach())*alpha
        return v.detach().requires_grad_(p.requires_grad)
    return {n:view(p) for n,p in model.named_parameters()}
def pure(m,params,x):
    return functional_call(m,params,(x,)) if params else m(x)
def guard_tensors(ref,dev):
    return tuple(torch.as_tensor(ref[k],device=dev) for k in ('x','y','mask','old'))

@torch.no_grad()
def limit(pi,values,test):
    x,y,mask,old=test
    enc={};out={}
    def evaluate(e,h):
        if (e,h) in out:return out[e,h]
        if e not in enc:
            z=pure(pi.e,mix_params(pi.e,values,e),x)
            enc[e]=torch.cat((state_from_obs(x),z),-1)
        u=pure(pi.head,mix_params(pi.head,values,h),enc[e])[...,:2]
        out[e,h]=u
        return u
    a,b,full,final=ops35.select(evaluate,y,mask,old)
    selected=evaluate(a,b);before=evaluate(0.,0.)
    assert final<=1. and torch.isfinite(selected).all()
    return (a,b,full,final),before,selected,evaluate(1.,1.),len(out)
@torch.no_grad()
def action_diff(x,y,mask):
    diff=(ops35.descriptor(x)-ops35.descriptor(y)).abs()*mask
    return diff[:,:4].max(),diff[:,4:].max()
@torch.no_grad()
def omit(opt,ps,group,parts,clip):
    # Re-clip the original full parameter set with just the specified group's source omitted.
    alt=torch._foreach_sub([p.grad for p in group],parts)
    changes=dict(zip(group,alt));m=norm([changes.get(p,p.grad) for p in ps if p.grad is not None])
    return propose(opt,group,torch._foreach_mul(alt,(clip/(m+1.e-6)).clamp(max=1.)))[0]

def transfer(m,rows):
    dev=next(m._pi.parameters()).device
    q={n:torch.as_tensor(np.stack([v[n] for v in rows]),device=dev) for n in ('root','seq','real','ok')}
    with torch.no_grad():
        z=m.encode(q['root'],None).unsqueeze(1).expand(-1,2,-1)
        y=mu(m,m.encode(q['real'],None))
    return z,q['seq'],y,q['ok']
def predict(m,stuff,params=None):
    z,seq,target,ok=stuff
    preds=[]
    for t in range(3):
        z=m.next(z,seq[:,:,t],None) if params is None else pure(m._dynamics,params,torch.cat((z,seq[:,:,t]),-1))
        if t!=1:preds.append(mu(m,z))
    return torch.stack(preds,2)
def pairloss(pred,stuff):
    _,__,y,ok=stuff
    vals=[ops35.wm_response(pred[:,:,j],y[:,:,j],ok[:,j,None].expand(-1,2)) for j in (0,1)]
    return sum(vals)/ok.any(0).float().sum().clamp_min(1)
def aggregate(x,weights):
    return (x*weights).sum()/weights.sum().clamp_min(1)
def f_stats(out,pred,stuff,ids):
    pred=pred.detach().tanh();y=stuff[2].tanh();valid=stuff[3]
    delta=pred[:,1]-pred[:,0]-y[:,1]+y[:,0]
    for tag,m in [('current',ids),('history',~ids)]:
        for j,h in enumerate([1,3]):
            w=m & valid[:,j];prefix=f'F_{tag}_{h}'
            out[prefix+'_n']=w.sum()
            for i,ax in enumerate(['long','turn']):
                out[prefix+'_'+ax]=aggregate(delta[:,j,i].abs(),w)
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
        probe=getattr(self.agent,'trace35',False)
        (r,p),branches,_,local,_=self.lr.objectives(z,packed,both=probe)
        if probe:
            r0,p0=branches[False]
            self.stopped=grads((r0+lam*(p0-d))/(1+lam),self.actor,True)
            self.rewardg=grads(r,self.actor,True);self.riskg=grads(p,self.actor,True)
        loss=(r+lam*(p-d))/(1.+lam)
        if getattr(self.agent,'trace35',False):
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
        ag=self.agent;m=ag.model;lr=self.lr;pi=self.pi
        obs,actions,rew,packed,task,*_=batch
        k,cursor=clock(s);probe=s==k+1
        assert k==bank.k and task is None and obs.shape==(4,256,1126)
        row=dict(step=s,stage=stage(s),packet_start=k,cursor=cursor,probe=int(probe),mc=int(outcome is not None),
                 batch=256,lr=ag.pi_optim.param_groups[0]['lr'],F_try=1,new_try=1,old_try=1,response_try=1)
        mt={}
        if outcome is not None:lr.joint_count+=1
        m.eval()
        if self.capturable and s>self.after and outcome is None and not probe:
            vals=self.graphW.run(self.world,(obs,actions,rew,packed),self.wm);row['wg']=1
        else:
            vals=self.world(obs,actions,rew,packed,task,outcome);row['wg']=0
        mt.update(world_loss=vals[0],consistency=vals[1],task_loss=vals[2])
        m.eval()
        bank.exclude_ce={v[0] for j,v in enumerate(self.ordinary.q) if j<16}
        ce,ns,nw=self.ordinary.loss(ag,bank,s)
        row.update(ordinary=ns,raw_ce=nw)
        if ce is not None:
            cg=grads(ce,self.task);torch._foreach_add_([p.grad for p in self.task],cg)
            mt.update(ce=ce.detach(),ce_grad=norm(cg))
        mt['BF_grad']=m._dynamics.net[0].B.grad.norm()
        # Pre-Adam H3: original stochastic exploration and scale update, one PID tick.
        with torch.no_grad():z=m.encode(obs,None)
        m.train();m.target_task_values.eval();m.target_cost_values.eval()
        pid=lr.pid.step();lam=lr._lam_buf.fill_(pid['lambda_eff']).detach();budget=lr._d_buf.fill_(pid['d_k']).detach()
        row.update(lam=pid['lambda_eff'],budget=pid['d_k'])
        ag.trace35=probe
        with torch.random.fork_rng(devices=[ag.device]):
            torch.cuda.set_rng_state(lr.imagination_rng,ag.device)
            if self.capturable and s>self.after and not probe:
                loss,r,p,ent,satl,satt,nvalid=self.graphA.run(self.actor_grad,(z,packed,lam,budget),self.actor);row['ag']=1
            else:
                loss,r,p,ent,satl,satt,nvalid=self.actor_grad(z,packed,lam,budget);row['ag']=0
            lr.imagination_rng=torch.cuda.get_rng_state(ag.device)
        m.eval();ag.trace35=False
        mt.update(actor_loss=loss,main_reward_loss=r,risk=p,Bpi_grad=m._pi[0].B.grad.norm(),scale=ag.scale.value.reshape(()),
            entropy=ent,sat_long=satl,sat_turn=satt,valid=nvalid)
        row.update(main3=int(lr.h==3 and lr.which==(True,True)),entropy_calls=int(ent.numel()==1))
        if probe:
            for name,g in zip(('goal3','q3','risk3','reward3','risk_all'),self.main_temporal):mt['main_'+name+'_first']=g
            mt['H3_stop_norm']=norm(self.stopped)
            mt['H3_temporal']=norm(torch._foreach_sub([p.grad for p in self.actor],self.stopped))
            mt['risk_gradient']=norm(self.riskg);mt['applied_risk']=mt['risk_gradient']*lam/(1.+lam)
            mt['drive_gradient']=norm(self.rewardg)
            if float(mt['applied_risk'])>0:lr.note_risk(s,row['lam'],float(mt['applied_risk']))
            fullg=[p.grad for p in self.actor]
            temporal=list(torch._foreach_sub(fullg,self.stopped))
            del self.stopped,self.riskg,self.rewardg
        tasks,fm,ref=bank.sample(s)
        test=guard_tensors(ref,ag.device)
        row.update(F_rows=len(fm),guard_n=len(ref['maps']),guard_old=int(ref['old'].sum()),guard_pairs=int(ref['mask'][:,-1].sum()))
        aux={'E':{},'H':{},'F':{}};cover={};examples=[]
        groups={'E':self.enc,'H':self.actor,'F':self.dyn}
        if fm:
            with freeze(self.actor):
                stuff=transfer(m,[v for _,_,v in fm])
                pred=predict(m,stuff);fl=pairloss(pred,stuff)
                aux['F']['wm']=grads(fl,self.dyn)
                f_stats(mt,pred,stuff,torch.tensor([v==k for v,i,p in fm],device=ag.device))
                mt['F_loss']=fl.detach()
            cover['wm']=min(1.,len({t['m'] for _,__,t in fm})/4.)
        row['F_coverage']=cover.get('wm',0.)
        for src in ('new','old','response'):
            row[src+'_maps']=0;row[src+'_rows']=0
            if src not in tasks:continue
            x,y,w,n=tasks[src]
            row[src+'_maps']=n;row[src+'_rows']=len(x);cover[src]=min(1.,n/4.)
            x,y,w=[torch.as_tensor(v,device=ag.device) for v in (x,y,w)]
            u=pi(x)
            target=(ops35.secant if src=='response' else ops35.point)(u,y,w.expand(-1,2))
            g=grads(target,self.enc+self.actor)
            aux['E'][src]=g[:len(self.enc)];aux['H'][src]=g[len(self.enc):]
            mt[src+'_loss']=target.detach()
            if probe:examples.append(x if x.ndim==3 else x[:,None].expand(-1,2,-1))
        parts={tag:blend(ps,aux[tag],bank.mem,tag,cover,mt) for tag,ps in groups.items()}
        clip=ag.cfg.grad_clip_norm
        variants={}
        if probe:
            for tag,ps in groups.items():
                for family,inc in parts[tag].items():
                    variants[tag+'_'+family]=omit(ag.pi_optim if tag=='H' else ag.optim,self.actor if tag=='H' else self.wm,ps,inc,clip)
            for name,inc in [('H_temporal',temporal),('H_main',fullg)]:
                variants[name]=omit(ag.pi_optim,self.actor,self.actor,inc,clip)
        with torch.no_grad():
            for tag,ps in [('wm',self.wm),('pi',self.actor)]:
                val=nn.utils.clip_grad_norm_(ps,clip,foreach=True)
                mt[tag+'_norm']=val
                for name in (('E','F') if tag=='wm' else ('H',)):
                    for family in parts[name]:
                        key=name+'_'+family;mt[key+'_clipped']=mt[key+'_add']*(clip/(val+1.e-6)).clamp(max=1.)
            wm,ws=propose(ag.optim,self.wm,[p.grad for p in self.wm])
            hp,hs=propose(ag.pi_optim,self.actor,[p.grad for p in self.actor])
            values={**wm,**hp}
            if s in (1,16):
                row['WM_adam_error']=native_check(ag.optim,wm,ws)
                row['H_adam_error']=native_check(ag.pi_optim,hp,hs)
            (ae,ah,full,score),u0,u1,uf,nnets=limit(pi,values,test)
            row.update(alpha_E=ae,alpha_H=ah,full_score=full,selected_score=score,
                       forwards=nnets,guard_call=1,shortened=int(min(ae,ah)<1),
                       reason='full' if full<=1 else ('scaled' if ae+ah else 'zero_feasible'))
            mt['unscaled_action'],mt['unscaled_diff']=action_diff(u0,uf,test[2])
            mt['limiter_action'],mt['limiter_diff']=action_diff(u1,uf,test[2])
            chosen=dict(values)
            for tag,alpha in [('E',ae),('H',ah),('F',1.)]:
                ps=groups[tag];raw=[values[p] for p in ps]
                mt[tag+'_proposal']=norm(torch._foreach_sub(raw,ps))
                if alpha!=1.:
                    for p in ps:chosen[p]=p+(values[p]-p)*alpha
                mt[tag+'_move']=norm(torch._foreach_sub([chosen[p] for p in ps],ps))
            if probe:
                self.compare(mt,variants,values,chosen,test,stuff if fm else None,examples)
            # No mutation of model, optimizer or online readout above by candidate scoring.
            flat=torch.stack([v.detach().reshape(()) for v in mt.values()])
            row.update(zip(mt,flat.tolist()))
            if not all(maths.isfinite(row[k]) for k in mt):raise FloatingPointError((s,'nonfinite before commit'))
            torch._foreach_copy_(self.wm+self.actor,[chosen[p] for p in self.wm+self.actor])
            ag.optim.state.update(ws);ag.pi_optim.state.update(hs)
            ag.optim.zero_grad(set_to_none=True);ag.pi_optim.zero_grad(set_to_none=True)
            real=pi(test[0]);action,resp=action_diff(real,u0,test[2])
            diff=(real-u1).abs().max()
            signed=ops35.descriptor(real)
            score_real=ops35.guard_score(real,u0,*test[1:])
            damage=((signed-test[1]).abs()*test[2]).amax(-1)
            changes=[action,resp,diff,score_real]+[t for t,f in zip(damage,ref['old']) if f]
            a,b,err,cost,*errs=torch.stack(changes).tolist()
            assert err<=2.e-6 and cost<=1.00001,(s,err,cost)
            for mapid,error in zip([i for i,f in zip(ref['maps'],ref['old']) if f],errs,strict=True):
                bank.mem['damage'][mapid]=error
            row.update(wm_commit=1,pi_commit=1,act_change=a,diff_change=b,check_error=err,check_score=cost)
        lr.online.update(z[...,4:],actions,packed,rew)
        row['readout_commit']=int(lr.online.updates==s)
        with torch.no_grad():
            m.lagrange_multiplier.copy_(lam)
            m.actor_update_count.add_(1);m.soft_update_target_Q();ag.soft_update_cost()
            m.target_task_values.params.lerp_(m.task_values.params.data,ag.cfg.tau)
        if s==1:
            assert min(row[v] for v in ('main_goal3_first','main_risk_all_first','H3_temporal','H_base','E_base','F_base','F_rows','F_wm_add','F_move'))>0
            assert all(int(v['step'])==1 for opt in (ag.optim,ag.pi_optim) for v in opt.state.values())
        return row
    @torch.no_grad()
    def compare(self,mt,variants,values,chosen,test,stuff,examples):
        pi=self.pi;m=self.agent.model
        x=torch.cat([test[0],*examples])
        ok=torch.cat([test[2],torch.ones(len(x)-len(test[0]),6,device=x.device,dtype=torch.bool)])
        def run(V):
            e=pure(pi.e,mix_params(pi.e,V,1.),x)
            return pure(pi.head,mix_params(pi.head,V,1.),torch.cat([state_from_obs(x),e],-1))[...,:2]
        final=run(chosen)
        for key,alt in variants.items():
            if key=='F_wm':
                mt['F_wm_written']=norm([values[p]-v for p,v in alt.items()])
                def pred(par):
                    return predict(m,stuff,mix_params(m._dynamics,par,1.))
                base=pred(values);cut=pred(alt)
                mt['F_wm_prediction']=(base.tanh()-cut.tanh()).abs().max()
                mt['F_wm_after']=pairloss(base,stuff);mt['F_wm_without']=pairloss(cut,stuff)
                continue
            z=dict(values);z.update(alt)
            (e,h,_,score),*_=limit(pi,z,test)
            reset={}
            for p in self.enc:reset[p]=z[p] if e==1 else p+e*(z[p]-p)
            for p in self.actor:reset[p]=z[p] if h==1 else p+h*(z[p]-p)
            mt[key+'_written']=norm([chosen[p]-reset[p] for p in alt])
            mt[key+'_action'],mt[key+'_diff']=action_diff(final,run(reset),ok)
        for name in ('new','old','response'):
            if 'H_'+name not in variants:continue
            z=dict(values);z.update(variants['E_'+name]);z.update(variants['H_'+name])
            (e,h,_,score),*_=limit(pi,z,test)
            for p in self.enc:z[p]=z[p] if e==1 else p+e*(z[p]-p)
            for p in self.actor:z[p]=z[p] if h==1 else p+h*(z[p]-p)
            mt[name+'_action'],mt[name+'_diff']=action_diff(final,run(z),ok)
    @torch.no_grad()
    def validate(self,bank):
        # Frozen deterministic policy, current F, opposing real actions at the same root.
        # Only continuous, pre-event three-step pairs are used for the near-return comparison.
        m=self.agent.model;dev=self.agent.device
        data=[u for u in bank.held if u['kind']=='sign']
        if not data:return []
        stuff=transfer(m,data);z,a,y,ok=stuff;pred=predict(m,stuff)
        true=torch.as_tensor(np.stack([u['reward'] for u in data]),device=dev)
        event=torch.as_tensor(np.stack([u['event'] for u in data]),device=dev)
        ir=0.;rr=0.;surv=1.;clean=1.;ig=0.;ip=0.
        for j in range(3):
            r,ev=self.lr.online.read(z,a[:,:,j]);pn,pg,pc,pb=ev.unbind(-1)
            ir=ir+.95**j*surv*r.squeeze(-1);rr=rr+.95**j*true[:,:,j]
            ig=ig+.99**j*clean*pg;ip=ip+clean*(pc+pb)
            z=m.next(z,a[:,:,j],None)
            surv=surv*(pn+pc);clean=clean*pn
        actual=m.encode(torch.as_tensor(np.stack([p['real'][:,1] for p in data]),device=dev),None)
        from common import math as tdmath
        def tail(z):
            u=mu(m,z).tanh()
            q=tdmath.two_hot_inv(m.Q(z,u,None,return_type='all'),self.agent.cfg).mean(0).squeeze(-1)
            return q,task_scores(self.agent,z,u)[0].squeeze(-1),safety_members(self.agent,z,u,detach=True)[0].mean(0).squeeze(-1)
        iq,it,ic=tail(z);rq,rt,rc=tail(actual)
        out=[]
        for i,b in enumerate(data):
            diff=lambda v:float(v[i,0]-v[i,1])
            row=dict(k=bank.k,m=b['m'],axis=b['axis'],target=b['i'],net=b['S'][0]-b['S'][1],
                       incident=b['I'][0]-b['I'][1])
            for j,h in enumerate((1,3)):
                if not ok[i,j]:continue
                for axis,n in enumerate(('long','turn')):
                    row[f'pred_{n}_{h}']=diff(pred.tanh()[:,:,j,axis])
                    row[f'real_{n}_{h}']=diff(y.tanh()[:,:,j,axis])
            if ok[i,1] and not event[i].any():
                row.update(drive_pred=diff(ir+.95**3*surv*iq),drive_real=diff(rr+.95**3*rq),
                           goal_pred=diff(ig+.99**3*clean*it),goal_real=diff(.99**3*rt),
                           risk_pred=diff(ip+clean*ic),risk_real=diff(rc))
            out.append(row)
        return out
