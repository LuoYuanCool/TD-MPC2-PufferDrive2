"""Pilot33. Original stochastic actor graph, dynamic loss terms outside graph capture."""
from setup33 import *
from clock33 import tick
from pilot33_core import action_kl,point_band,response_band,wm_readout_loss
from segment33 import roll,derivative
from C_v9.cv9_model import PHYSICAL,valid_actor_states,task_target,targets,ensemble_ce,errors,options,mc_targets,task_error,outcome_loss
from torch.optim import _functional as optimfun
from motion33 import point_loss,response_loss
from contextlib import contextmanager
from phase33 import stage,D_END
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
def forms(ag,pi,rows,train_E,stats):
    """Head frozen for E. For the actor, encode the same raw data after the world update."""
    m=ag.model;dev=ag.device;prefix='E_' if train_E else 'A_'
    def read(x):
        if train_E:z=m.encode(x,None)
        else:
            with torch.no_grad():z=m.encode(x,None)
        return mu(m,z)
    losses={}
    for tag in ['new','old']:
        groups=rows[tag]
        if not groups:continue
        values=[];outside=[]
        for g in groups:
            x,y,mask=[tensor(g[n],dev) for n in ['x','y','mask']]
            u=read(x)
            if tag=='new':L=action_kl(u,y)
            else:
                width=u.new_tensor([.15,.06])
                L=point_band(u,y,width)
                outside.append(((u.detach().tanh()-y).abs().gt(width)&mask).sum())
            axis=mask.sum(-1);w=(axis>0).sum(-1)
            frames=(L*mask).sum(-1)/axis.clamp_min(1)
            role=frames.sum(-1)/w.clamp_min(1)
            values.append(role.sum()/(w>0).sum().clamp_min(1))
        losses[prefix+tag]=torch.stack(values).mean()
        if outside:stats[prefix+'old_out']=sum(outside)
    if rows['resp']:
        g,=rows['resp']
        x=tensor(g['x'],dev);y=tensor(g['a'],dev)
        u=read(x)
        L,info=response_band(u[:1],u[1:],y[:1],y[1:],torch.ones_like(y[:1],dtype=torch.bool))
        stats[prefix+'projection_err']=info['error'][0]
        stats[prefix+'resp_used']=info['used'][0].float()
        stats[prefix+'resp_score_ratio']=info['now'][0]/info['ref'][0].clamp_min(1.e-8)
        losses[prefix+'resp']=L[0]
    if not train_E and rows['seg']:
        x,mask=[tensor(np.stack([a[j] for a in rows['seg']]),dev) for j in ['x','mask']]
        H,h,err,acts,_=roll(pi,m._dynamics,x,mask,'F')
        stats['segment_cross']=derivative(h[:,2],acts[0]).norm()
        losses['A_seg']=H.mean()
    return losses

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
    return dict(F_full=h,F_level=level,F_scene=scene)
def pairdata(pairs,dev):
    if pairs:return tuple(tensor(np.stack([r[key] for r in pairs]),dev) for key in ['root','a','real','ok'])
def blocks(losses,ps,stats):
    out={}
    for name,L in losses.items():
        stats[name+'_loss']=L.detach()
        out[name]=grads(L,ps,len(out)+1<len(losses))
    return out
def combine(xs):
    out=None
    for x in xs:
        if x is not None:out=x if out is None else list(torch._foreach_add(out,x))
    return out
def scale(gs,a):return list(torch._foreach_mul(gs,a))
def mixture(ps,terms,stats=None):
    # Each returned vector already includes all of its nested budget factors.
    if not terms:return {}
    native=[p.grad for p in ps]
    b=norm(native);out=dict(terms)
    if stats is not None:
        for tag,g in terms.items():
            stats[tag+'_raw']=norm(g);stats[tag+'_cos']=cosine(vec(g),vec(native))
    def cap(tags,r):
        subset=[t for t in tags if t in out]
        if subset:
            factor=(r*b/norm(combine(out[t] for t in subset)).clamp_min(1.e-25)).clamp(max=1.)
            for t in subset:out[t]=scale(out[t],factor)
    if 'F_level' in out:out['F_level']=scale(out['F_level'],.001)
    if 'A_seg' in out:out['A_seg']=scale(out['A_seg'],.2)
    cap(['F_full'],.10);cap(['F_level'],.02);cap(['F_full','F_level'],.10)
    cap(['F_scene'],.02);cap(['F_full','F_level','F_scene'],.10)
    cap(['E_new','E_old','E_resp'],.03)
    cap(['A_seg'],.03);cap(['A_seg','A_new'],.10)
    cap(['A_resp'],.02);cap(['A_old','A_resp'],.05)
    if stats is not None:
        for tag,g in out.items():
            n=norm(g)
            stats[tag+'_effective']=n;stats[tag+'_ratio']=n/b.clamp_min(1.e-25)
            stats[tag+'_written']=norm(torch._foreach_sub(torch._foreach_add(native,g),native))
        for tag,keys in [('F',['F_full','F_level','F_scene']),('E',['E_new','E_old','E_resp']),('new',['A_new','A_seg']),('old',['A_old','A_resp'])]:
            q=combine(out.get(t) for t in keys)
            if q:stats[tag+'_combined']=norm(q)/b.clamp_min(1.e-25)
    return out

@torch.no_grad()
def make_shadows(opt,params,groups,clip):
    plans={}
    for key,(ps,raw,parts) in groups.items():
        if not raw:continue
        cases={}
        for omit in [None]+list(raw):
            alt=parts if omit is None else mixture(ps,{n:g for n,g in raw.items() if n!=omit})
            total={id(p):p.grad for p in params}
            for tag,(group,_,contrib) in groups.items():
                aux=combine((alt if key==tag else contrib).values())
                if aux:
                    for p,g in zip(group,aux):total[id(p)]=p.grad+g
            factor=(clip/(norm(list(total.values()))+1.e-6)).clamp(max=1.)
            cases[omit or key+'_null']=shadow(opt,ps,scale([total[id(p)] for p in ps],factor))
        plans[key]=(ps,[p.detach().clone() for p in ps],cases)
    return plans

@torch.no_grad()
def inspect_step(step,plans,probe,data,stats):
    m=step.agent.model
    for key,(ps,before,cases) in plans.items():
        def observable():
            if key=='F':
                z=dynamics(m,data)[0]
                out=mu(m,z).tanh()
                return torch.cat([out,z[...,4:]],-1)
            return step.pi(probe).tanh()
        after=observable()
        stats[key+'_adam']=norm(torch._foreach_sub(ps,before))
        for name,v in cases.items():
            d=(after-substitute(ps,v,observable)).abs()
            stats[name+'_parameter']=norm(torch._foreach_sub(ps,v))
            stats[name+'_long']=d[...,0].max();stats[name+'_turn']=d[...,1].max()
            if key=='F':stats[name+'_latent']=d[...,2:].norm()

def commit(opt,params,groups,clip,tag,stats,probe):
    plans=make_shadows(opt,params,groups,clip) if probe else {}
    for name,(ps,raw,parts) in groups.items():
        aux=combine(parts.values())
        if aux:
            base=[p.grad for p in ps]
            added=torch._foreach_add(base,aux)
            stats[name+'_added']=norm(torch._foreach_sub(added,base))
            for p,v in zip(ps,added):p.grad=v
    size=nn.utils.clip_grad_norm_(params,clip,foreach=True)
    stats[tag+'_merged_norm']=size
    for group,raw,parts in groups.values():
        for name in parts:stats[name+'_clipped']=stats[name+'_effective']*(clip/(size+1.e-6)).clamp(max=1.)
    opt.step();opt.zero_grad(set_to_none=True)
    return plans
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
        if getattr(self.agent,'trace33',False):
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
        k,j,due,event=tick(s)
        assert k==bank.k and task is None and obs.shape==(4,256,1126)
        check=event==0
        bp=m._pi[0].B;bf=m._dynamics.net[0].B
        metrics={};items={};row=dict(step=s,stage=stage(s),packet_start=k,cursor=j,aux_due=int(due),aux_entered=0,
             mc=int(outcome is not None),batch=256,lr=ag.pi_optim.param_groups[0]['lr'],probe=int(check))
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
        if due:
            rows=bank.sample(s);row.update(aux_entered=1,event=event)
            for name,samples in rows.items():
                row[name+'_n']=len(samples)
            row['joint']=sum(len(g['tracks'])>1 for g in rows['new'])
            for tag in ['new','old']:
                for axis in (0,1):row[tag+'_axis'+str(axis)]=sum(int(g['mask'][...,axis].sum()) for g in rows[tag])
            for z,h in enumerate([1,3]):row['h'+str(h)]=sum(int(q['ok'][z]) for q in rows['pairs'])
            data=pairdata(rows['pairs'],ag.device)
            if check:
                probes=[obs[0,:16]]
                for tag in ('new','old','resp'):
                    probes.extend(tensor(q['x'],ag.device).reshape(-1,1126) for q in rows[tag])
                probe=torch.cat(probes)
                with torch.no_grad():before=self.pi(probe).tanh()
            with freeze(self.actor):
                eloss=forms(ag,self.pi,rows,True,metrics)
                eg=blocks(eloss,self.enc,metrics)
                fg=blocks(f_terms(m,data),self.dyn,metrics) if data else {}
            for key,group,raw in [('E',self.enc,eg),('F',self.dyn,fg)]:
                if raw:items[key]=(group,raw,mixture(group,raw,metrics))
            assert all(p.grad is None for p in self.actor)
        plan=commit(ag.optim,self.wm,items,clip,'wm',metrics,check)
        row['wm_commit']=1
        if check:inspect_step(self,plan,probe,data,metrics)
        with torch.no_grad():z=m.encode(obs,None)
        lr.online.update(z[...,4:],actions,packed,rew)
        m.train();m.target_task_values.eval();m.target_cost_values.eval()
        pid=lr.pid.step()
        lam=lr._lam_buf.fill_(pid['lambda_eff']).detach()
        budget=lr._d_buf.fill_(pid['d_k']).detach()
        row.update(lam=pid['lambda_eff'],budget=pid['d_k'])
        ag.trace33=check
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
            ag.trace33=False
        addon={}
        if due:
            with freeze(self.dyn):
                api=blocks(forms(ag,self.pi,rows,False,metrics),self.actor,metrics)
            if api:addon['A']=(self.actor,api,mixture(self.actor,api,metrics))
            assert all(p.grad is None for p in self.wm)
        plan=commit(ag.pi_optim,self.actor,addon,clip,'pi',metrics,check)
        row.update(pi_commit=1,base_applied=1)
        if check:
            inspect_step(self,plan,probe,data,metrics)
            with torch.no_grad():
                act=(self.pi(probe).tanh()-before).abs()
                metrics.update(action_long=act[:,0].max(),action_turn=act[:,1].max())
        with torch.no_grad():
            m.lagrange_multiplier.copy_(lam)
            m.actor_update_count.add_(1);m.soft_update_target_Q();ag.soft_update_cost()
            m.target_task_values.params.lerp_(m.task_values.params.data,ag.cfg.tau)
        flat=torch.stack([q.detach().reshape(()) for q in metrics.values()])
        if not due:return row,tuple(metrics),flat
        row.update(zip(metrics,flat.tolist()))
        assert all(maths.isfinite(row[key]) for key in metrics),(s,row)
        def info(r):
            a={key:u for key,u in r.items() if not isinstance(u,np.ndarray)}
            if 'mask' in r:a['mask']=r['mask'].astype('i').tolist()
            if 'ok' in r:a['ok']=r['ok'].tolist()
            return a
        log('samples.jsonl',dict(step=s,k=k,packet=bank.sha,**{tag:list(map(info,q)) for tag,q in rows.items()}))
        why={}
        for tag,src in [('A_new','new'),('E_new','new'),('A_old','old'),('E_old','old'),('A_resp','resp'),('E_resp','resp'),('A_seg','seg'),
               ('F_full','pairs'),('F_level','pairs'),('F_scene','pairs')]:
            if not rows[src]:why[tag]={'resp':'no_verified_direction','seg':'no_three_step_root'}.get(src,'empty_'+src)
            elif row[tag+'_raw']==0:
                inside=(src=='old' and row[tag[:1]+'_old_out']==0) or (src=='resp' and .69999<=row[tag[:1]+'_resp_score_ratio']<=1.30001)
                why[tag]='in_band' if inside else 'zero_derivative'
            elif row[tag+'_effective']==0:why[tag]='zero_budget'
            elif row[tag+'_written']==0:why[tag]='below_precision'
        row['why']=why
        if check:
            row.update(count=int(m.actor_update_count),pid=lr.pid.total['n'],rd=lr.online.updates,entropy_coef=ag.cfg.entropy_coef,
                       root=lr.objectives.__func__.__module__,bptt=lr.which,imagine_h=lr.h)
            assert row['count']==row['pid']==row['rd']==s
            if s==1:
                for key,opt in [('wm',ag.optim),('pi',ag.pi_optim)]:
                    assert len(opt.state)==sum(len(g['params']) for g in opt.param_groups)
                    assert all(int(t['step'])==1 for t in opt.state.values())
                    row[key+'_adam']=1
                assert row['valid'] and row['main_goal3_first']>0 and row['main_risk_all_first']>0
                assert row['action_long']+row['action_turn']>0
                for name in ('A','F','E'):
                    if name+'_adam' in row:assert row[name+'_adam']>0
        return row
