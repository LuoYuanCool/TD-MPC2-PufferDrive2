"""P31. Native V9/V12 world losses; actor uses C_v11 H3 via C_v12.Learner."""
from setup30 import *
from p31_fast import response_d, PROBE_STEPS, predict_without_level, movement
use_level=ARM=='D'

from C_v9.cv9_model import PHYSICAL,valid_actor_states,task_target,targets,ensemble_ce,errors,options,mc_targets,task_error,outcome_loss
from torch.optim import _functional as optimfun
from operators30 import point_loss,response_loss
from bank30 import rank,expected
from contextlib import contextmanager
from phase30 import stage,D_END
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
def paired_behavior(u,y,mask,paired):
    return point_loss(u,y,mask),response_loss(u[:,::2].tanh(),u[:,1::2].tanh(),y[:,::2],y[:,1::2],paired)
def targets30(labels,device):
    if not labels:return
    meta,x,a,mask=zip(*labels)
    x,y,w=[torch.tensor(np.stack(b),device=device) for b in (x,a,mask)]
    match=np.zeros((len(meta),4,2),'f')
    for i,rec in enumerate(meta):match[i,:rec['pair']]=rec['axis']
    return x,y,w,torch.as_tensor(match,device=device),[r['g'] for r in meta]
def response_input(roots,device):
    if not roots:return
    return tuple(torch.as_tensor(np.stack([r[key] for r in roots]),device=device) for key in ['root','a','real','ok'])
def respond(m,data):
    root,seq,real,ok=data
    with torch.no_grad():
        truth=mu(m,m.encode(real,None)).tanh()
        z=m.encode(root,None).unsqueeze(1).expand(-1,2,-1)
    future=[]
    for i in range(3):
        z=m.next(z,seq[:,:,i],None)
        if i!=1:future.append(z)
    pred=mu(m,torch.stack(future,2)).tanh()
    H=response_loss(pred[:,0],pred[:,1],truth[:,0],truth[:,1],ok[...,None].expand(-1,-1,2))
    return H,pred[:,0]-pred[:,1],truth[:,0]-truth[:,1]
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
from segment30 import segment
def combine(values):
    v=list(values)
    if not v:return None
    z=v[0]
    for other in v[1:]:z=list(torch._foreach_add(z,other))
    return z
def length(v):return norm(v) if v else 0
def additional(step,m,metrics,labels,binfo,windows,probe,bank,s):
    proof=False
    ps=step.actor;ag=step.agent;opt=ag.pi_optim;clip=ag.cfg.grad_clip_norm
    main=[p.grad.detach() for p in ps]
    b=norm(main);metrics['pi_main_norm']=b
    groups=['N','FKR']
    blocks={};details=[];targets=[]
    if labels:
        x,y,w,match,tags=binfo
        with torch.no_grad():xx=m.encode(x,None)
        U=mu(m,xx)
        for g in sorted(set(tags)):
            ix=[i for i,t in enumerate(tags) if t==g]
            family=groups[int(g!='N')]
            population=[i for i,t in enumerate(tags) if t in family]
            P,H=paired_behavior(U[ix],y[ix],w[ix],match[ix])
            a=len(ix)/len(population)
            h=sum(labels[i][0]['pair']>0 for i in ix)/max(1,sum(labels[i][0]['pair']>0 for i in population))
            blocks['point',g]=grads(P*a,ps,True)
            if h:blocks['response',g]=grads(H*(.5*h),ps,True)
            metrics[g+'_point']=P.detach();metrics[g+'_response']=H.detach()
            covered=w[ix].bool()
            metrics[g+'_sat']=((U[ix].abs()>2.65)&covered).sum()/covered.sum().clamp_min(1)
            metrics[g+'_opposite']=((U[ix]*y[ix]<0)&covered).sum()/covered.sum().clamp_min(1)
        for i,(rec,*_) in enumerate(labels):targets.append((rec['g'],w[i],rec['m']))
    if windows:
        with freeze(step.dyn):
            loss,cross,details,rx=segment(step.pi,m._dynamics,windows,ag.device,proof)
            sg=[v['info']['g'] for v in windows]
            for g in sorted(set(sg)):
                family=groups[int(g!='N')]
                j=[i for i,h in enumerate(sg) if g==h]
                for name,v in loss.items():
                    if name=='F' and not proof:continue
                    val=v[j].sum()/sum(t in family for t in sg)
                    blocks[name,g]=grads(val,ps,True)
                    metrics[g+'_'+name+'_J']=val.detach()
            metrics['segment_cross']=cross
        for r in windows:targets.append((r['info']['g'],rx.new_tensor(r['mask'])[None],r['info']['m']))
    assert all(p.grad is None for p in step.wm)
    tags=sorted(set(t[1] for t in blocks))
    behavior=['point','response']
    for name in ('point','response','seg','P','F','cut','scatter'):
        branch=combine(v for (a,g),v in blocks.items() if name==a)
        if branch:
            key=dict(seg='segment',response='behavior_response').get(name,name)
            metrics[key+'_grad']=norm(branch);metrics[key+'_cos']=cosine(vec(main),vec(branch))
    if windows:
        mixed=combine(v for (a,g),v in blocks.items() if a=='seg')
        phys=combine(v for (a,g),v in blocks.items() if a=='P')
        metrics['extra_grad']=norm(torch._foreach_sub(mixed,phys))
        metrics['segment_Bpi']=mixed[next(i for i,p in enumerate(ps) if p is m._pi[0].B)].norm()
        if labels:
            beh=combine(v for (a,g),v in blocks.items() if a in behavior)
            metrics['segment_behavior_cos']=cosine(vec(mixed),vec(beh))
    def compose(terms,omit=None,full=False):
        out=[p.clone() for p in main];addons=[]
        for family,cap,label in [('N',.10,'new'),('FKR',.05,'keep')]:
            aux=combine(v for (a,g),v in blocks.items() if a in terms and g in family and g!=omit)
            if not aux:continue
            size=norm(aux);sc=(cap*b/size.clamp_min(1.e-25)).clamp(max=1.)
            value=torch._foreach_mul(aux,sc)
            torch._foreach_add_(out,value)
            if full:
                metrics[label+'_raw']=size;metrics[label+'_scale']=sc;metrics[label+'_grad']=norm(value)
                metrics[label+'_cos']=cosine(vec(main),vec(aux))
                for g in tags:
                    if g not in family:continue
                    group=combine(v for (a,t),v in blocks.items() if a in terms and t==g)
                    metrics[g+'_grad']=norm(group)*sc
                addons.append((label,norm(value)))
        size=norm(out)
        sc=(clip/(size+1.e-6)).clamp(max=1.)
        if full:
            metrics['pi_merged_norm']=size;metrics['global_scale']=sc
            for key,n in addons:metrics[key+'_clipped']=n*sc
        return list(torch._foreach_mul(out,sc))
    terms=behavior+['seg']
    full=compose(terms,full=True);pred={}
    # Only first N/R registration can affect future draws. Keep its original action test
    # until bank.note succeeds. Already enrolled maps and F/K require no such work.
    records=[q[0] for q in labels]+details
    needed=[v for v in records if v['detail'] in ('N','R') and v['m'] not in bank.mem[v['detail']]]
    if not needed:
        for p,g in zip(ps,full):p.grad=g
        opt.step();opt.zero_grad(set_to_none=True)
        return details
    need={v['detail'] for v in needed}
    if any('cross' not in v for v in needed):pred['behavior']=shadow(opt,ps,compose(['seg']))
    if any('cross' in v for v in needed):pred['segment']=shadow(opt,ps,compose(behavior))
    for g in sorted(need):pred[g]=shadow(opt,ps,compose(terms,g))
    # Same branch and same optimizer as the commit, to measure the numerical floor.
    pred['null']=shadow(opt,ps,full)
    for p,g in zip(ps,full):p.grad=g
    metrics['pi_clipped']=norm(full)
    opt.step();opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        final=step.pi(probe).tanh()
        masks=torch.cat([r[1] for r in targets]).bool()
        gt=[g for g,w,i in targets for _ in range(len(w))]
        measure={}
        for tag,wp in pred.items():
            gap=(final-substitute(ps,wp,lambda:step.pi(probe).tanh())).abs()
            metrics[tag+'_delta']=norm(torch._foreach_sub([p.detach() for p in ps],wp))
            dg=gap[-len(gt):]
            if tag in tags:use=masks&dg.new_tensor([g==tag for g in gt],dtype=torch.bool)[:,None]
            elif tag=='behavior':use=masks.clone();use[8*len(labels):]=False
            elif tag in ('segment','extra','cutpath','scatterpath','fullpath'):
                use=masks.clone();use[:8*len(labels)]=False
            else:use=masks
            valid=use.any(-1,True)
            over=torch.where(use,dg,0.)
            metrics[tag+'_action']=over.max()
            metrics[tag+'_spill']=torch.where(valid&~masks,dg,0.).max()
            metrics[tag+'_rootmax']=gap.max()
            if tag in ('segment','extra','null'):
                metrics[tag+'_long']=over[:,0].max()
                metrics[tag+'_turn']=over[:,1].max()
            if tag in tags or tag in ('segment','behavior','null','extra'):
                measure[tag]=over
        i=0;effects=[]
        for g,w,mid in targets:
            n=len(w);branch='behavior' if n==8 else 'segment'
            if records[len(effects)]['detail'] in need and branch in measure:
                effects.append(torch.stack([measure[a][i:i+n].max() for a in (g,branch,'null')]))
            else:effects.append(None)
            i+=n
        vals=iter(torch.stack([v for v in effects if v is not None]).tolist())
        for rec,q in zip(records,effects):
            if q is not None:rec['observed']=next(vals)
    return details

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
        k,rd,bd,sd=expected(s)
        assert k==bank.k and task is None and obs.shape==(4,256,1126)
        check=s==1
        roots,labels,ranks,windows=bank.sample(s)
        winfo=response_input(roots,ag.device);binfo=targets30(labels,ag.device)
        bp=m._pi[0].B;bf=m._dynamics.net[0].B
        if check:
            bp0=bp.detach().clone();bf0=bf.detach().clone()
        probe=winfo[0] if roots else obs[0,:12]
        if labels:probe=torch.cat((probe,binfo[0].flatten(0,1)))
        if windows:probe=torch.cat((probe,probe.new_tensor(np.stack([w['x'][0] for w in windows]))))
        metrics={};items={};row=dict(step=s,packet_start=k,segment_due=sd,segment_eligible=int(bool(windows)),entropy_calls=1,use_level=int(use_level),
            segment_n=len(windows),q_long=bank.q[0],q_turn=bank.q[1],extra_request=int(any(r['q']>0 for r in windows)),skip_reason='',stage=stage(s),response_due=rd,behavior_due=bd,response_pairs=len(roots),h3=sum(int(r['ok'][1]) for r in roots),
            teach=len(labels),rank_pairs=len(ranks),mc=int(outcome is not None),batch=256,lr=ag.pi_optim.param_groups[0]['lr'])
        if outcome is not None:lr.joint_count+=1
        m.eval()
        if self.capturable and s>max(32,self.after) and not check and outcome is None:
            vals=self.graphW.run(self.world,(obs,actions,rew,packed),self.wm)
            row['wg']=1
        else:
            vals=self.world(obs,actions,rew,packed,task,outcome)
            row['wg']=0
        metrics.update(world_loss=vals[0],consistency=vals[1],task_loss=vals[2])
        m.eval()
        taskg=[p.grad for p in self.task];tnorm=norm(taskg)
        self.baseline.copy_(tnorm if s==1 else .95*self.baseline+.05*tnorm)
        ce,ns,nw=self.ordinary.loss(ag,bank,s)
        row.update(ordinary=ns,womd=nw)
        if ce is not None:
            # Unchanged task-head-only outcome supervision, once per available trajectory.
            cg=grads(ce,self.task);torch._foreach_add_(taskg,cg)
            metrics.update(ce=ce.detach(),ce_grad=norm(cg))
        if ranks:
            v=sum(rank(ag,p)[0]*.5 for p in ranks)
            g=grads(v,self.task);sc=(.2*self.baseline/norm(g).clamp_min(1.e-10)).clamp(max=10.)
            items['rank']=(self.task,torch._foreach_mul(g,sc))
            metrics.update(rank_loss=v.detach(),rank_raw=norm(g))
        old=None
        if roots:
            with freeze(self.actor):
                if use_level:
                    h,pred,truth,hg,q,old=response_d(m,winfo,self.dyn,response_loss,point_loss,add_cap,metrics)
                else:
                    h,pred,truth=respond(m,winfo)
                    hg=grads(h,self.dyn)
                    q=add_cap(hg,self.dyn,.1,'resp',metrics)
            items['resp']=(self.dyn,q)
            metrics.update(response=h.detach(),BF_aux=hg[0].norm())
        if labels:
            x,y,w,match,groups=binfo
            with freeze(self.actor):
                U=self.pi(x)
                P,H=paired_behavior(U,y,w,match);g=grads(P+.5*H,self.enc)
            items['teachE']=(self.enc,add_cap(g,self.enc,.03,'teachE',metrics))
            metrics.update(E_point=P.detach(),E_response=H.detach())
        assert all(p.grad is None for p in self.actor)
        metrics['BF_grad']=bf.grad.norm()
        reference=None
        if old is not None and s in PROBE_STEPS:
            reference=predict_without_level(ag.optim,self.wm,items,self.dyn,old,shadow,ag.cfg.grad_clip_norm)
        apply(ag.optim,self.wm,items,ag.cfg.grad_clip_norm,'wm',metrics)
        if reference is not None:metrics['level_F_move']=movement(self.dyn,reference)
        with torch.no_grad():
            if check:metrics['BF_step']=(bf-bf0).norm()
            z=m.encode(obs,None)
        lr.online.update(z[...,4:],actions,packed,rew)
        m.train();m.target_task_values.eval();m.target_cost_values.eval()
        pid=lr.pid.step()
        lam=lr._lam_buf.fill_(pid['lambda_eff']).detach()
        budget=lr._d_buf.fill_(pid['d_k']).detach()
        row.update(lam=pid['lambda_eff'],budget=pid['d_k'])
        with torch.random.fork_rng(devices=[ag.device]):
            rng=lr.imagination_rng
            torch.cuda.set_rng_state(rng,ag.device)
            if self.capturable and s>max(32,self.after) and not check:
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
        details=[]
        if windows or labels:
            details=additional(self,m,metrics,labels,binfo,windows,probe,bank,s)
        else:apply(ag.pi_optim,self.actor,{},ag.cfg.grad_clip_norm,'pi',metrics)
        with torch.no_grad():
            if check:metrics['Bpi_step']=(bp-bp0).norm()
            m.lagrange_multiplier.copy_(lam)
            m.actor_update_count.add_(1);m.soft_update_target_Q();ag.soft_update_cost()
            m.target_task_values.params.lerp_(m.task_values.params.data,ag.cfg.tau)
        flat=torch.stack([q.detach().reshape(()) for q in metrics.values()])
        if not check and not (roots or labels or ranks or sd):
            # Queue read-only scalar exports. No input to the next optimizer step depends on these metrics.
            row.update(base_applied=1)
            return row,tuple(metrics),flat
        row.update(zip(metrics,flat.tolist()))
        assert all(maths.isfinite(row[key]) for key in metrics),(s,row)
        def changed(tag):
            return row.get(tag+'_delta',0)>row.get('null_delta',0) and row.get(tag+'_action',0)>row.get('null_action',0)
        row.update(base_applied=1)
        if sd:
            row['skip_reason']='no_reference' if not windows else 'no_cross' if row['segment_cross']<=0 else ''
        if roots or labels or ranks or sd:
            detail=dict(s=s,roots=[dict(m=r['m'],id=r['id'],use=bank.mem['uses'][r['id']],axis=r['ax'],ok=r['ok'].tolist(),
              tag=r['tag'],pred=pred[i].detach().tolist(),real=truth[i].tolist()) for i,r in enumerate(roots)],
              labels=[r[0] for r in labels],ranking=[[r['m'],r['id'],r['side']] for r in ranks],windows=details,
              gate=bank.gate['hash'],packet=bank.sha)
            for v in detail['labels']+details:
                if 'observed' not in v or v['detail'] not in ('N','R') or v['m'] in bank.mem[v['detail']]:continue
                g=v['g']; isseg='cross' in v
                group_action,part_action,floor=v['observed']
                ok=bool(row.get(g+'_grad',0)>0 and changed(g) and min(group_action,part_action)>floor)
                if isseg:
                    ok=bool(ok and changed('segment') and row['segment_cross']>0 and row['segment_grad']>0
                            and any(h*z for h,z in zip(v['mask'],v['cross']['seg'])))
                else:ok=bool(ok and changed('behavior') and row['point_grad']>0)
                v['registered']=ok
                if ok:bank.note(v,s)
            log('samples.jsonl',detail)
        if check:
            row.update(packet_sha=bank.sha,count=int(m.actor_update_count),pid=lr.pid.total['n'],rd=lr.online.updates)
            assert s==row['count']==row['pid']==row['rd']
            for opt in ([] if getattr(self,'dry',False) else [ag.optim,ag.pi_optim]):
                assert len(opt.state)==sum(len(g['params']) for g in opt.param_groups)
                assert all(int(t['step'])==s for t in opt.state.values())
            atom(J/f'proof/step_{s}.json',row,True)
            assert rd and roots and row['valid']>0 and 'entropy' in row
            if use_level:
                assert row['level_h1']>0 and 'level_F_move' in row
                # A zero derivative with a connected graph is a measurement, not an early stop.
            row.update(entropy_coef=ag.cfg.entropy_coef,root=lr.objectives.__func__.__module__,
                       bptt=lr.which,imagine_h=lr.h)
        if use_level and s in PROBE_STEPS:
            atom(J/f'proof/F_{s}.json',row,True)
        return row
