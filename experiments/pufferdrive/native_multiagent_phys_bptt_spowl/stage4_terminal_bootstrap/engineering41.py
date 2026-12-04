"""Action and Actor gradient tests with fixed design tolerances."""
import numpy as np
import torch
from setup4 import OUT,RESULTS,read,save,modules
from native4_helpers import anchor_input,anchors_by_offset,file_at,tensor_input,io
from objective4 import detached


def normvec(xs):
    return torch.cat([v.reshape(-1) for v in xs if v is not None])


def quant(values):
    a=np.asarray(values)
    ks=("p5","p50","p75","p95","p99","max")
    if not len(a):
        return dict(n=0,mean=None,**{k:None for k in ks})
    assert np.isfinite(a).all()
    return dict(n=len(a),mean=float(a.mean()),**dict(zip(ks,map(float,np.percentile(a,(5,50,75,95,99,100))))))


def cosine(a,b):
    return torch.nn.functional.cosine_similarity(a,b,dim=-1,eps=1e-20)


def grad(target,parameters,keep=False):
    v=torch.autograd.grad(target,parameters,retain_graph=keep,allow_unused=True)
    assert all(x is None or torch.isfinite(x).all() for x in v)
    return v


def dev_inputs(h=5):
    blocks=[]
    rows=[]
    for offset,selected in anchors_by_offset(io.read_anchors()).items():
        with np.load(file_at(offset)) as f:
            meta=anchor_input(f,selected,h)
            meta["no_prefix_event_or_goal"]=np.asarray([
                not (f["event"][r["lane"],r["tick"]:r["tick"]+3]!=0).any() and
                not f["term"][r["lane"],r["tick"]:r["tick"]+3].any() for r in selected])
        blocks.append(meta)
        rows+=selected
    ind=np.argsort([r["state_id"] for r in rows])
    joined={key:np.concatenate([b[key] for b in blocks])[ind] for key in blocks[0]}
    return joined,[rows[i] for i in ind]


def inputs(b):
    return {key:b[key] for key in ("hist","has","prior","ego_has","remaining") if key in b}


def terminal_zeros(bell,b,kind):
    a=b["base"][:,:3].detach().requires_grad_()
    pack=bell.roll(kind,b["x"],3,actions=a,**inputs(b))
    t=pack.alive[:,-1]
    q,c=bell.heads(pack.z[:,-1],pack.action[:,-1])
    ret={}
    for j,(name,value,gamma) in enumerate((("reward",q,bell.gr),("cost",c,bell.gc))):
        g=torch.autograd.grad((value*t*gamma**3).sum(),a,retain_graph=True,allow_unused=True)[0]
        disconnected=g is None
        if disconnected:
            l=torch.zeros(len(a),device=a.device)
        else:
            l=g.flatten(1).norm(dim=-1)
            assert not (l[~t]!=0).any()
            assert torch.isfinite(l).all()
        ret[name]=dict(n=len(a),graph_disconnected=int(t.sum()) if disconnected else 0,
            terminal_masked=int((~t).sum()),connected_near_zero=int(((l<1e-10)&t).sum()) if not disconnected else 0,
            connected_nonzero=int(((l>=1e-10)&t).sum()) if not disconnected else 0,
            norms_unmasked=quant(l[t].detach().cpu().numpy()))
    return ret


def audit_decoder(bell,b):
    from common import math
    with torch.no_grad():
        z=bell.encode(b["x"][:8])
        a=bell.actor(z)
        A=bell.model.Q(z,a,None,return_type="all",detach=True)
        heads=math.two_hot_inv(A,bell.agent.cfg).squeeze(-1)
        mean,cost=bell.heads(z,a)
        assert torch.equal(heads.mean(0),mean)
        C=bell.agent.predictions(z,a,"cost_values",detach=True)
        HC=bell.agent.predictions(z,a,"cost_heads",detach=True)
        assert A.shape[0]==C.shape[0]==HC.shape[0]==5
        _,imm_c=bell.immediate(z,a)
        assert torch.equal(math.two_hot_inv(C,bell.agent.cfg).mean(0).squeeze(-1),cost)
        assert torch.equal(math.two_hot_inv(HC,bell.agent.cfg).mean(0).squeeze(-1),imm_c)
        rand_pairs=torch.tensor([(i,j) for i in range(5) for j in range(i+1,5)],device=z.device)
        two=heads[rand_pairs].mean(1).mean(0)
        assert torch.allclose(two,mean,atol=1e-7,rtol=1e-6)
        wrong=math.two_hot_inv(A.mean(0),bell.agent.cfg).squeeze(-1)
        return dict(reward_and_cost_head_count=5,reward_avg_over_10_fixed_pairs_met=True,
                    reward_logits_vs_decoded_average_example_max=float((wrong-mean).abs().max()))


def chosen(b,n=4):
    x=b["x"]
    p=x[:,8:225].unflatten(-1,(31,7))
    nearby=((p[...,3]>1e-6)&(p[...,:2].square().sum(-1)<.6**2)&(p[...,6].abs()>.005)).any(-1)
    # Fixed by measured initial geometry and recorded prefix, before any
    # model gradients. Stage 4 activation masks are audited separately.
    mask=(x[:,6]==0)&(x[:,2]>.025)&(x[:,:2].norm(dim=-1)>.04)&nearby&b["no_prefix_event_or_goal"] & (
        b["base"][:,:3].abs().amax((1,2))<.98)
    ind=mask.nonzero().flatten()[:n]
    assert len(ind)==n
    return ind


def fd_and_connectivity(bell,full,preindices,design):
    b={key:vals[preindices] for key,vals in full.items()}
    agent=bell.agent
    result={}
    actor_params=tuple(bell.pi.parameters())
    forbidden=tuple(p for p in bell.model.parameters() if p.requires_grad and all(p is not x for x in actor_params))+tuple(bell.partner.net.parameters())
    enc_modules={k:v for k,v in bell.model.named_parameters() if k.startswith("_encoder.")}
    qnet=bell.model._detach_Qs.params
    qs=bell.model._Qs.params
    alias=all(qs[k].data_ptr()==qnet[k].data_ptr() for k in qs.keys(True,True))
    assert alias
    for method in ("P0","P1"):
        a0=b["base"][:,:3]
        a=a0.detach().requires_grad_()
        take=lambda **kw:bell.roll(method,b["x"],3,**inputs(b),**kw)
        p=take(actions=a)
        assert p.alive[:,-1].all()
        v=bell.bellman(p)
        act={}
        for channel,keys in (("reward",("r","tr")),("cost",("c","tc"))):
            gg=torch.autograd.grad(sum(v[k] for k in keys).sum(),a,retain_graph=True)[0]
            pp=torch.autograd.grad(v[keys[-1]].sum(),a,retain_graph=True)[0]
            assert torch.isfinite(gg).all() and (gg.flatten(1).norm(dim=-1)>1e-10).all()
            assert (pp.flatten(1).norm(dim=-1)>1e-10).all()
            analytic=gg.detach().flatten(1)
            validations=[]
            for eps,tol in zip(design["fd_epsilons"],design["fd_max_relative_error_by_epsilon"],strict=True):
                cols=[]
                with torch.no_grad():
                    for k in range(6):
                        u=torch.zeros_like(a0)
                        u.reshape(len(a0),-1)[:,k]=eps
                        plus=bell.bellman(take(actions=a0+u))
                        minus=bell.bellman(take(actions=a0-u))
                        cols.append((sum(plus[j] for j in keys)-sum(minus[j] for j in keys))/(2*eps))
                finite=torch.stack(cols,1)
                norm=analytic.norm(dim=-1)
                rel=(finite-analytic).norm(dim=-1)/norm.clamp_min(design["fd_relative_error_floor"])
                vals0=cosine(finite,analytic)
                passed=(float(rel.max())<=tol and float(vals0.min())>=design["fd_direction_cosine_minimum"])
                validations.append(dict(epsilon=eps,worst_relative_error=float(rel.max()),smallest_direction_cosine=float(vals0.min()),
                                         tolerance=tol,passed=passed))
            act[channel]=dict(gradient=quant(analytic.norm(dim=-1).cpu().numpy()),
                              terminal_path=quant(pp.flatten(1).norm(dim=-1).detach().cpu().numpy()),fd=validations)
        z=p.z[:,-1].detach().requires_grad_()
        vals=bell.heads(z,bell.actor(z))
        z_norm={}
        for i,tag in enumerate(("reward","cost")):
            dz=torch.autograd.grad(vals[i].sum(),z,retain_graph=i==0)[0]
            norms=dz.norm(dim=-1)
            assert (norms>1e-10).all()
            z_norm[tag]=quant(norms.detach().cpu().numpy())
        role={}
        pp=take(actor_parameters=True)
        assert pp.alive[:,-1].all()
        w=bell.bellman(pp)
        for channel,keys in (("reward",("r","tr")),("cost",("c","tc"))):
            loss=sum(w[k] for k in keys).mean()
            full_grad=grad(loss,actor_params+forbidden,keep=True)
            assert all(g is None for g in full_grad[len(actor_params):])
            gp=full_grad[:len(actor_params)]
            d=normvec(gp).norm()
            term=normvec(grad(w[keys[-1]].mean(),actor_params,keep=True)).norm()
            assert float(d)>1e-10 and float(term)>1e-10
            validations=[]
            fb=detached(bell.pi)[1]
            named=dict(bell.pi.named_parameters())
            # Actor parameters have very different units from bounded action
            # coordinates. Test local relative parameter perturbations in
            # layer-RMS units; retain the original raw-radius stress result.
            raw_tangents={n:g.detach()/d for n,g in zip(named,gp,strict=True)}
            tangents={n:v*named[n].detach().square().mean().sqrt().clamp(.01,.10)
                      for n,v in raw_tangents.items()}
            analytic=float(sum((tangents[n]*gg).sum() for n,gg in zip(named,gp,strict=True)))
            stress=[]
            for eps,tol in zip(design["fd_epsilons"],design["fd_max_relative_error_by_epsilon"],strict=True):
                for direction_set,target,collection in ((tangents,analytic,validations),(raw_tangents,float(d),stress)):
                    pairs=[]
                    transformed=[]
                    with torch.no_grad():
                        for direction in (1,-1):
                            override={n:p.detach()+direction*eps*direction_set[n] for n,p in named.items()}
                            line=take(override=(override,fb))
                            fd=bell.bellman(line)
                            pairs.append(sum(fd[k] for k in keys).mean())
                            transformed.append(torch.equal(line.alive,pp.alive))
                    slope=float((pairs[0]-pairs[1])/(2*eps))
                    rel=abs(slope-target)/max(abs(target),design["fd_relative_error_floor"])
                    collection.append(dict(epsilon=eps,analytic_slope=target,finite_slope=slope,relative_error=rel,
                                           unchanged_termination_masks=all(transformed),
                                           same_direction=slope>0,passed=rel<=tol and slope>0))
            role[channel]=dict(parameter_gradient_norm=float(d),terminal_only_parameter_norm=float(term),fd=validations,
                               actor_fd_coordinate="frozen layer RMS multiplied by unit Actor gradient direction",
                               raw_parameter_radius_stress=stress)
        network_route=None
        if method=="P1":
            from graybox import assemble,history_next
            model=bell.partner
            x=b["x"]
            hist,eff,mover=model.net.initial(x,b["hist"],b["has"],torch.zeros_like(b["has"]))
            body,yaw,zv,*_=model.neighbor_outputs(x,hist,eff,mover)
            action=bell.actor(bell.encode(x),learnable=True)
            p,_,_=assemble(bell.phys,x,action,body,yaw,zv)
            vp=p[...,8:225].unflatten(-1,(31,7))[...,3]>1e-6
            nxt=history_next(body,yaw,zv,x[...,8:225].unflatten(-1,(31,7))[...,6])
            output=model.neighbor_outputs(p,nxt,vp,mover)
            probe=(output[0].square().sum(-1)*vp).mean()
            via=grad(probe,(action,)+actor_params)
            network_route=dict(previous_action=float(via[0].norm()),actor_parameters=float(normvec(via[1:]).norm()))
            assert min(network_route.values())>1e-10
        result[method]=dict(action_input=act,actor_parameters=role,d_terminal_d_latent=z_norm,
                            learned_interaction_path=network_route)
    assert all(p.grad is None for p in (*bell.model.parameters(),*bell.partner.net.parameters()))
    passed=all(fd["passed"] for r in result.values() for role in ("actor_parameters","action_input")
               for x in r[role].values() for fd in x["fd"])
    return dict(status="PASS" if passed else "FAIL",models=result,critic_frozen_aliases_unchanged=alias,
                encoder_isolated_parameters=len(enc_modules),forbidden_parameter_grads_none=True)


def cost_head_near_zero(bell,full):
    x=full["x"].detach().requires_grad_()
    a=full["base"][:,0].detach().requires_grad_()
    _,cost=bell.immediate(bell.encode(x),a)
    ga,go=grad(cost.sum(),(a,x))
    no,na=go.norm(dim=-1),ga.norm(dim=-1)
    ap=tuple(bell.pi.parameters())
    z=bell.encode(x.detach())
    co=bell.immediate(z,bell.actor(z,learnable=True))[1]
    actor=[]
    for i,q in enumerate(co.unbind(0)):
        g=normvec(grad(q,ap,keep=(i+1<len(z))))
        actor.append(float(g.norm()))
    return {key:dict(near_zero=int((n<1e-10).sum()),fraction=float(np.mean(n<1e-10)),norms=quant(n))
            for key,n in (("immediate_cost_wrt_action",na.detach().cpu().numpy()),
                          ("immediate_cost_wrt_observation",no.detach().cpu().numpy()),
                          ("immediate_cost_wrt_actor_parameters",np.asarray(actor)))}
