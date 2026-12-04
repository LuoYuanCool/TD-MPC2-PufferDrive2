"""Check both computational graphs before any native intervention is run."""
import torch
from protocol import CACHE, DESIGN, METHODS, TARGETS, W, read, save
from physics45 import Recipe, cosine, vector, pick, tensors, agent_and_partner
from engineering41 import dev_inputs, chosen
from graybox import assemble, history_next

def structure(rec,b):
    output={}
    for mode in ("open","actor"):
        for method in METHODS:
            act=tuple(a.detach().requires_grad_() for a in b["base"][:,:3].unbind(1)) if mode=="open" else None
            trace=[]
            sums=rec.returns(b,method,act,trace=trace)
            if not method.endswith("_detached"):
                reference=trace
                expected=sums
            err=0.
            for row,ref in zip(trace,reference,strict=True):
                for key in row:
                    if row[key].numel():
                        err=max(err,float((row[key].double()-ref[key].double()).abs().max().detach()))
            for ch in TARGETS:
                err=max(err,float((sums[ch]-expected[ch]).detach().abs().max()))
            assert err<DESIGN["forward_max_abs"]
            routes={}
            for ch in (*TARGETS,"comfort"):
                mat=[]
                for i,row in enumerate(trace):
                    value={"GeoRisk":row["risk"],"smooth_reward":-row["reward"],"joint_phys":-row["reward"]+W*row["risk"],"comfort":row["comfort"]}[ch]
                    grads=torch.autograd.grad((value*row["alive"]).sum(),tuple(t["action"] for t in trace),allow_unused=True,retain_graph=True)
                    mat.append([float(g.norm()) if g is not None else 0. for g in grads])
                    for j,n in enumerate(mat[-1]):
                        if j>i or (method.endswith("_detached") and i!=j): assert n==0,(mode,method,ch,mat)
                if ch!="comfort":
                    assert all(mat[i][i]>0 for i in range(3)),(mode,method,ch,mat)
                    if not method.endswith("_detached"):
                        assert any(mat[i][j]>0 for i in range(3) for j in range(i))
                routes[ch]=mat
            if mode=="actor":
                params=tuple(rec.pi.parameters())
                gg=vector(torch.autograd.grad(sums["joint_phys"].mean(),params)).detach()
                if method.endswith("_detached"):
                    difference=float((gg-original).norm())
                    assert difference>0
                else: original=gg; difference=None
            else: difference=None
            output[mode+"/"+method]=dict(max_forward_absolute_difference=err,jacobians=routes,
                                          full_vs_detached_actor_grad_difference=difference)
    wm=rec.model[1]
    obs=b["x"]
    hp,eff,mover=rec.net.initial(obs,b["hist"],b["has"],torch.zeros_like(b["has"]))
    body,yaw,speed,*_=wm.neighbor_outputs(obs,hp,eff,mover)
    a=rec.actor(obs)
    post,_,_=assemble(rec.phys,obs,a,body,yaw,speed)
    valid=post[:,8:225].unflatten(-1,(31,7))[...,3]>1e-6
    hp=history_next(body,yaw,speed,obs[:,8:225].unflatten(-1,(31,7))[...,6])
    signal=(wm.neighbor_outputs(post,hp*valid[...,None],valid,mover)[0].square().sum(-1)*valid).mean()
    g=torch.autograd.grad(signal,(a,)+tuple(rec.pi.parameters()))
    route=[float(g[0].norm()),float(vector(g[1:]).norm())]
    assert min(route)>1e-10
    return output,route

def validate_fd(rec,b):
    cases=[]
    params=dict(rec.pi.named_parameters())
    for method in METHODS:
        for mode in ("open","actor"):
            base=b["base"][:,:3].detach()
            aa=base.clone().requires_grad_(True)
            tr=[]
            vals=rec.returns(b,method,aa.unbind(1) if mode=="open" else None,trace=tr)
            kwargs={"local_reference":tr} if method.endswith("_detached") else {}
            for target in TARGETS:
                if mode=="actor":
                    grad=torch.autograd.grad(vals[target].mean(),tuple(params.values()),retain_graph=True)
                    mag=vector(grad).norm()
                    direction={name:g.detach()/mag*p.detach().square().mean().sqrt().clamp(.01,.10) for (name,p),g in zip(params.items(),grad,strict=True)}
                    analytic=sum((direction[k]*g.detach()).sum() for k,g in zip(params,grad,strict=True))
                else:
                    analytic=torch.autograd.grad(vals[target].sum(),aa,retain_graph=True)[0].detach().flatten(1)
                for eps,tol in zip(DESIGN["fd_eps"],DESIGN["fd_relative_tolerances"],strict=True):
                    with torch.no_grad():
                        if mode=="open":
                            def eval_at(delta):
                                return rec.returns(b,method,(base+delta).unbind(1),**kwargs)[target]
                            cols=[]
                            for k in range(6):
                                v=torch.zeros_like(base);v.flatten(1)[:,k]=eps
                                cols.append((eval_at(v)-eval_at(-v))/(2*eps))
                            f=torch.stack(cols,1)
                            rel=float(((f-analytic).norm(dim=1)/analytic.norm(dim=1).clamp_min(DESIGN["fd_relative_floor"])).max())
                            meaningful=analytic.norm(dim=1)>1e-9
                            cs=float(torch.nn.functional.cosine_similarity(f[meaningful],analytic[meaningful],eps=1e-20).min()) if meaningful.any() else None
                            passed=rel<=tol and (cs is None or cs>=DESIGN["fd_min_cos"])
                        else:
                            def at(scale):
                                return rec.returns(b,method,params={k:p+scale*direction[k] for k,p in params.items()},**kwargs)[target].mean()
                            f=(at(eps)-at(-eps))/(2*eps)
                            rel=float(abs(f-analytic)/analytic.abs().clamp_min(DESIGN["fd_relative_floor"]))
                            cs=float((f*analytic).sign())
                            passed=rel<=tol and cs>0
                    cases.append(dict(method=method,path=mode,target=target,eps=eps,max_relative_error=rel,direction_agreement=cs,passed=passed))
    return cases

def main():
    read(CACHE/"assets.json")
    agent,net,_,_=agent_and_partner()
    agent.model.requires_grad_(False);agent.model._pi.requires_grad_(True)
    raw,dev=dev_inputs()
    b0=tensors(raw); ix=chosen(b0)
    b=pick(b0,ix)
    rec=Recipe(agent,net)
    graph,step_a=structure(rec,b)
    mirror=Recipe(agent,net,True)
    fd=validate_fd(mirror,{k:(v.double() if v.is_floating_point() else v) for k,v in b.items()})
    assert all(p.grad is None for p in (*agent.model.parameters(),*net.parameters(),*mirror.pi.parameters()))
    assert not any(p.requires_grad for p in agent.model._encoder.parameters()) and not any(p.requires_grad for p in net.parameters())
    results=dict(status="PASS" if all(r["passed"] for r in fd) else "FAIL",graph=graph,step_a_prior_action_and_actor_norms=step_a,
                 finite_differences=fd,fd_inputs=[dev[i]["scenario_id"] for i in ix.tolist()],
                 fd_mirror="FP64; stop-gradient boundary incoming values fixed for local numerical derivative. Actor directions scaled by frozen layer RMS.",
                 isolated_parameters=True,forbidden_parameter_grads_none=True,loss_units="alive-masked sum of 0.95^k smooth DDR or dimensionless GeoRisk divided by H=3. Joint loss is minus smooth reward plus w_geo times risk. No terminal term.")
    save(CACHE/"engineering.json",results)
    print("Preflight",results["status"],"failed directional checks",[x for x in fd if not x["passed"]])
    assert results["status"]=="PASS"
if __name__=="__main__": main()

