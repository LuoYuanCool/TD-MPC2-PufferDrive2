"""Frozen 32-batch Actor diagnostics and worst-tail temporal attribution."""
from collections import defaultdict
import numpy as np
import torch
from setup4 import HORIZONS,STAGE0,RESULTS,read
from objective4 import METHODS
from engineering41 import normvec,quant
from common import math


EIGHT=("A","B","C-R","D-R","C-C","D-C","C-RC","D-RC")
GROUPS=(*EIGHT,"Pure Terminal","GeoRisk + Q_C")


def cosine(a,b):
    d=a.norm()*b.norm()
    return float((a@b)/d) if d>1e-20 else None


def stats_list(xs):
    return quant([x for x in xs if x is not None]) | {
        "median":float(np.median([x for x in xs if x is not None])) if any(x is not None for x in xs) else None}


def g(value,params,keep=True):
    return normvec(torch.autograd.grad(value,params,retain_graph=keep,allow_unused=False)).double()


def reference(bell,obs,actions,params):
    # Original policy loss formula with deterministic eps=0, Q5 expectation,
    # and the saved (read-only) RunningScale. No RNG draw or scale update.
    with torch.no_grad():
        z=bell.encode(obs[0])
        zs=[z]
        for a in actions:
            z=bell.predict(torch.cat((z,a),-1))
            zs.append(z)
        latents=torch.stack(zs)
    raw=bell.pi(latents)
    mean,logstd=raw.chunk(2,dim=-1)
    logstd=math.log_std(logstd,bell.model.log_std_min,bell.model.log_std_dif)
    eps=torch.zeros_like(mean)
    _,a,logged=math.squash(mean,mean,math.gaussian_logprob(eps,logstd))
    ent=-logged*(math.gaussian_logprob(eps,logstd)*a.shape[-1]/(logged+1e-8))
    q,c=bell.heads(latents,a)
    pref=-(bell.agent.cfg.entropy_coef*ent.squeeze(-1)+bell.agent.scale(q,update=False))
    rho=bell.agent.cfg.rho**torch.arange(len(latents),device=latents.device)
    from spowl_agent import lagrangian
    psi,*_=lagrangian(c.mean()-bell.dc,bell.lam,bell.mu,bell.agent.safe["lagrange_max"],bell.agent.safe["penalty_rate"])
    return g((pref.mean(1)*rho).mean()+psi,params,keep=False)


def measure(bell,values,name,scaled=False):
    _,rt,ct,_=METHODS[name]
    r=values["r"]+rt*values["tr"]
    c=values["c"]+ct*values["tc"]
    p,ctg,valid,active=bell.budget(values,ct)
    rr=bell.agent.scale(r,update=False) if scaled else r
    base=-rr.mean()+p
    if name in ("C-R","D-R"):
        base=-rr.mean()
    if name in ("C-C","D-C"):
        base=c.mean()
    if name=="Pure Terminal":
        base=-values["tr"].mean()+values["tc"].mean()
    if name=="GeoRisk + Q_C":
        base=(bell.phys.params.w_geo*values["phys_c"]+values["tc"]).mean()
    return base,p,ctg,valid,active


def diagnostics(bell,dataset):
    batches,history,has,stats=dataset
    params=tuple(bell.pi.parameters())
    repeats=[]
    every={m:[] for m in GROUPS}
    spowl=[]
    for i in range(32):
        obs,actions,*_=batches.sample()
        obj=obs[0].detach()
        hist=torch.as_tensor(history[i],device=obj.device)
        mh=torch.as_tensor(has[i],device=obj.device)
        repeats.append((obj,hist,mh))
        old=reference(bell,obs,actions,params)
        spowl.append(old)
        values={}
        for key in ("111","000"):
            for model in ("P0","P1"):
                path=bell.roll(model,obj,3,hist=hist,has=mh,actor_parameters=True,key=key,proxy=model=="P1")
                values[model,key]=bell.bellman(path)
        for group in GROUPS:
            model=METHODS[group][0]
            vf=values[model,"111"]
            vl=values[model,"000"]
            loss,psi,c,good,active=measure(bell,vf,group)
            gf=g(loss,params)
            loc=g(measure(bell,vl,group)[0],params)
            scaled=g(measure(bell,vf,group,scaled=True)[0],params)
            psi_g=g(psi,params)
            eta=bool(active)
            rec=dict(batch=i,gradient_l2=float(gf.norm()),scaled_gradient_l2=float(scaled.norm()),
                   nonfinite=not torch.isfinite(gf).all().item(),scaled_nonfinite=not torch.isfinite(scaled).all().item(),
                   cosine_SPOWL=cosine(gf,old),scaled_cosine_SPOWL=cosine(scaled,old),
                   cosine_local_vs_temporal=cosine(loc,gf-loc),cosine_full_vs_local=cosine(gf,loc),
                   complete=int(good.sum()),samples=len(good),violations=int((good&(c>bell.dc)).sum()),
                   psi_active=eta,psi_grad_norm=float(psi_g.norm()) if eta else 0.,
                   gradient_clipping_would_trigger=float(gf.norm())>bell.agent.cfg.grad_clip_norm)
            if group=="GeoRisk + Q_C":
                raw=g(vf["phys_c"].mean(),params)
                terminal=g(vf["tc"].mean(),params)
                rec.update(terminal_to_georisk_norm=float(terminal.norm()/(raw.norm()+1e-12)),
                           terminal_georisk_cosine=cosine(terminal,raw))
            every[group].append(rec)
        print(f"Frozen 32-batch gradient stability {i+1}/32",flush=True)
    desc={}
    for m,rows in every.items():
        full={k:stats_list([r[k] for r in rows]) for k in ("gradient_l2","scaled_gradient_l2","cosine_SPOWL",
                "scaled_cosine_SPOWL","cosine_local_vs_temporal","cosine_full_vs_local")}
        v=sum(r["complete"] for r in rows)
        a=[r for r in rows if r["psi_active"]]
        full.update(nonfinite=sum(r["nonfinite"]+r["scaled_nonfinite"] for r in rows),clip_fraction=
                    np.mean([r["gradient_clipping_would_trigger"] for r in rows]),complete_window_fraction=v/(32*256),
                    incomplete_windows=32*256-v,frac_psi_active=len(a)/32,positive_sample_violation_fraction=
                    sum(r["violations"] for r in rows)/max(v,1),psi_gradient_when_active=stats_list([r["psi_grad_norm"] for r in a]),
                    cosine_SPOWL_psi_active=stats_list([r["cosine_SPOWL"] for r in a]),
                    cosine_SPOWL_psi_inactive=stats_list([r["cosine_SPOWL"] for r in rows if not r["psi_active"]]),
                    batches=rows,budget_applied_to_primary_objective=(m in ("A","B","C-RC","D-RC")))
        if m=="GeoRisk + Q_C":
            full.update(georisk_diagnostics={k:stats_list([r[k] for r in rows]) for k in
                                           ("terminal_to_georisk_norm","terminal_georisk_cosine")},
                        frac_psi_active=None,positive_sample_violation_fraction=None,
                        psi_gradient_when_active=None,cosine_SPOWL_psi_active=None,cosine_SPOWL_psi_inactive=None)
        desc[m]=full
    # The largest tail is the highest P99 divided by its median. These are
    # read-only diagnostics, never a Gate candidate-tuning step.
    def tail(m):
        b=desc[m]["gradient_l2"]
        return b["p99"]/max(b["p50"],1e-12)
    selected=max(("D-C","D-R","D-RC"),key=tail)
    import sys
    sys.path.insert(0,str(STAGE0))
    from gradient_factorial import KEYS,metrics,aggregate
    attributed=[]
    for i,(x,h,available) in enumerate(repeats):
        gradients={}
        reference_values=None
        for k in KEYS:
            pred=bell.roll("P1",x,3,hist=h,has=available,actor_parameters=True,key=k)
            vals=bell.bellman(pred)
            v=measure(bell,vals,selected)[0]
            if reference_values is None:
                reference_values=(pred.obs.detach(),pred.alive,v.detach())
            else:
                assert torch.equal(reference_values[0],pred.obs) and torch.equal(reference_values[1],pred.alive)
                assert torch.equal(reference_values[2],v)
            gradients[k]=g(v,params,keep=False)
        attributed.append(dict(batch=i,**metrics(gradients,spowl[i])))
    original=read(STAGE0/"results/stage0_gradient_factorial.json")
    old_stage1=read(STAGE0.parent/"stage1_partner_dynamics/results/gate1_3_factorial.json")["results"]["models"]["P1_h1_drop15"]
    prev=quant([r["groups"]["111"]["norm"] for r in old_stage1["per_batch"]])
    return dict(replay=stats,groups=desc,selected_factorial=selected,main_tail_ratios={m:tail(m) for m in ("D-C","D-R","D-RC")},
                factorial=dict(groups=aggregate(attributed,"groups"),effects=aggregate(attributed,"effects"),
                               increments=aggregate(attributed,"increments"),per_batch=attributed),
                stage1_proxy_P1_tail_ratio=prev["p99"]/prev["p50"],stage1_proxy_P1=prev,
                Stage0_referenced_32_batches=original["batches"],scale_update_calls=0,
                spowl_reference="Original loss formula at deterministic Actor mean, with zero Gaussian noise, Q5 expectation and saved scale.")
