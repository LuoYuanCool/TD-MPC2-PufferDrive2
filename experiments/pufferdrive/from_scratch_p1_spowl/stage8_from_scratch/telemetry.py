"""Read-only P1 distribution, objective, and saturation telemetry."""
from collections import defaultdict

from io05 import assets
from runtime import actor_weight, record
import numpy as np
import torch

from check02 import transform, stage1_examples
from objective05 import Objective, absorb
from offline_common import rng_state,restore_rng
from spowl_agent import lagrangian


BLOCKS=("partner_interaction","ego_nearest")
SLOTS=(0,1,3,5)


def vector(objective,params):
    return torch.cat([v.reshape(-1) for v in torch.autograd.grad(objective,params,retain_graph=True)])


def cosine(a,b):
    norms=a.norm()*b.norm()
    return float(a.dot(b)/norms) if float(norms)>1e-20 else None


def quantiles(value):
    v=np.asarray(value,dtype=np.float64)
    return dict(mean=float(v.mean()),p50=float(np.percentile(v,50)),
                p95=float(np.percentile(v,95)),p99=float(np.percentile(v,99))) if len(v) else None


def distribution(actor,ray):
    obs=ray["obs"][0].to(actor.device)
    z=actor.model.encode(obs,None)
    raw=actor.model._pi(z)
    mean,log_std=raw.chunk(2,-1)
    from common import math
    std=math.log_std(log_std,actor.model.log_std_min,actor.model.log_std_dif).exp()
    a=(mean+std*torch.randn_like(std)).tanh()
    active=a.abs()>.95
    return dict(n=len(mean), pre_tanh_abs_mean=float(mean.abs().mean()),pre_tanh_abs_p95=float(torch.quantile(mean.abs().flatten(),.95)),
                action_std=std.mean(0).tolist(),action_std_mean=float(std.mean()),
                throttle_saturation=float(active[:,0].float().mean()),steering_saturation=float(active[:,1].float().mean()),
                saturation=float(active.float().mean()))


class Reference:
    def __init__(self,net,device):
        scene, train=stage1_examples("train")
        raw=transform(*train,net.tau)
        rng=np.random.default_rng(assets.SEED+4)
        out={}
        unique=np.unique(scene)
        cal=set(rng.permutation(unique)[:len(unique)//4])
        for name in BLOCKS:
            rows,ref=raw[name]
            idx=np.isin(scene[ref],list(cal))
            refs=np.flatnonzero(~idx)
            cals=np.flatnonzero(idx)
            fit=rows[rng.choice(refs,min(6144,len(refs)),replace=False)]
            control=rows[rng.choice(cals,min(4096,len(cals)),replace=False)]
            avg=fit.mean(0)
            sd=fit.std(0).clip(min=1e-6)
            aligned=(fit-avg)/sd
            cov=np.linalg.inv(np.cov(aligned,rowvar=False)+.05*np.eye(aligned.shape[-1]))
            bank=torch.as_tensor(aligned,dtype=torch.float32,device=device)
            out[name]=dict(avg=avg,sd=sd,cov=cov,bank=bank)
            distances=self.distance(control,out[name])
            out[name]["P99"]=np.percentile(distances,99,axis=0)
        self.blocks=out

    @staticmethod
    def distance(x,block):
        x=(x-block["avg"])/block["sd"]
        md=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",x,block["cov"],x)))
        knn=[]
        bank=block["bank"]
        for slice_ in torch.as_tensor(x,dtype=torch.float32,device=bank.device).split(512):
            knn.append(torch.cdist(slice_,bank).topk(5,largest=False).values.mean(1).cpu().numpy())
        return np.column_stack((md,np.concatenate(knn)))

    def compare(self,rows):
        out={}
        for label,b in self.blocks.items():
            parts=rows[label]
            data=np.concatenate(parts) if parts else np.empty((0,len(b["avg"])))
            if not len(data):
                out[label]={"n":0,"mahalanobis_over_p99":None,"knn_over_p99":None}
                continue
            distances=self.distance(data,b)
            frac=(distances>b["P99"]).mean(0)
            out[label]=dict(n=len(data),mahalanobis_over_p99=float(frac[0]),knn_over_p99=float(frac[1]),
                            threshold_stage1_p99=b["P99"].tolist(),
                            distance_quantiles=[quantiles(v) for v in distances.T],
                            feature_mean_shift=((data.mean(0)-b["avg"])/b["sd"]).tolist(),
                            feature_p50_shift=((np.percentile(data,50,axis=0)-b["avg"])/b["sd"]).tolist(),
                            feature_p95_shift=((np.percentile(data,95,axis=0)-b["avg"])/b["sd"]).tolist())
        return out


@torch.no_grad()
def features(agent,obj,data,act,eps):
    x,hist,has,prev,seen,first=(data[k][0] for k in ("obs","partner_history","partner_has","prev_action","has_prev","first_lifecycle"))
    p,eff,mover=obj.P1_initial(x,hist,has,torch.zeros_like(has))
    alive=torch.ones_like(first)
    results={}
    for i in range(6):
        z=obj.Encoder_frozen_params(x)
        a=obj.policy(z,eps[i])[0]
        if i in SLOTS:
            for mode in ("real","imagined"):
                if mode=="real":
                    ob=data["obs"][i]
                    history=data["partner_history"][i]
                    hm=data["partner_has"][i]
                    use=torch.ones_like(alive)
                    # The last real row is an observed state. Its subsequent
                    # action is outside the sampled window; use the same Actor noise.
                    ac=act[i] if i<5 else obj.policy(obj.Encoder_frozen_params(ob),eps[i])[0]
                else:
                    ob=x
                    history=hist if i==0 else p
                    hm=has if i==0 else eff
                    use=alive
                    ac=a
                arrays=[v[use].cpu().numpy() for v in (ob,history,hm,ac)]
                found=transform(*arrays,obj.net.tau)
                results[(mode,i)]={name:found[name][0] for name in BLOCKS}
        if i<5:
            x,p,eff,_,_=obj.tensor_step(x,a,p,eff,mover,prev,seen)
            alive,first=absorb(alive,first,obj.phys.goal(x))
            prev,seen=a,torch.ones_like(seen)
    return results


def ledger_bc(agent,obj,data,eps,weight):
    inputs=[data[name][0] for name in ("obs","partner_history","partner_has","prev_action","has_prev","first_lifecycle")]
    c,x,_,action=obj.terms(*inputs,5,eps,False)
    b,_,_,_=obj.terms(*inputs,5,eps,True)
    scale=agent.scale.value.squeeze().detach()
    _,cl,shared=obj.loss(c,scale,weight)
    _,bl,_=obj.loss(b,scale,weight,kappa=shared)
    params=tuple(agent.model._pi.parameters())
    local=vector(bl[:-1].sum(),params)
    term=vector(bl[-1].sum(),params)
    win_c=vector(cl[:-1].sum(),params)
    term_c=vector(cl[-1].sum(),params)
    win_t=win_c-local
    term_t=term_c-term
    used=b if agent.arm=="B" else c
    channels=bl if agent.arm=="B" else cl
    norms=[float(vector(v,params).norm()) for v in channels.sum(0)]
    g=used[:,2].sum(0).mean()-obj.d_c
    with torch.no_grad():
        z=obj.Encoder_frozen_params(x.flatten(0,1)).reshape(6,len(x[0]),-1)
        value=obj.CostValues_frozen_params(z[-1],action[-1])
        instant=obj.CostHeads_frozen_params(z[:-1],action[:-1])
    return dict(channel_norms=dict(zip(("reward","geo","AL","entropy"),norms)),
                rho_geo=norms[1]/(norms[0]+1e-12),rho_AL=norms[2]/(norms[0]+1e-12),
                cost_head=quantiles(instant.flatten().detach().cpu().numpy()),
                cost_value=quantiles(value.flatten().detach().cpu().numpy()),
                g=float(g.detach()),eta_active=bool((obj.lambda_+obj.mu*g>0).item()) and weight>0,
                lambda_=float(obj.lambda_),mu=float(obj.mu),weight=weight,
                temporal=dict(win_local=float(local.norm()),win_temporal=float(win_t.norm()),
                             term_local=float(term.norm()),term_temporal=float(term_t.norm()),
                             cos_win_local_temporal=cosine(local,win_t),
                             cos_total_local_temporal=cosine(local+term,win_t+term_t),
                             cos_window_terminal=cosine(local,term) if agent.arm=="B" else cosine(win_c,term_c),
                             description="Matched detached/connected decomposition; only the assigned arm updates."))


def ledger_a(agent,data,act):
    with torch.no_grad():
        lat=agent.model.encode(data["obs"][0],None)
        path=[lat]
        for action in act:
            lat=agent.model.next(lat,action,None)
            path.append(lat)
    zs=torch.stack(path)
    a,info=agent.model.pi(zs,None)
    qs=agent.model.Q(zs,a,None,return_type="avg",detach=True)
    rho=agent.cfg.rho**torch.arange(len(qs),device=agent.device)
    reward=(-(agent.scale(qs)).mean((1,2))*rho).mean()
    entropy=(-(agent.cfg.entropy_coef*info["scaled_entropy"]).mean((1,2))*rho).mean()
    pred_cost=agent.cost_values(zs.flatten(0,1),a.flatten(0,1),detach=True)
    g=pred_cost.mean()-agent.model.cost_limit
    al,*_=lagrangian(g,agent.model.lagrange_multiplier,agent.model.penalty_multiplier,
                    agent.safe["lagrange_max"],agent.safe["penalty_rate"])
    params=tuple(agent.model._pi.parameters())
    norms=[float(vector(v,params).norm()) for v in (reward,al,entropy)]
    with torch.no_grad():
        instant=agent.cost_values(zs.flatten(0,1),a.flatten(0,1),"cost_heads")
    return dict(channel_norms=dict(reward=norms[0],geo=0.,AL=norms[1],entropy=norms[2]),
                rho_geo=0.,rho_AL=norms[1]/(norms[0]+1e-12),
                g=float(g.detach()),eta_active=bool((agent.model.lagrange_multiplier+agent.model.penalty_multiplier*g>0).item()),
                cost_head=quantiles(instant.flatten().cpu().numpy()),cost_value=quantiles(pred_cost.flatten().detach().cpu().numpy()),
                lambda_=float(agent.model.lagrange_multiplier),mu=float(agent.model.penalty_multiplier),weight=None)


def sample_diagnostics(agent,replay,step,logs):
    state=rng_state()
    try:
        with torch.no_grad():
            samples=[distribution(agent,replay.sample_updates(1)[0]) for _ in range(4)]
        aggregate={k:np.mean([s[k] for s in samples],axis=0).tolist() for k in samples[0] if k!="n"}
        # Recompute P95 on the pooled sample rather than averaging batch quantiles.
        restore_rng(state)
        with torch.no_grad():
            raw=[replay.sample_updates(1)[0]["obs"][0].to(agent.device) for _ in range(4)]
            v=agent.model._pi(agent.model.encode(torch.cat(raw),None)).chunk(2,-1)[0].abs()
            aggregate["pre_tanh_abs_p95"]=float(torch.quantile(v.flatten(),.95))
        record(logs,dict(type="action_distribution",step=step,n=1024,**aggregate))
        if step%50_000:
            return
        if not hasattr(agent,"ood_reference"):
            if not agent.physical:
                agent.partner=assets.frozen_partner(agent.device)
                agent.phys=assets.physical_model(agent.device)
            agent.ood_reference=Reference(agent.partner,agent.device)
        obj=Objective(agent,agent.partner,agent.phys)
        blocks={(kind,h):defaultdict(list) for kind in ("real","imagined") for h in SLOTS}
        details=[]
        weight=actor_weight(step)
        assert not any(p.grad is not None for p in agent.model.parameters())
        for _ in range(8):
            dat,act,_,_=replay.packed_window(replay.sample_updates(1)[0])
            w=torch.randn((6,dat["obs"].shape[1],2),device=agent.device)
            for k,features_dict in features(agent,obj,dat,act,w).items():
                for name,v in features_dict.items():
                    if len(v):
                        blocks[k][name].append(v)
            details.append(ledger_bc(agent,obj,dat,w,weight) if agent.physical else ledger_a(agent,dat,act))
        assert not any(p.grad is not None for p in agent.model.parameters())
        ood={f"{mode}/H{time}":agent.ood_reference.compare(rows) for (mode,time),rows in blocks.items()}
        channels={k:float(np.mean([d["channel_norms"][k] for d in details])) for k in details[0]["channel_norms"]}
        record(logs,dict(type="ood_and_attribution",step=step,sampled_anchors=2048,ood=ood,channel_means=channels,
                    g=float(np.mean([d["g"] for d in details])),frac_psi_active=float(np.mean([d["eta_active"] for d in details])),
                    lambda_=details[0]["lambda_"],mu=details[0]["mu"],
                    rho_geo=float(np.mean([d["rho_geo"] for d in details])),rho_AL=float(np.mean([d["rho_AL"] for d in details])),
                    batches=details))
    finally:
        restore_rng(state)
