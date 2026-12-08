"""Local v2 learner and exact gradient/activation telemetry."""
import json
from collections import defaultdict

import numpy as np
import torch

from common_v2 import CONFIG,FROZEN_MASTER,INITIAL,PROTOCOL,assets,Replay
from runtime import actor_weight, pack, record, seed_master_rng
from learner05 import Learner,configuration,layout_for_loading,lagrangian
from objective_v2 import (ObjectiveV2,assert_sample,check_bounds,cos,inputs,install_policy,norm,vector)
from offline_common import rng_state,restore_rng
from telemetry import Reference,BLOCKS,SLOTS
from check02 import transform


CHANNELS=("reward","geo","AL","entropy","presat")


class LearnerV2(Learner):
    def __init__(self,cfg,layout,safety,arm,coef,fused):
        super().__init__(cfg,layout,safety,arm,fused=fused)
        self.sat_coefficient=float(coef)
        install_policy(self.model)

    def update_pi(self,zs,task):
        obj=ObjectiveV2(self,self.partner,self.phys)
        obj.tensor_step=self.fused_step
        terms,tr=obj.rollout_v2(self.history_payload,self.cfg.horizon,self.arm=="B")
        weight=self.terminal_weight
        returns=terms[:-1,0].sum(0)+weight*terms[-1,0]
        with torch.no_grad():
            self.scale.update(returns.detach().unsqueeze(-1))
        total,channels,_=obj.losses(terms,self.scale.value.detach().clone().squeeze(),weight,self.sat_coefficient)
        violation=terms[:,2].sum(0).mean()-obj.d_c
        psi,lam,mu=lagrangian(violation,obj.lambda_,obj.mu,self.safe["lagrange_max"],self.safe["penalty_rate"])
        params=tuple(self.model._pi.parameters())
        for p,g in zip(params,torch.autograd.grad(total,params),strict=True):
            p.grad=g
        grad=torch.nn.utils.clip_grad_norm_(params,self.cfg.grad_clip_norm)
        self.pi_optim.step()
        self.pi_optim.zero_grad(set_to_none=True)
        with torch.no_grad():
            self.model.lagrange_multiplier.copy_(torch.where(weight>0,lam,obj.lambda_))
            self.model.penalty_multiplier.copy_(torch.where(weight>0,mu,obj.mu))
            self.model.actor_update_count.add_(1)
            self.last_sample={k:torch.stack(tr[k]).detach() for k in ("actions","mu","u","std","alive")}
        return dict(pi_loss=total,pi_grad_norm=grad,pi_scale=self.scale.value,
                    phi_AL=weight*psi,loss_presat=channels[:,4].sum(),w_term=weight,
                    constraint_violation=violation,window_cost=terms[:-1,2].sum(0).mean(),
                    tail_cost=terms[-1,2].mean(),frac_psi_active=((weight>0)&(obj.lambda_+obj.mu*violation>0)).float(),
                    lagrange_multiplier=self.model.lagrange_multiplier,penalty_multiplier=self.model.penalty_multiplier)


def settings():
    d=json.loads(CONFIG.read_text())
    assert d["version"]=="v2_unsat" and d["H"]==5 and d["seed"]==1 and d["lambda_sat"] in (.005,.01,.02,.05)
    assert (d["log_std_min"],d["log_std_max"],d["log_std_dif"])==(-5.,-.5,4.5)
    return d


def make_v2(arm,*,fused=True,capacity=None):
    d=settings()
    master=torch.load(FROZEN_MASTER,map_location="cpu",weights_only=False,mmap=True)
    cfg,safety=configuration()
    cfg.horizon=5
    cfg.compile=False
    cfg.log_std_min=-5.
    cfg.log_std_max=-.5
    if capacity is not None:
        cfg.buffer_size=capacity
    assert (cfg.seed,cfg.drive_envs,cfg.batch_size,cfg.seed_steps)==(1,16,256,1000)
    agent=LearnerV2(cfg,layout_for_loading(master["native_layout"]),safety,arm,d["lambda_sat"],fused)
    agent.model.load_state_dict(master["model"],strict=True)
    agent.optim.load_state_dict(master["optimizer"])
    agent.pi_optim.load_state_dict(master["pi_optimizer"])
    agent.scale.load_state_dict(master["scale"])
    check_bounds(agent.model)
    assert agent.discount==.95 and agent.cost_discount==.997
    seed_master_rng(master)
    return agent,master["native_layout"]


def cut_config():
    cfg=settings()
    return {k:cfg[k] for k in ("version","H","seed","lambda_sat","log_std_min","log_std_max","log_std_dif","mu_margin","softplus_beta")}


def actual_stats(batch):
    keep=batch["alive"]
    values={k:batch[k][keep] for k in ("actions","mu","u","std")}
    assert len(values["mu"])>0
    assert_sample(values["actions"],{"u_raw":values["u"],"mu_raw":values["mu"],"mean":values["mu"].tanh()})
    with torch.enable_grad():
        u=values["u"].detach().requires_grad_(True)
        (j,)=torch.autograd.grad(u.tanh().sum(),u)
    def scalar(t):
        return float(t)
    def activation(x):
        q=torch.quantile(x.abs(),x.new_tensor([.5,.95]),dim=0)
        return dict(P50=q[0].tolist(),P95=q[1].tolist(),max=x.abs().amax(0).tolist())
    def derivative(j):
        return dict(exact_zero=scalar((j==0).float().mean()),
                    lt_1e3=scalar((j<1e-3).float().mean()),
                    P5=scalar(torch.quantile(j,.05)),P50=scalar(torch.quantile(j,.50)),P95=scalar(torch.quantile(j,.95)))
    mu=values["mu"]
    st=values["std"]
    a=values["actions"]
    axis=("longitudinal","steering")
    return dict(samples=len(a),jacobian={"all":derivative(j.flatten()),**{name:derivative(j[:,i]) for i,name in enumerate(axis)}},
                mu_raw_abs={"all":activation(mu.flatten()),"per_action":activation(mu)},
                u_raw_abs={"all":activation(u.detach().flatten()),"per_action":activation(u.detach())},
                mu_abs_ge_9=dict(all=scalar((mu.abs()>=9).float().mean()),per_action=(mu.abs()>=9).float().mean(0).tolist()),
                std=dict(mean=scalar(st.mean()),P95=scalar(torch.quantile(st.flatten(),.95)),
                         per_action_mean=st.mean(0).tolist(),per_action_P95=torch.quantile(st,.95,dim=0).tolist()),
                saturated=dict(accel=scalar((a[:,0]>.95).float().mean()),brake=scalar((a[:,0]<-.95).float().mean()),
                               longitudinal=scalar((a[:,0].abs()>.95).float().mean()),steering=scalar((a[:,1].abs()>.95).float().mean()),
                               steering_positive=scalar((a[:,1]>.95).float().mean()),
                               steering_negative=scalar((a[:,1]<-.95).float().mean()),
                               total=scalar((a.abs()>.95).float().mean())))


def paired_objective(agent, obj, data, weight, *, check=False):
    saved=rng_state()
    if check:
        check_bounds(agent.model)
    c,tr_c=obj.rollout_v2(inputs(data),5,False,verify=True)
    restore_rng(saved)
    b,tr_b=obj.rollout_v2(inputs(data),5,True,verify=True)
    scale=agent.scale.value.squeeze().detach()
    c_total,c_l,k=obj.losses(c,scale,weight,agent.sat_coefficient)
    b_total,b_l,_=obj.losses(b,scale,weight,agent.sat_coefficient,kappa=k)
    params=tuple(agent.model._pi.parameters())
    local_w=vector(b_l[:-1].sum(),params)
    local_t=vector(b_l[-1].sum(),params)
    window_c=vector(c_l[:-1].sum(),params)
    terminal_c=vector(c_l[-1].sum(),params)
    temporal_w=window_c-local_w
    temporal_t=terminal_c-local_t
    used=b_l if agent.arm=="B" else c_l
    grads=[vector(used[:,i].sum(),params) for i in range(5)]
    stats=[norm(g) for g in grads]
    output=dict(channel_norms=dict(zip(CHANNELS,stats)),
                rho_presat=stats[4]/(stats[0]+1e-8),rho_presat_total=stats[4]/(sum(stats[:4])+1e-8),
                cos_presat_reward=cos(grads[4],grads[0]),
                rho_geo=stats[1]/(stats[0]+1e-8),rho_AL=stats[2]/(stats[0]+1e-8),
                cos_win_local_temporal=cos(local_w,temporal_w),
                cos_window_terminal=cos(local_w,local_t) if agent.arm=="B" else cos(window_c,terminal_c),
                term_q=float(c[-1,0].detach().mean()),term_c=float(c[-1,2].detach().mean()),
                G_win_local=norm(local_w),G_win_temporal=norm(temporal_w),G_term_local=norm(local_t),G_term_temporal=norm(temporal_t),
                g=float(c[:,2].sum(0).detach().mean()-obj.d_c),weight=weight)
    if check:
        ca,ba=(torch.stack(t["actions"]) for t in (tr_c,tr_b))
        assert all(torch.equal(x,y) for x,y in zip(tr_c["alive"],tr_b["alive"],strict=True))
        g_c=vector(c_total,params); g_b=vector(b_total,params)
        b_ledger=sum((vector(b_l[:,i].sum(),params) for i in range(5)),torch.zeros_like(g_b))
        c_ledger=sum((vector(c_l[:,i].sum(),params) for i in range(5)),torch.zeros_like(g_c))
        err=lambda a,b:float((a-b).abs().max())
        modes={}
        for key,ch,tr in (("B",b_l,tr_b),("C",c_l,tr_c)):
            v=[]
            for t in range(1,6):
                own=list(tr["actions"][:t])
                through=torch.autograd.grad(ch[t].sum(),own,retain_graph=True,allow_unused=True)
                v.append(max((norm(g) if g is not None else 0.) for g in through))
            modes[key]=dict(window=max(v[:-1]),terminal=v[-1])
        cert=dict(loss_abs=float((b_total-c_total).detach().abs()),action_max_abs=err(ca.detach(),ba.detach()),
                  five_channel_B=err(g_b,b_ledger),five_channel_C=err(g_c,c_ledger),
                  four_way=err(g_c,local_w+temporal_w+local_t+temporal_t),raw_cross_step=modes)
        assert max(cert[k] for k in ("loss_abs","action_max_abs","five_channel_B","five_channel_C","four_way"))<1e-6,cert
        assert modes["B"]["window"]==modes["B"]["terminal"]==0
        assert modes["C"]["window"]>0 and modes["C"]["terminal"]>0,cert
        output["proof"]=cert
    tr=tr_b if agent.arm=="B" else tr_c
    return output,{k:torch.stack(t).detach() for k,t in tr.items()}


def samples(learner,replay,step, *, deep=False):
    state=rng_state()
    try:
        obj=ObjectiveV2(learner,learner.partner,learner.phys)
        count=16 if deep else 2
        details=[]
        acts=defaultdict(list)
        ood={(kind,h):defaultdict(list) for kind in ("real","imagined") for h in SLOTS}
        if not hasattr(learner,"ood_reference"):
            learner.ood_reference=Reference(learner.partner,learner.device)
        for _ in range(count):
            data,a,_,_=pack(replay)
            facts,tr=paired_objective(learner,obj,data,actor_weight(step))
            details.append(facts)
            for k in ("actions","mu","u","std","alive"):
                acts[k].append(tr[k])
            for h in SLOTS:
                source={"real":(data["obs"][h],data["partner_history"][h],data["partner_has"][h],
                                a[h] if h<5 else tr["actions"][h]),
                        "imagined":tuple(tr[k][h][tr["alive"][h]] for k in ("obs","history","has","actions"))}
                for mode,values in source.items():
                    f=transform(*(v.detach().cpu().numpy() for v in values),obj.net.tau)
                    for key in BLOCKS:
                        if len(f[key][0]):
                            ood[mode,h][key].append(f[key][0])
        summary={k:float(np.mean(x)) if x else None
                 for k in ("rho_presat","rho_presat_total","cos_presat_reward","rho_geo","rho_AL",
                           "cos_win_local_temporal","cos_window_terminal","g","term_q","term_c",
                           "G_win_local","G_win_temporal","G_term_local","G_term_temporal")
                 if (x:=[d[k] for d in details if d[k] is not None]) is not None}
        output=dict(type="mechanism",step=step,batches=count,trajectory_actual_sampling=actual_stats({k:torch.cat(t,dim=1) for k,t in acts.items()}),
                    details=details,mean=summary,
                    ood={f"{kind}/H{h}":learner.ood_reference.compare(groups) for (kind,h),groups in ood.items()})
        if hasattr(learner,"last_sample"):
            output["last_formal_update"]=actual_stats(learner.last_sample)
        check_bounds(learner.model)
        return output
    finally:
        restore_rng(state)
