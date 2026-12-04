"""Step 4.1 offline Critic and gradient diagnostics."""
from collections import defaultdict
import time
import numpy as np
import torch
from setup4 import OUT,RESULTS,HORIZONS,STAGE1,read,save,agent_and_partner
from objective4 import FrozenBellman,FD64Bellman
from replay4 import exact_batches
from engineering41 import (dev_inputs,inputs,tensor_input,chosen,cost_head_near_zero,audit_decoder,
                            fd_and_connectivity,terminal_zeros,quant)
from stability41 import diagnostics


def critic_inputs(bell):
    from prepare_data import load_cache
    d=load_cache("holdout")
    manifest=read(STAGE1/"data/holdout/manifest.json")
    fields=defaultdict(list)
    sets=defaultdict(set)
    for i in range(0,len(d["obs"]),96):
        x=torch.as_tensor(np.array(d["obs"][i:i+96]),device="cuda")
        acts=torch.as_tensor(np.array(d["act"][i:i+96]),device="cuda")
        hist=torch.as_tensor(np.array(d["history"][i:i+96]),device="cuda")
        has=torch.as_tensor(np.array(d["has"][i:i+96]),device="cuda")
        valid=np.array(d["valid"][i:i+96])
        scen=np.array([r["scenario_id"] for r in manifest["windows"][i:i+96]])
        for h in HORIZONS:
            ids=valid[:,h-1]
            if not ids.any():
                continue
            sets[h].update(scen[ids].tolist())
            exact=x[ids,h]
            def q_and_grad(snapshot):
                o=snapshot.detach().requires_grad_()
                z=bell.encode(o)
                rs=bell.heads(z,bell.actor(z))
                grad=[torch.autograd.grad(v.sum(),o,retain_graph=j==0)[0] for j,v in enumerate(rs)]
                return rs,grad
            actual,grad_true=q_and_grad(exact)
            for model in ("P0","P1"):
                with torch.no_grad():
                    p=bell.roll(model,x[ids,0],h,hist=hist[ids],has=has[ids],actions=acts[ids,:h])
                pred,grad_pred=q_and_grad(p.obs[:,-1])
                for j,key in enumerate(("reward","cost")):
                    err=(pred[j]-actual[j]).detach()
                    a,b=grad_pred[j],grad_true[j]
                    norm=a.norm(dim=-1)*b.norm(dim=-1)
                    cos=(a*b).sum(-1)/norm.clamp_min(1e-20)
                    row=np.column_stack((err.cpu().numpy(),cos.detach().cpu().numpy(),
                                         (norm>1e-20).cpu().numpy()))
                    fields[(model,h,key)].append(row)
    records={}
    for (model,h,key),parts in fields.items():
        p=np.concatenate(parts)
        err=p[:,0]
        records[f"{model}/{h}/{key}"]=dict(scenarios=len(sets[h]),rows=len(p),mae=abs(err).mean(),
             rmse=np.mean(err**2)**.5,bias=err.mean(),obs_gradient_cosine=quant(p[p[:,2]>0.,1]),
             near_zero_pair_count=int((p[:,2]==0.).sum()))
    return records


def terminal_mask_comparison(bell,b):
    result={}
    with torch.no_grad():
        for model in ("P0","P1"):
            path=bell.roll(model,b["x"],5,actions=b["base"],**inputs(b))
            d_prob=bell.termination(path.z[:,1:]).sigmoid().squeeze(-1)>.5
            pred=path.alive[:,:-1]&~path.alive[:,1:]
            valid=path.alive[:,:-1]
            result[model]=dict(evaluable=int(valid.sum()),agree=int(((pred==d_prob)&valid).sum()),
                              physics_goal_steps=int(pred.sum()),implicit_goal_steps=int((d_prob&valid).sum()))
    return result


def main():
    assert read(RESULTS/"step4_0_stage1_reward_attribution.json")["status"]=="PASS"
    start=time.perf_counter()
    agent,net,state,_=agent_and_partner()
    bell=FrozenBellman(agent,net)
    model_versions=[(p,p._version) for p in (*agent.model.parameters(),*agent.model.buffers(),*net.parameters(),*net.buffers(),
                    *agent.scale.state_dict().values())]
    from temporal_ablation import guard_state
    versions=guard_state(agent)+model_versions
    data,rows=dev_inputs()
    b=tensor_input(data)
    chosen_rows=chosen(b)
    save(RESULTS/"frozen_fd_selection.json",dict(state_ids=[rows[k]["state_id"] for k in chosen_rows.tolist()],
        rule="Preselected archived event-free, active forward states, nearby moving visible vehicle, unsaturated commands, away from the goal. Selection precedes gradients."))
    design=read(OUT/"configs/design.json")
    proof=audit_decoder(bell,b)
    done={}
    done["decoder"]=proof
    done["terminal_connectivity_all_dev"]={k:terminal_zeros(bell,b,k) for k in ("P0","P1")}
    done["fp32_fd_stress"]=fd_and_connectivity(bell,b,chosen_rows,design)
    save(RESULTS/"step4_1_fp32_fd_stress.json",done["fp32_fd_stress"])
    higher=FD64Bellman(bell)
    future={name:t.double() if t.is_floating_point() else t for name,t in b.items()}
    done["fd_engineering"]=fd_and_connectivity(higher,future,chosen_rows,design)
    done["fd_engineering"]["precision"]="float64 read-only mirror for subtractive finite differences; original FP32 connectivity and residual stress are separate"
    save(RESULTS/"step4_1_fd64.json",done["fd_engineering"])
    assert done["fd_engineering"]["status"]=="PASS"
    del higher
    print("Deterministic decoder, gradient roles and finite differences verified.",flush=True)
    done["cost_head_gradients"]=cost_head_near_zero(bell,b)
    done["termination_vs_implicit"]=terminal_mask_comparison(bell,b)
    save(RESULTS/"step4_1_engineering.json",done|dict(status="PASS"))
    done["critic_input_consistency"]=critic_inputs(bell)
    print("Critic input consistency evaluated over the original Replay holdout population.",flush=True)
    save(RESULTS/"step4_1_critic_inputs.json",done["critic_input_consistency"])
    dataset=exact_batches(agent,state)
    done["gradient_stability"]=diagnostics(bell,dataset)
    assert all(p.grad is None for p in (*agent.model.parameters(),*net.parameters()))
    assert all(p._version==v for p,v in versions)
    save(RESULTS/"step4_1_offline.json",done|dict(status="PASS",elapsed_seconds=time.perf_counter()-start,
        all_model_optimizer_and_scale_versions_unchanged=True,
        discounts=dict(reward=bell.gr,cost=bell.gc),cost_limit=float(bell.dc),multipliers=[float(bell.lam),float(bell.mu)],
        grad_clip_norm=agent.cfg.grad_clip_norm,scale=float(agent.scale.value)))
    print("Step 4.1 offline audits complete; frozen weights, multipliers and scale unchanged.",flush=True)


if __name__=="__main__":
    main()
