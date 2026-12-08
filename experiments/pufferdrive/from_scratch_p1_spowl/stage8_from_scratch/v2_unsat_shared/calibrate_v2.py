"""Freeze lambda_sat before formal updates using paired differentiable probes."""
import json

import numpy as np
import torch
from tensordict import TensorDict

from common_v2 import (CONFIG, MASTER, OLD_500, OLD_REPLAY, INITIAL,FROZEN_MASTER,SHARED,assets,
                       old_learner,save,write_json,configure_device)
from runtime import exploration
from objective_v2 import ObjectiveV2, install_policy, mean_probe, vector, cos, norm, sat
from offline_common import rng_state,restore_rng


CANDIDATES=(.005,.01,.02,.05)
LEVELS=(2.2,3.,5.,9.,25.)
ANCHORS=4
ANCHOR_SEED=20261206


def windows(path,count,seed):
    state=torch.load(path,map_location="cpu",mmap=True,weights_only=False)
    b=state["buffer"]
    boundaries=np.asarray(b["episode_boundaries"],dtype=np.int64)
    choices=boundaries[:,1]-5
    idx=np.flatnonzero(choices>0)
    rnd=np.random.default_rng(seed)
    starts=rnd.choice(idx,size=(count,256))
    starts=boundaries[starts,0]+(rnd.random(starts.shape)*choices[starts]).astype(int)
    store=b["buffer"]["_storage"]["_storage"]
    for row in starts:
        assert torch.equal(store["episode"][row],store["episode"][row+5])
        yield tuple(store[k][row].to("cuda") for k in ("obs","partner_history","partner_has",
                                                   "prev_action","has_prev","anchor_first_lifecycle"))


def initial():
    from common_v2 import save
    exploration(output=INITIAL)
    if not FROZEN_MASTER.exists():
        s=torch.load(MASTER,map_location="cpu",mmap=True,weights_only=False)
        m=dict(s["model"])
        m["log_std_min"]=torch.full_like(m["log_std_min"],-5.,dtype=torch.float32)
        m["log_std_dif"]=torch.full_like(m["log_std_dif"],4.5,dtype=torch.float32)
        s=dict(s,model=m,config=dict(s["config"],log_std_min=-5.,log_std_max=-.5),distribution_version="v2_unsat",initial_state_unchanged_except_std_bounds=True)
        save(FROZEN_MASTER,s,immutable=True)


def records(agent,batches,level,weight):
    named=list(agent.model._pi.named_parameters())
    params=tuple(p for _,p in named)
    sl=[]; start=0
    for name,p in named:
        sl.append((name,slice(start,start+p.numel())))
        start+=p.numel()
    obj=ObjectiveV2(agent,agent.partner,agent.phys)
    result=[]
    vectors=[]
    for seed,data in enumerate(batches,ANCHOR_SEED):
        torch.manual_seed(seed)
        with mean_probe(agent.model,level):
            terms,tr=obj.rollout_v2(data,5,False,verify=True)
            total,channels,_=obj.losses(terms,agent.scale.value.detach().squeeze(),weight,1.)
            a=vector(channels[:,4].sum(),params)
            b=vector(channels[:,0].sum(),params)
            other=[vector(channels[:,i].sum(),params) for i in (1,2,3)]
        n=norm(a); r=norm(b)
        record=dict(mu_abs_mean=float(torch.stack(tr["mu"]).detach().abs().mean()),
                    presat_unweighted=n,reward=r,cos=cos(a,b),others=[norm(v) for v in other],
                    layers={k:dict(unit_presat=norm(a[i]),reward=norm(b[i])) for k,i in sl})
        result.append(record)
        vectors.append((a,b,*other))
    pooled=[torch.stack([item[i] for item in vectors]).mean(0) for i in range(5)]
    an,bn=map(norm,pooled[:2])
    other=[norm(v) for v in pooled[2:]]
    return dict(batches=result,candidates=[dict(lambda_sat=c,presat_norm=c*an,reward_norm=bn,
                rho_presat=c*an/(bn+1e-8),rho_presat_total=c*an/(bn+sum(other)+1e-8),
                cosine=cos(pooled[0],pooled[1]),
                layers={k:dict(presat=c*norm(pooled[0][i]),reward=norm(pooled[1][i]),
                               combined=norm(pooled[1][i]+c*pooled[0][i])) for k,i in sl})
                                    for c in CANDIDATES])


def main():
    if CONFIG.exists(): return
    configure_device()
    initial()
    init_agent=old_learner(MASTER)
    install_policy(init_agent.model)
    frozen=torch.load(FROZEN_MASTER,map_location="cpu",weights_only=False,mmap=True)
    init_agent.model.load_state_dict(frozen["model"],strict=True)
    a=list(windows(INITIAL,ANCHORS,ANCHOR_SEED))
    gathered={"init":records(init_agent,a,None,0.)}
    for level in LEVELS:
        gathered[str(level)]=records(init_agent,a,level,0.)
        print("calibration probe",level, [round(v["rho_presat"],5) for v in gathered[str(level)]["candidates"]],flush=True)
    eligible=[r["lambda_sat"] for r in gathered["init"]["candidates"] if r["rho_presat"]<=.05]
    if not eligible:
        write_json(SHARED/"calibration_stop.json",dict(status="STOP",reason="No frozen candidate satisfies rho_presat(init)<=0.05",measurements=gathered))
        raise RuntimeError("No permissible lambda_sat candidate")
    old=old_learner(OLD_500)
    old_state=torch.load(OLD_REPLAY, map_location="cpu",mmap=True,weights_only=False)
    old.scale.load_state_dict(old_state["scale"])
    install_policy(old.model,bounded=True)
    gathered["old500"]=records(old,list(windows(OLD_REPLAY,ANCHORS,ANCHOR_SEED)),None,1.)
    p=[r for r in gathered["3.0"]["candidates"] if r["lambda_sat"] in eligible]
    chosen=min(p,key=lambda r:(abs(r["rho_presat"]-1),r["lambda_sat"]!=.02))
    mu=torch.tensor(LEVELS,device="cuda",requires_grad=True)
    g,=torch.autograd.grad(sat(mu[:,None]).sum(),mu)
    config=dict(version="v2_unsat",H=5,seed=1,lambda_sat=chosen["lambda_sat"],
            log_std_min=-5.,log_std_max=-.5,log_std_dif=4.5,mu_margin=2.2,softplus_beta=5.,
            candidate_values=CANDIDATES,initial_rho_max=.05,probe_target=3.,probe_rule="same Actor, Replay, perturbed input and noise for both gradients",
            samples_per_distribution=ANCHORS*256,aggregation="Norms of pooled mean gradients across the four paired batches",
            equal_batch_eps_seed=ANCHOR_SEED,eligible=eligible,chosen_probe=chosen,
            pullback_slopes={str(float(x)):{str(c):float(y)*c for c in CANDIDATES} for x,y in zip(mu.detach().tolist(),g.tolist())},
            measurements=gathered)
    write_json(CONFIG,config)
    CONFIG.chmod(0o444)
    print("Frozen lambda_sat",chosen["lambda_sat"],"probe ratio",chosen["rho_presat"],flush=True)


if __name__=="__main__":main()
