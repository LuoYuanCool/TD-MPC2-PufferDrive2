"""Compare full and detached physical Actor gradients without a training update."""
from collections import OrderedDict
from itertools import combinations
from time import perf_counter

from experiment_io import OUT, dump, load, physical, read
import numpy as np
import torch

from continue_training import SOURCE, construction
from offline_common import restore_rng, rng_state
from replay_mix import UpdateBatches
from spowl_agent import CostReplay, initialize, lagrangian

BATCHES=32
EPS=1e-12


def gradient(loss,params):
    return torch.cat([v.flatten() for v in torch.autograd.grad(loss,params)])


def action_matrix(phys):
    # A moving ego, a nearby car and road edge create nonflat reward and risk.
    x=torch.zeros((4,1121),dtype=torch.float64)
    x[:,:3]=torch.tensor([.2,.02,.075],dtype=x.dtype)
    x[:,3],x[:,4],x[:,7]=.12,.16,1/3
    d=x.dtype
    x[:,8:15]=torch.tensor([.095,0.,.12,.16,1.,0.,.065],dtype=d)
    x[:,9]=torch.tensor([.004,.014,-.012,.019],dtype=d)
    x[:,225:232]=torch.tensor([0.,-.025,.18,.001,1.,0.,2.],dtype=d)
    x[:,232:239]=torch.tensor([.05,0.,.18,.001,1.,0.,0.],dtype=d)
    commands=torch.tensor([[.03,.052],[.07,-.019],[-.01,.049]],dtype=d)
    results={}
    traces=[]
    for mode in (False,True):
        actions=tuple(z.expand(4,-1).clone().requires_grad_() for z in commands)
        trace=[]
        phys.rollout(x,3,gamma=.95,actions=actions,previous=torch.zeros((4,2),dtype=d),
                     history=torch.ones(4,dtype=torch.bool),detach_dynamics=mode,trace=trace)
        matrices={}
        for field in ("reward","risk","comfort","objective"):
            mat=np.zeros((3,3))
            for i,step in enumerate(trace):
                selected=(-step["reward"]+phys.params.w_geo*step["risk"]) if field=="objective" else step[field]
                g=torch.autograd.grad((selected*step["alive"]).sum(),actions,retain_graph=True,allow_unused=True)
                for j,value in enumerate(g):
                    if value is not None:
                        assert torch.isfinite(value).all()
                        mat[i,j]=float(value.norm())
                        assert (i>=j if not mode else i==j) or torch.count_nonzero(value)==0, (mode,field,i,j)
            matrices[field]=mat.tolist()
        results["local" if mode else "full"]=matrices
        traces.append(trace)
    assert all(torch.equal(row[k],other[k]) for row,other in zip(*traces,strict=True) for k in row)
    for field in ("reward","risk","comfort","objective"):
        assert np.any(np.diag(results["local"][field])>0.), field
        assert np.any(np.tril(results["full"][field],k=-1)!=0.), field
    return results


def original_gradient(agent, obs, actions, params):
    # Match the original Actor loss, including the scale that RunningScale
    # would use for this batch. Compute it out of place so the snapshot stays fixed.
    with torch.no_grad():
        z=agent.model.encode(obs[0],None)
        path=[z]
        for a in actions:
            z=agent.model.next(z,a,None)
            path.append(z)
        zs=torch.stack(path)
    action,info=agent.model.pi(zs,None)
    qs=agent.model.Q(zs,action,None,return_type="avg",detach=True)
    with torch.no_grad():
        q5,q95=agent.scale._percentile(qs[0].detach())
        effective_scale=agent.scale.value.lerp((q95-q5).clamp_min(1.),agent.cfg.tau)
    rho=agent.cfg.rho**torch.arange(len(qs),device=agent.device)
    primary=(-(agent.cfg.entropy_coef*info["scaled_entropy"]+qs/effective_scale).mean((1,2))*rho).mean()
    c=agent.cost_values(zs.flatten(0,1),action.flatten(0,1),detach=True).mean()
    psi,*_=lagrangian(c-agent.model.cost_limit,agent.model.lagrange_multiplier,agent.model.penalty_multiplier,
                     agent.safe["lagrange_max"],agent.safe["penalty_rate"])
    return gradient(primary+psi,params)


def norms_and_angles(full,local,spowl,coefficient):
    vectors=OrderedDict(full=full,local=local,temporal=full-local,spowl=spowl)
    assert all(torch.isfinite(g).all() for g in vectors.values())
    n={name:g.norm() for name,g in vectors.items()}
    ratios=dict(temporal_to_full=n["temporal"]/(n["full"]+EPS),
                temporal_to_local=n["temporal"]/(n["local"]+EPS),
                weighted_temporal_to_spowl=coefficient*n["temporal"]/(n["spowl"]+EPS),
                weighted_full_to_spowl=coefficient*n["full"]/(n["spowl"]+EPS),
                weighted_local_to_spowl=coefficient*n["local"]/(n["spowl"]+EPS))
    cosine={f"{a}_vs_{b}":vectors[a]@vectors[b]/(n[a]*n[b]).clamp_min(EPS) for a,b in combinations(vectors,2)}
    return dict(norms={k:float(v) for k,v in n.items()},ratios={k:float(v) for k,v in ratios.items()},
                cosine={k:float(v) for k,v in cosine.items()})


def guard_state(agent):
    tensors=list(agent.model.parameters())+list(agent.model.buffers())+list(agent.scale.state_dict().values())
    tensors.extend(v for opt in (agent.optim,agent.pi_optim) for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
    return [(x,x._version) for x in tensors]


def quick_pair(agent, obs, params):
    trace=[]
    latents=[]
    tested=[]
    state=rng_state()
    for detach in (False,True):
        restore_rng(state)
        agent.detach_bptt_dynamics=detach
        trace.append([])
        latents.append([])
        loss=agent.physical_loss(obs,trace=trace[-1],latent_trace=latents[-1])
        enc=tuple(agent.model._encoder.parameters())
        grad=torch.autograd.grad(loss,params+enc,allow_unused=True)
        assert all(v is None for v in grad[len(params):]) and all(p.grad is None for p in enc)
        tested.append((loss.detach(),torch.cat([v.flatten() for v in grad[:len(params)]])))
    assert torch.equal(tested[0][0],tested[1][0])
    assert all(torch.equal(u,v) for u,v in zip(*latents,strict=True))
    assert all(torch.equal(u[k],v[k]) for u,v in zip(*trace,strict=True) for k in u)
    assert not torch.equal(tested[0][1],tested[1][1])
    for k in range(1,3):
        step=trace[1][k]
        assert not step["pre"].requires_grad and not step["previous"].requires_grad
        assert not latents[1][k].requires_grad and step["action"].requires_grad
        assert step["post"].requires_grad and step["velocity"].requires_grad
    assert all(not x["alive"].requires_grad and not x["history"].requires_grad for x in trace[1])
    restore_rng(state)
    return dict(forward_states_masks_latents_equal=True,physical_loss_equal=True,
                physical_loss=float(tested[0][0]),encoder_grads_none=True,actor_gradient_diff_norm=float((tested[0][1]-tested[1][1]).norm()))


def main():
    started=perf_counter()
    settings=read(OUT/"configs/calibrated_phys_params.json")
    original=read(OUT/"configs/bptt_training.json")
    coefficient=original["bptt_coef"]
    torch.set_num_threads(1)
    matrices=action_matrix(physical(settings,"cpu").double())
    initialize()
    saved=load(SOURCE)
    assert saved["step"]==saved["updates"]==10_000_000 and original["channel"]=="both"
    cfg,agent=construction(saved,settings,"both",coefficient,False,compile=False)
    assert cfg.horizon==3 and cfg.batch_size==256
    replay=CostReplay(cfg)
    replay.restore(saved)
    restore_rng(saved["rng"])
    holder=guard_state(agent)
    # Sampling the cached replay is read-only. Actor draws and physical
    # rollouts see the exact same fixed 10M weights throughout.
    batches=UpdateBatches(replay.sample_updates(BATCHES),replay)
    rows=[]
    agent.model.train()
    for i in range(BATCHES):
        obs,actions,*_=batches.sample()
        params=tuple(agent.model._pi.parameters())
        if i==0:
            pair=quick_pair(agent,obs[0].detach(),params)
        spowl=original_gradient(agent,obs,actions,params)
        agent.detach_bptt_dynamics=False
        full=gradient(agent.physical_loss(obs[0].detach()),params)
        agent.detach_bptt_dynamics=True
        local=gradient(agent.physical_loss(obs[0].detach()),params)
        rows.append(dict(batch=i,**norms_and_angles(full,local,spowl,coefficient)))
    assert all(t._version==v for t,v in holder)
    assert all(p.grad is None for p in agent.model.parameters())
    stats={}
    for category in ("norms","ratios","cosine"):
        stats[category]={}
        for key in rows[0][category]:
            values=np.array([r[category][key] for r in rows])
            stats[category][key]=dict(mean=float(values.mean()),median=float(np.median(values)),
                                     p5=float(np.percentile(values,5)),p95=float(np.percentile(values,95)))
    dump(OUT/"results/temporal_gradient_ablation.json",dict(
        checkpoint=str(SOURCE),steps=saved["step"],replay_batches=BATCHES,batch_size=cfg.batch_size,H=3,
        bptt_coef=coefficient,w_geo=settings["w_geo"],same_checkpoint_unchanged=True,parameter_or_optimizer_updates=0,
        eps=EPS,tests=pair,action_gradient_matrices=matrices,summary=stats,batches=rows,time_seconds=perf_counter()-started))
    print(f"Memory checks and {BATCHES} paired replay batches passed in {perf_counter()-started:.1f}s.",flush=True)


if __name__=="__main__":
    main()
