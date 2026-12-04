"""Fixed-checkpoint paired gradients. No optimizer or environment calls."""
import itertools
import time
import torch
import numpy as np
from common_audit import CK, PHYS, RESULTS, dump, read, torch_inputs

KEYS=("000","100","010","001","110","101","011","111")
EFFECTS={"C":"100","E":"010","P":"001","CE":"110","CP":"101","EP":"011","CEP":"111"}


def factorial_loss(agent,obs,key):
    c,e,p=(digit=="1" for digit in key)
    phys=agent.physical
    encoder,state=agent.encoder_states()
    alive=phys.active(obs)
    has=torch.zeros_like(alive)
    previous=torch.zeros_like(obs[...,0:2])
    reward=torch.zeros_like(obs[...,0])
    risk=torch.zeros_like(reward)
    trace,latents=[],[]
    for k in range(agent.cfg.horizon):
        z=torch.func.functional_call(encoder,state,(obs,),strict=True)
        action=agent.model._pi(z).chunk(2,dim=-1)[0].tanh()
        post,velocity,_=phys.step(obs,action)
        r,g,comfort=phys.costs(obs,post,action,previous,has,velocity,with_comfort=True)
        trace.append(dict(pre=obs,post=post,action=action,previous=previous,velocity=velocity,
                          alive=alive,history=has,reward=r,risk=g,comfort=comfort))
        latents.append(z)
        reward=reward+agent.discount**k*torch.where(alive,r,0.)
        risk=risk+agent.discount**k*torch.where(alive,g,0.)
        alive=(alive&~phys.goal(post)).detach()
        if key=="000":
            obs=post.detach()
        elif key=="111":
            obs=post
        else:
            ego=post[...,:8]
            partner=post[...,8:225]
            road=post[...,225:]
            obs=torch.cat((ego if e else ego.detach(),partner if p else partner.detach(),
                           road if e else road.detach()),dim=-1)
        previous=action if c else action.detach()
        has=torch.ones_like(has)
    loss=-(reward/agent.cfg.horizon).mean()+phys.params.w_geo*(risk/agent.cfg.horizon).mean()
    return loss,trace,latents


def assert_forward(ref,result):
    a,trace_a,latent_a=ref
    b,trace_b,latent_b=result
    assert torch.equal(a,b)
    for u,v in zip(trace_a,trace_b,strict=True):
        assert u.keys()==v.keys()
        for k in u:
            assert torch.equal(u[k],v[k]),k
    assert all(torch.equal(u,v) for u,v in zip(latent_a,latent_b,strict=True))


def actor_grad(loss,params,encoder):
    grad=torch.autograd.grad(loss,params+encoder,allow_unused=True)
    assert all(v is None for v in grad[len(params):])
    assert all(v is not None and torch.isfinite(v).all() for v in grad[:len(params)])
    return torch.cat([v.flatten() for v in grad[:len(params)]])


def stats(values):
    x=np.asarray([v for v in values if v is not None])
    if not len(x):
        return dict(n=0,mean=None,median=None,p5=None,p95=None)
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),
                p5=float(np.percentile(x,5)),p95=float(np.percentile(x,95)))


def metrics(g,spowl):
    local=g["000"]
    baseline_norm=local.norm()
    def cosine(a,b):
        norm=a.norm()*b.norm()
        return float((a@b)/norm) if norm>1e-24 else None
    def direction(v):
        return dict(norm=float(v.norm()),cos_local=cosine(v,local),cos_spowl=cosine(v,spowl),
                    cos_full_increment=cosine(v,g["111"]-local),
                    projection_on_local=float((v@local)/baseline_norm) if baseline_norm>0 else None)
    effect={}
    for label,key in EFFECTS.items():
        sub=tuple(j for j,k in enumerate(key) if k=="1")
        term=torch.zeros_like(local)
        for flags in itertools.product((0,1),repeat=len(sub)):
            bits=["0"]*3
            for j,k in zip(sub,flags,strict=True):
                bits[j]=str(k)
            term+=(-1)**(len(sub)-sum(flags))*g["".join(bits)]
        effect[label]=term
    delta=g["111"]-local
    err=float((sum(effect.values())-delta).abs().max())
    assert err<1e-12
    return dict(groups={k:dict(norm=float(v.norm()),cos_local=cosine(v,local),cos_spowl=cosine(v,spowl))
                        for k,v in g.items()},
                increments={k:direction(v-local) for k,v in g.items()},
                effects={k:direction(v) for k,v in effect.items()},
                pairwise={k:{j:cosine(v,u) for j,u in g.items()} for k,v in g.items()},reconstruction_max_abs=err)


def aggregate(rows,key):
    record=rows[0][key]
    return {k:{j:stats([r[key][k][j] for r in rows]) for j in fields} for k,fields in record.items()}


def main():
    started=time.perf_counter()
    torch.set_num_threads(1)
    saved,_=torch_inputs()
    from continue_training import construction
    from offline_common import restore_rng
    from replay_mix import UpdateBatches
    from spowl_agent import CostReplay, initialize
    from temporal_ablation import guard_state, original_gradient, norms_and_angles
    from pool_regression import PoolRoutes, ZeroClassicRegression

    settings=read(PHYS/"configs/calibrated_phys_params.json")
    original=read(PHYS/"configs/bptt_training.json")
    historical=read(PHYS/"results/temporal_gradient_ablation.json")
    assert historical["checkpoint"]==str(CK) and historical["replay_batches"]==32
    coefficient=original["bptt_coef"]
    initialize()
    cfg,agent=construction(saved,settings,"both",coefficient,False,compile=False)
    assert (cfg.horizon,cfg.batch_size,original["channel"])==(3,256,"both")
    replay=CostReplay(cfg)
    replay.restore(saved)
    restore_rng(saved["rng"])
    holder=guard_state(agent)
    batches=UpdateBatches(replay.sample_updates(32),replay)
    agent.model.train()
    params=tuple(agent.model._pi.parameters())
    encoder=tuple(agent.model._encoder.parameters())
    rows=[]
    history_diff={}
    routes=PoolRoutes(agent.model._encoder)
    regression=ZeroClassicRegression(agent.physical)
    for i in range(32):
        obs,actions,*_=batches.sample()
        spowl=original_gradient(agent,obs,actions,params)
        anchor=obs[0].detach()
        group={}
        reference=None
        for detach,key in ((False,"111"),(True,"000")):
            agent.detach_bptt_dynamics=detach
            trace,latents=[],[]
            loss=agent.physical_loss(anchor,trace=trace,latent_trace=latents)
            orig=actor_grad(loss,params,encoder)
            result=factorial_loss(agent,anchor,key)
            assert_forward((loss,trace,latents),result)
            group[key]=actor_grad(result[0],params,encoder)
            assert torch.equal(orig,group[key]),(i,key,float((orig-group[key]).abs().max()))
            if not detach:
                reference=(loss,trace,latents)
        for key in KEYS[1:-1]:
            result=factorial_loss(agent,anchor,key)
            assert_forward(reference,result)
            group[key]=actor_grad(result[0],params,encoder)
        old=norms_and_angles(group["111"],group["000"],spowl,coefficient)
        for name,fields in old.items():
            for k,v in fields.items():
                label=f"{name}.{k}"
                delta=abs(v-historical["batches"][i][name][k])
                history_diff[label]=max(history_diff.get(label,0),delta)
        rows.append(dict(batch=i,**metrics({k:group[k].double() for k in KEYS},spowl.double()),
                         original_temporal_statistics=old))
        with torch.no_grad():
            routes.replay(agent.physical,obs,actions,reference[1])
            regression.add("replay",obs[:-1].flatten(0,1),actions.flatten(0,1),history_sensor=True)
        print(f"Factorial batch {i+1}/32 exact endpoint gradients and eight identical forward passes",flush=True)
    with torch.no_grad():
        routes.probe(agent.physical)
        regression.calibration()
    assert all(t._version==v for t,v in holder)
    assert all(p.grad is None for p in agent.model.parameters())
    payload=dict(status="PASS" if regression.report()["status"]=="PASS" else "FAIL",
                checkpoint=str(CK),batches=32,batch_size=256,horizon=3,device=torch.cuda.get_device_name(),
                bptt_coef=coefficient,w_geo=settings["w_geo"],endpoints_bitwise_equal=True,
                forward_bitwise_equal=True,encoder_grads_all_none=True,parameter_optimizer_versions_unchanged=True,
                historical_statistics_max_absolute_differences=history_diff,
                max_vector_reconstruction_error=max(row["reconstruction_max_abs"] for row in rows),
                groups=aggregate(rows,"groups"),increments=aggregate(rows,"increments"),
                effects=aggregate(rows,"effects"),pairwise_cosine=aggregate(rows,"pairwise"),
                maxpool=routes.report(),zero_init=regression.report(),per_batch=rows,
                elapsed_seconds=time.perf_counter()-started)
    dump(RESULTS/"stage0_gradient_factorial.json",payload)
    print(f'Gradient endpoints exact. Zero-init regression {payload["zero_init"]["status"]}. '
          f'Elapsed {payload["elapsed_seconds"]:.1f}s',flush=True)


if __name__=="__main__":
    main()
