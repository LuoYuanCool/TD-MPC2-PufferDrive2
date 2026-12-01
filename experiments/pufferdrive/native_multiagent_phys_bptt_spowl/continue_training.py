"""Conditional 2,048-step smoke test and isolated 200K continuations from 10M."""
import argparse
from collections import defaultdict
import signal
import sys
from time import perf_counter

import numpy as np
import torch

from experiment_io import DenseBatch, OUT, SPOWL, dump, read
from offline_common import load, restore_agent, restore_rng, rng_state
from phys_bptt_agent import PhysBPTTSPOWL
from replay_mix import UpdateBatches
from spowl_agent import CostReplay, configuration, initialize, layout_for_loading
from trainer.pufferdrive import atomic_save, write_jsonl
from training import Collector

SOURCE=SPOWL/"checkpoints/resume.pt"
INITIAL=10_000_000
TARGET=10_200_000
SIZE=200_000
B2_RUN="B2_phys_detached"


def construction(source, settings, channel, coefficient, detach, *, compile=True):
    cfg, safety=configuration()
    cfg.compile=compile
    agent=PhysBPTTSPOWL(cfg,layout_for_loading(source["native_layout"]),safety,settings,channel=channel,
                       bptt_coef=coefficient,detach_bptt_dynamics=detach)
    restore_agent(agent,source)
    return cfg,agent


def pilot(source, settings, channel, detach):
    # Probe the input replay without Adam updates or environment interaction.
    # The pilot has its own learner and RNG. The smoke run reloads the exact source.
    cfg,agent=construction(source,settings,channel,.01,detach,compile=False)
    replay=CostReplay(cfg)
    replay.restore(source)
    restore_rng(source["rng"])
    batch=UpdateBatches(replay.sample_updates(1),replay)
    obs, action, *_=batch.sample()
    with torch.no_grad():
        z=agent.model.encode(obs[0],None)
        latent=[z]
        for a in action:
            z=agent.model.next(z,a,None)
            latent.append(z)
        zs=torch.stack(latent)
    params=tuple(agent.model._pi.parameters())
    action,info=agent.model.pi(zs,None)
    qs=agent.model.Q(zs,action,None,return_type="avg",detach=True)
    constraint=agent.cost_values(zs.flatten(0,1),action.flatten(0,1),detach=True).mean()-agent.model.cost_limit
    from spowl_agent import lagrangian
    psi,*_=lagrangian(constraint,agent.model.lagrange_multiplier,agent.model.penalty_multiplier)
    discount=cfg.rho**torch.arange(len(qs),device=agent.device)
    original=(-(cfg.entropy_coef*info["scaled_entropy"]+agent.scale(qs)).mean((1,2))*discount).mean()+psi
    norms=[]
    gradients=torch.autograd.grad(original,params)
    norms.append(float(torch.stack([x.square().sum() for x in gradients]).sum().sqrt()))
    agent.physical_loss(obs[0].detach()).backward()
    encoder_isolated=all(p.grad is None for p in agent.model._encoder.parameters())
    if not encoder_isolated:
        raise RuntimeError("Physical Actor objective left gradients in the encoder")
    norms.append(float(torch.stack([p.grad.square().sum() for p in params]).sum().sqrt()))
    agent.pi_optim.zero_grad(set_to_none=True)
    if not np.isfinite(norms).all() or min(norms)<=0:
        raise RuntimeError(f"Invalid smoke gradient calibration {norms}")
    coefficient=float(np.clip(.10*norms[0]/norms[1],.005,1.))
    return dict(bptt_coef=coefficient,pilot_spowl_norm=norms[0],pilot_physics_norm=norms[1],
                source=str(SOURCE),channel=channel,detach_bptt_dynamics=detach,encoder_grad_is_none=encoder_isolated)


def train(root, source, phys, channel, coefficient, detach, budget, *, smoke=False):
    for name in ("logs","checkpoints"):
        (root/name).mkdir(parents=True,exist_ok=True)
    complete=root/"logs/complete.json"
    if complete.exists():
        return read(complete)
    local=root/"checkpoints/resume.pt"
    state=load(local) if local.exists() else source
    cfg,agent=construction(state,phys,channel,coefficient,detach)
    config=dict(source["configuration"],phys_params=phys,bptt_coef=coefficient,channel=channel,
                detach_bptt_dynamics=detach,source_checkpoint=str(SOURCE),run=str(root),smoke=smoke)
    if local.exists() and state["configuration"]!=config:
        raise RuntimeError("Existing branch checkpoint configuration mismatch")
    replay=CostReplay(cfg)
    replay.restore(state)
    env=DenseBatch(cfg.drive_map_dir,cfg.drive_envs,cfg.seed,cfg.drive_workers)
    from contextlib import ExitStack
    try:
        env.restore(state["simulator"])
        coll=Collector(env)
        coll.trips.__dict__.update(state["collector"]["trips"])
        for k,v in state["collector"]["arrays"].items():
            setattr(coll,k,v)
        agent.plan_mean.copy_(state["plan_mean"])
        restore_rng(state["rng"])
        step,updates=state["step"],state["updates"]
        if not (step==updates==env.measured_steps==int(agent.model.actor_update_count)):
            raise ValueError("Source model, optimizer counters and simulator step differ")
        start_elapsed=float(state["branch_seconds"]) if local.exists() else 0.
        earlier_errors=int(state["branch_numeric_failures"]) if local.exists() else 0
        count_cost=int(state["actual_cost"])
        goal=INITIAL+budget
        begin=perf_counter()-start_elapsed
        stop=dict(requested=False)

        def orderly_exit(*_):
            stop["requested"]=True

        signal.signal(signal.SIGINT,orderly_exit)
        signal.signal(signal.SIGTERM,orderly_exit)
        with ExitStack() as stack:
            names=("training","episodes","numeric_failures")
            files={k:stack.enter_context((root/f"logs/{k}.jsonl").open("a+",buffering=1)) for k in names}
            for k,f in files.items():
                previous=state["branch_offsets"][k] if local.exists() else 0
                if f.tell()<previous:
                    raise ValueError("Partial resume has missing committed telemetry")
                f.truncate(previous)
                f.seek(0,2)
            del state

            def weights():
                return dict(model=agent.model.state_dict(),version=source["version"],step=step,updates=updates,
                            native_layout=source["native_layout"],configuration=config)

            def save_full():
                for f in files.values():
                    f.flush()
                atomic_save(dict(**weights(),optimizer=agent.optim.state_dict(),
                    policy_optimizer=agent.pi_optim.state_dict(),scale=agent.scale.state_dict(),
                    actual_cost=count_cost,branch_numeric_failures=earlier_errors,
                    branch_seconds=perf_counter()-begin,episodes=replay.num_eps,
                    episode_boundaries=list(replay.episodes),total_replay_rows=replay.total_rows,
                    buffer=replay._buffer.state_dict(),simulator=env.save(),plan_mean=agent.plan_mean.cpu(),
                    rng=rng_state(),collector=dict(trips=vars(coll.trips),arrays={k:v for k,v in vars(coll).items() if k!="trips"}),
                    branch_offsets={k:f.tell() for k,f in files.items()}),local)

            latest={}
            logs=defaultdict(float)
            tracked=("spowl_pi_grad_norm","bptt_pi_grad_norm","grad_cosine_spowl_bptt",
                     "combined_pi_grad_norm","frac_psi_active")
            since_log=step
            samples=0
            cadence=50_000
            while step<goal:
                boundary=min(goal,(step//cadence+1)*cadence)
                active=np.arange(env.size)<min(env.size,boundary-step)
                action,mean,_,bad,_=agent.step_actions(env.obs,coll.trips.length==0)
                if (active&bad).any():
                    invalid=np.flatnonzero(bad&active)
                    earlier_errors+=len(invalid)
                    for i in invalid:
                        write_jsonl(files["numeric_failures"],dict(step=step,**env.identity(i)))
                        env.open(i)
                        coll.trips.begin(env,i)
                        coll.obs[i,0]=env.obs[i]
                        agent.plan_mean[:,i].zero_()
                    active &= ~bad
                    if smoke:
                        raise ValueError("Nonfinite native exploratory smoke action")
                if not active.any():
                    raise RuntimeError("No finite active lanes remain")
                ii=np.flatnonzero(active)
                agent.plan_mean[:,ii]=mean[:,ii]
                step+=int(active.sum())
                coll.append(env,action,active,replay,files["episodes"],step)
                count_cost+=int(np.isin(env.stats["event"][active],[1,2]).sum())
                while updates<step:
                    n=min(32,step-updates)
                    batches=UpdateBatches(replay.sample_updates(n),replay)
                    acc=torch.zeros(len(tracked),device=agent.device)
                    for _ in range(n):
                        latest=agent.update(batches)
                        acc+=torch.stack([latest[k].detach() for k in tracked])
                    for k,v in zip(tracked,acc.cpu().tolist()):
                        logs[k]+=v
                    samples+=n
                    updates+=n
                if step-since_log>=2000 or step==boundary or stop["requested"]:
                    metrics={k:float(v) for k,v in latest.items()}
                    if not np.isfinite(list(metrics.values())).all() or not np.isfinite(list(logs.values())).all():
                        raise ValueError(f"Nonfinite actor or learner statistics at {step}")
                    row=dict(step=step,updates=updates,seconds=perf_counter()-begin,
                             numeric_failures=earlier_errors,latest=metrics,
                             update_means={k:logs[k]/samples for k in tracked})
                    write_jsonl(files["training"],row)
                    print(f"{root.name}: {step-INITIAL:,}/{budget:,} | {row['update_means']}",flush=True)
                    since_log=step
                    logs.clear()
                    samples=0
                if not smoke and (step==boundary or stop["requested"]):
                    save_full()
                if stop["requested"]:
                    return None
            assert step==updates==goal and env.measured_steps==goal and int(agent.model.actor_update_count)==goal
            graph=getattr(agent._update,"graph",None)
            captured=graph is not None and not getattr(agent._update,"disabled",False)
            if smoke and not captured:
                raise RuntimeError("Smoke did not successfully replay the optimizer CUDA Graph")
            final=weights()
            atomic_save(final,root/"checkpoints/final.pt")
            if not smoke:
                atomic_save(final,root/"checkpoints"/f"step-{goal:08d}.pt")
            output=dict(start=INITIAL,steps=step-INITIAL,updates=updates-INITIAL,seconds=perf_counter()-begin,
                        numeric_failures=earlier_errors,coefficient=coefficient,channel=channel,
                        path=str(root/"checkpoints/final.pt"),completed=True,cuda_graph_replayed=captured)
            dump(complete,output)
            return output
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("run",choices=("smoke","B0_spowl_cont","B1_phys_bptt",B2_RUN))
    p.add_argument("--detach-bptt",action="store_true")
    args=p.parse_args()
    gate=read(OUT/"results/gate1_summary.json")
    if not gate["passed"]:
        print("Gate 1 did not authorize training.",flush=True)
        return
    initialize()
    source=load(SOURCE)
    assert source["step"]==source["updates"]==INITIAL and source["buffer"] is not None
    phys=read(OUT/"configs/calibrated_phys_params.json")
    channel=gate["enabled_channel"]
    coefficient=OUT/"configs/bptt_training.json"
    if args.run=="smoke":
        result=read(coefficient) if coefficient.exists() else pilot(source,phys,channel,args.detach_bptt)
        state=train(OUT/"smoke",source,phys,channel,result["bptt_coef"],args.detach_bptt,2048,smoke=True)
        if state is None:
            sys.exit(75)
        if state["numeric_failures"]==0:
            dump(coefficient,result)
        else:
            raise RuntimeError("The smoke test did not satisfy the zero failure condition")
    else:
        fixed=read(coefficient)
        is_b2=args.run==B2_RUN
        enabled=args.run in ("B1_phys_bptt",B2_RUN)
        detach=is_b2 or args.detach_bptt
        assert fixed["channel"]==channel
        if is_b2:
            assert not fixed["detach_bptt_dynamics"]
            reference=load(OUT/"B1_phys_bptt/checkpoints/final.pt")["configuration"]
            assert phys==reference["phys_params"] and channel==reference["channel"]
            assert fixed["bptt_coef"]==reference["bptt_coef"] and not reference["detach_bptt_dynamics"]
            assert source["configuration"]=={k:reference[k] for k in source["configuration"]}
        else:
            assert fixed["detach_bptt_dynamics"]==args.detach_bptt
        state=train(OUT/args.run,source,phys,channel if enabled else "none",
                    fixed["bptt_coef"] if enabled else 0.,detach,SIZE)
        if state is None:
            sys.exit(75)


if __name__=="__main__":
    main()
