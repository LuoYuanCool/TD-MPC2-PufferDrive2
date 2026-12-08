"""Native lifecycle, deterministic equivalence and temporary throughput diagnostics."""
from copy import deepcopy
from io import StringIO
import gc
from time import perf_counter
import traceback

import numpy as np
import torch

from io05 import MASTER, PROTOCOL, dump, seed_one
from assets import PHYS, SEED, physical_model, read
from lifecycle05 import ExtendedCostReplay, LifecycleBatch, LifecycleCollector
from learner05 import Learner, configuration, layout_for_loading
from objective05 import absorb
from offline_common import restore_rng, rng_state
from physical05 import ProbeBatch, cached_builds
from trainer.pufferdrive import CapturedUpdate


def snapshot(agent):
    return deepcopy(dict(model=agent.model.state_dict(), optim=agent.optim.state_dict(),
                         pi=agent.pi_optim.state_dict(), scale=agent.scale.state_dict(),
                         plan=agent.plan_mean.detach().clone()))


def restore_model(agent, state):
    agent.model.load_state_dict(state["model"],strict=True)
    # Each optimizer takes its own moment tensors.
    agent.optim.load_state_dict(deepcopy(state["optim"]))
    agent.pi_optim.load_state_dict(deepcopy(state["pi"]))
    agent.scale.load_state_dict(state["scale"])
    agent.plan_mean.copy_(state["plan"])


def max_diff(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys(), (a.keys(),b.keys())
        return max((max_diff(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,(tuple,list)):
        return max((max_diff(x,y) for x,y in zip(a,b,strict=True)),default=0.)
    if isinstance(a,(torch.Tensor,np.ndarray)):
        if isinstance(a,np.ndarray):
            if a.dtype.kind not in "ifub":
                return 0. if np.array_equal(a,b) else float("inf")
            a,b=torch.as_tensor(a),torch.as_tensor(b)
        assert a.shape==b.shape and a.dtype==b.dtype
        if not a.numel() or torch.equal(a,b):
            return 0.
        if a.is_floating_point():
            return float((a.to(torch.float64)-b.to(torch.float64)).abs().max().item())
        return float("inf")
    return 0. if a==b else float("inf")


class LifecycleProbe(LifecycleBatch, ProbeBatch):
    pass


def collect_fixture(cfg):
    source = read(PHYS/"stage7_critic_calibration/configs/cal_split.json")["cal_train"]
    nearby=[r for r in source if r["distance"]<=2]
    farther=[r for r in source if r["distance"]>20]
    maps = [r["map_id"] for r in (nearby[:8]+farther[:8])]
    assert len(maps)==16
    env = LifecycleProbe(cfg.drive_map_dir,len(maps),SEED,cfg.drive_workers,map_ids=maps,evaluation=True)
    fixture = deepcopy(cfg)
    fixture.buffer_size=4096
    replay=ExtendedCostReplay(fixture)
    collector=LifecycleCollector(env)
    output=StringIO()
    phys=physical_model(env.h.device)
    turns,matched,false_pos,native_goals,post_incident,env_steps = 0,0,0,0,0,0
    enabled=np.ones(env.size,dtype=bool)
    generator=np.random.default_rng(SEED+43)
    wanted=np.zeros(env.size,dtype=bool)
    try:
        for _ in range(90):
            first=env.first_lifecycle.copy()
            plan=generator.uniform(-1.,1.,(env.size,2)).astype(np.float32)
            plan[:8]=0.
            collector.append(env,plan,enabled,replay,output,env_steps)
            native=env.stats["terminal"].astype(bool)
            g=phys.goal(torch.as_tensor(env.dense.post,device=env.h.device)).cpu().numpy()
            old=torch.ones(env.size,dtype=torch.bool)
            alive,_=absorb(old,torch.from_numpy(first),torch.from_numpy(g))
            hit=~alive.numpy()
            assert np.all(env.dense.marker[enabled]>0)
            assert np.array_equal(hit[enabled],(native & first)[enabled]), "Physical absorption and native termination disagree"
            wanted |= enabled & native
            native_goals += int((enabled & native & first).sum())
            relived = enabled & ~first & ~env.replaced
            turns += int(relived.sum())
            false_pos += int((relived & hit).sum())
            matched += int((relived & g).sum())
            post_incident += int((relived & np.isin(env.stats["event"],(1,2))).sum())
            env_steps += int(enabled.sum())
            enabled &= ~(env.stats["truncated"].astype(bool) | env.replaced)
        assert native_goals > 0 and turns > 0 and false_pos==0 and matched>0
        tx = replay.sample_updates(1)[0]
        assert not (tx["map_instance"] != tx["map_instance"][:1]).any()
        missing=tx[:,0].clone().exclude("first_lifecycle","anchor_first_lifecycle","map_instance")
        try:
            replay.add(missing)
        except ValueError:
            refused=True
        else:
            refused=False
        assert refused
        metrics=dict(status="PASS", native_goals=native_goals,scenes_reached=int(wanted.sum()),
                    real_respawn_rows=turns,geometric_goal_after_respawn=matched,absorbed_after_respawn=false_pos,
                    incidents_in_post_goal_lifecycle=post_incident,old_replay_refused=True,
                    native_steps=env_steps,valid_replay_rows=replay.total_rows,episodes=replay.num_eps)
        dump("lifecycle.json",metrics)
        return replay
    finally:
        env.close()


def make_learner(master,arm,fused):
    cfg,safety=configuration()
    cfg.horizon=master.cfg.horizon
    cfg.compile=False
    initial = torch.load(MASTER, map_location="cpu", weights_only=False)
    clone=Learner(cfg,layout_for_loading(initial["native_layout"]),safety,arm,stage=1,fused=fused)
    clone.model.load_state_dict(initial["model"],strict=True)
    clone.scale.load_state_dict(initial["scale"])
    assert np.isclose(clone.discount,.95) and np.isclose(clone.cost_discount,.997)
    return clone


def packed(replay):
    return replay.packed_window(replay.sample_updates(1)[0])


def prime_physics(clone,reference):
    if not clone.physical:
        return
    row=reference[0]
    obs,his,has,prev,exists=[row[k][0] for k in ("obs","partner_history","partner_has","prev_action","has_prev")]
    past,eff,mover=clone.partner.initial(obs,his,has,torch.zeros_like(has))
    # Train uses differentiable action and generally differentiable state and history.
    for flags in ((False,False,False),(True,True,True)):
        x=obs.clone().requires_grad_(flags[0])
        a=reference[1][0].clone().requires_grad_(True)
        p=past.clone().requires_grad_(flags[1])
        before=prev.clone().requires_grad_(flags[2])
        result=clone.fused_step(x,a,p,eff,mover,before,exists)
        torch.autograd.grad(result[-1].mean()+result[-2].mean(),(a,))
    torch.cuda.synchronize()


def observe_grad(clone):
    grads = {k:torch.empty_like(p) for k,p in clone.model._pi.named_parameters()}
    def hook(name):
        def record(grad):
            grads[name].copy_(grad)
        return record
    handles = [p.register_hook(hook(k)) for k,p in clone.model._pi.named_parameters()]
    return grads, handles


def measure_ms(run,buffer,count=5):
    times = []
    cached=[packed(buffer) for _ in range(count)]
    for sample in cached:
        torch.cuda.synchronize()
        then=perf_counter()
        run(*sample)
        torch.cuda.synchronize()
        times.append(1000.*(perf_counter()-then))
    return dict(median=float(np.median(times)), p95=float(np.quantile(times,.95)), raw=times)


def equivalence(master,replay,arm):
    clone = make_learner(master,arm,False)
    ref = packed(replay)
    for _ in range(3):
        clone.update_batch(*ref)
    state=snapshot(clone)
    random_state=rng_state()
    expected={}
    answers={}
    for label in ("eager","fused","captured"):
        if label!="eager":
            clone=make_learner(master,arm,True)
            prime_physics(clone,ref)
        restore_model(clone,state)
        grads,handles=observe_grad(clone)
        run=clone.update_batch
        captured=None
        if label=="captured":
            captured=CapturedUpdate(run,clone.device)
            captured.warmup=0
            run=captured
        restore_rng(random_state)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        metrics=run(*ref)
        torch.cuda.synchronize()
        if captured is not None and (captured.graph is None or captured.disabled):
            return dict(status="FAIL", mode=label, reason="CUDA Graph fallback")
        current_state=snapshot(clone)
        telemetry={k:v.detach().clone() for k,v in metrics.items()}
        current_grad={k:v.detach().clone() for k,v in grads.items()}
        if label=="eager":
            expected=dict(metrics=telemetry,gradients=current_grad,state=current_state)
            compare=dict(metrics=0.,gradients=0.,model=0.,adam=0.,policy_adam=0.,scale=0.)
        else:
            compare=dict(metrics=max_diff(telemetry,expected["metrics"]),
                         gradients=max_diff(current_grad,expected["gradients"]),
                         model=max_diff(current_state["model"],expected["state"]["model"]),
                         adam=max_diff(current_state["optim"],expected["state"]["optim"]),
                         policy_adam=max_diff(current_state["pi"],expected["state"]["pi"]),
                         scale=max_diff(current_state["scale"],expected["state"]["scale"]))
        limit=PROTOCOL["update_tolerance"]
        passed=max(compare.values())<limit
        answers[label]=dict(status="PASS" if passed else "FAIL", difference={k:(v if np.isfinite(v) else "Inf") for k,v in compare.items()},
                            peak_GB=torch.cuda.max_memory_allocated()/1e9,
                            temp_updates_since_master=int(clone.model.actor_update_count))
        print(arm,label,answers[label],flush=True)
        if not passed:
            return dict(status="FAIL",verification=answers)
        if label=="captured":
            # Captured graphs retain the diagnostic hooks until their lifetime ends.
            assert not captured.disabled
        answers[label]["ms_update"]=measure_ms(run,replay)
        for handle in handles:
            handle.remove()
        del run, captured, grads, clone
        gc.collect()
        torch.cuda.empty_cache()
    return dict(status="PASS",verification=answers)


def main():
    state={"status":"RUNNING","formal_optimizer_steps":0,"formal_training_checkpoints":0}
    try:
        cached_builds()
        master=seed_one(5)
        replay=collect_fixture(master.cfg)
        state["equivalence"]={}
        for arm in "ABC":
            state["equivalence"][arm]=equivalence(master,replay,arm)
            dump("engineering_progress.json",state)
            if state["equivalence"][arm]["status"] != "PASS":
                state.update(status="FAIL",reason=f"{arm}: update equivalence gate",first_failed_arm=arm)
                break
        else:
            state["status"]="EQUIVALENCE_PASS"
    except Exception as exc:
        state.update(status="ERROR",reason=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        dump("engineering.json",state)


if __name__=="__main__":
    main()
