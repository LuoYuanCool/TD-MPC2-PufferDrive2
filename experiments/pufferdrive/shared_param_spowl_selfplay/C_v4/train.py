"""C_v4 shared-policy self-play. World steps refer to individual scene ticks."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "C_v2_pid_curriculum"))
import train_cv2 as base
from common_sp import load_spowl_cfg_and_safety
sys.path.insert(0, str(ROOT))
from environment import CV4Collector, CV4Env
from model import CV4Learner, create_agent, policy_actions
from replay import GlobalRecentReplay


def checkpoint_link(source, dest):
    if not dest.exists():
        os.link(source, dest)


def main(smoke=False, smoke_split=False):
    spec = json.loads((ROOT / "configs/experiment.json").read_text())
    out = ROOT / "smoke" if smoke else ROOT
    for name in ("logs", "checkpoints", "configs"):
        (out / name).mkdir(parents=True, exist_ok=True)
    if (out / "logs/complete.json").exists():
        return
    warmup = 1600 if smoke else spec["warmup_world_steps"]
    budget = 32 if smoke else spec["training_world_steps"]
    milestones = set() if smoke else set(spec["milestones"])
    seed = spec["seed"]
    precision = base.enforce_strict_fp32(seed, label="C_v4_smoke" if smoke else "C_v4")
    cfg0, _ = load_spowl_cfg_and_safety(lr=spec["learning_rate"], compile_flag=True, seed=seed)
    env = CV4Env(cfg0.drive_map_dir, cfg0.drive_envs, seed, cfg0.drive_workers, load_ppo_background=False, evaluation=False)
    with ExitStack() as stack:
        stack.callback(env.close)
        agent, cfg, safety = create_agent(env.envs[0], seed=seed, compile_flag=True)
        layout = base.layout_of(env.envs[0])
        learner = CV4Learner(agent)
        replay = GlobalRecentReplay(cfg, recent_rows=spec["recent_replay_rows"])
        collector = CV4Collector(env)
        assert env.size == spec["parallel_envs"] and cfg.batch_size == spec["batch_size"] and cfg.horizon == spec["horizon"]
        assert np.isclose(agent.pi_optim.param_groups[0]["lr"], spec["learning_rate"])
        assert np.isclose(agent.optim.param_groups[0]["lr"], spec["learning_rate"] * spec["encoder_lr_scale"])
        resume = out / "checkpoints/resume.pt"
        logs = {n:stack.enter_context((out / f"logs/{n}.jsonl").open("a+",buffering=1)) for n in ("episodes","training")}
        updates = vstep = total_agents = training_agents = warm_committed = 0
        train_seconds = eval_seconds = 0.
        metrics, grad, last_cal, current_emp = {}, {}, None, None
        smoke_verified = {}
        if resume.is_file():
            saved = torch.load(resume, weights_only=False, mmap=True, map_location="cpu")
            if saved["experiment"] != "C_v4" or saved["smoke"] != smoke or saved["spec"] != spec:
                raise ValueError("Resume experiment/configuration mismatch")
            agent.load(saved)
            agent.optim.load_state_dict(saved["optimizer"])
            agent.pi_optim.load_state_dict(saved["policy_optimizer"])
            agent.scale.load_state_dict(saved["scale"])
            learner.load_state_dict(saved["learner"])
            replay.restore(saved["replay"])
            env.restore(saved["simulator"])
            collector.restore(saved["collector"])
            updates, vstep = saved["gradient_updates"], saved["vector_steps"]
            total_agents, training_agents = saved["agent_transitions"], saved["training_agent_transitions"]
            warm_committed, train_seconds, eval_seconds = saved["warmup_committed"], saved["train_seconds"], saved["eval_seconds"]
            metrics, grad, last_cal, current_emp = saved["last_metrics"], saved["grad_diag"], saved["calibration_100k"], saved["recent_empirical_cost"]
            smoke_verified = saved["smoke_verified"]
            for name, log in logs.items():
                offset = saved["offsets"][name]
                if log.tell() < offset:
                    raise RuntimeError(f"Missing committed log data in {name}")
                log.truncate(offset)
                log.seek(0, 2)
            base.restore_rng(saved["rng"])
            assert updates == int(agent.model.actor_update_count) == max(0, vstep * env.size - warmup)
            if smoke and updates:
                assert bool(agent.optim.state) and bool(agent.pi_optim.state) and replay.num_eps > 0
                smoke_verified["restored_at"] = updates
            del saved
            print(f"Restored {updates:,} updates at world step {vstep * env.size:,}", flush=True)
        else:
            if replay.num_eps or agent.optim.state or agent.pi_optim.state or int(agent.model.actor_update_count):
                raise RuntimeError("Fresh run unexpectedly has training state")
            base.atomic_write_json(out / "configs/resolved.json", dict(**spec, smoke=smoke, effective_warmup=warmup,
                effective_budget=budget, precision=precision, native_layout=layout, spowl=safety,
                startup_gpu=base.gpu_snapshot(), map_sampling=env.sampling_summary(), start_time=base.now_iso()))
        clock = perf_counter() - train_seconds
        last_clock, last_count = perf_counter(), updates
        flags = {"save":False, "stop":False}
        def on_signal(sig, _):
            flags["save"] = True
            flags["stop"] |= sig != signal.SIGUSR1
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
            signal.signal(sig, on_signal)

        def counts():
            return dict(gradient_updates=updates, vector_steps=vstep, total_world_steps=vstep*env.size,
                training_world_steps=max(0, vstep*env.size-warmup), agent_transitions=total_agents,
                training_agent_transitions=training_agents, replay_committed_transitions=collector.total_committed_transitions,
                replay_total_rows=int(replay.total_rows), warmup_committed=warm_committed,
                train_seconds=perf_counter()-clock, eval_seconds=eval_seconds)

        def weights():
            return dict(**counts(), experiment="C_v4", smoke=smoke, spec=spec, native_layout=layout,
                model=agent.model.state_dict(), scale=agent.scale.state_dict(), learner=learner.state_dict(),
                pid_state=learner.state_dict(), last_metrics=metrics, grad_diag=grad, calibration_100k=last_cal,
                recent_empirical_cost=current_emp, smoke_verified=smoke_verified, cost_limit=metrics.get("d_k", safety["cost_limit"]))

        def save():
            for f in logs.values():
                f.flush()
            obj=weights()
            obj.update(optimizer=agent.optim.state_dict(), policy_optimizer=agent.pi_optim.state_dict(),
                simulator=env.save(), collector=collector.save(), replay=replay.save_state(), rng=base.rng_state(),
                offsets={n:f.tell() for n,f in logs.items()})
            base.atomic_torch_save(obj, resume)

        def evaluate(step):
            nonlocal clock, eval_seconds, last_clock, last_count
            marker = out / "evaluations" / str(step) / "milestone_done.json"
            if marker.is_file():
                return
            before = perf_counter()
            torch.cuda.empty_cache()
            subprocess.run([sys.executable, "-u", str(ROOT / "evaluate.py"), "--step", str(step)], check=True)
            took = perf_counter()-before
            base.atomic_write_json(marker, dict(step=step, elapsed_seconds=took, completed=base.now_iso()))
            clock += took
            eval_seconds += took
            last_clock,last_count = perf_counter(),updates

        if not smoke and updates in milestones:
            ckpt = out / "checkpoints" / f"step-{updates:08d}.pt"
            if not ckpt.exists():
                base.atomic_torch_save(weights(), ckpt)
            evaluate(updates)
        selected = np.ones(env.size, dtype=bool)
        actions = np.zeros((env.size, env.cap, 2), dtype=np.float32)
        if smoke and not updates:
            names=("_encoder","_dynamics","_reward","_Qs","_pi","cost_heads","cost_values","_termination")
            smoke_modules = {name:[p for p in getattr(agent.model,name).parameters() if p.requires_grad and p.device.type != "meta"] for name in names}
            smoke_pre = {name:[p.detach().clone() for p in params] for name,params in smoke_modules.items()}
        print(f"Starting {'smoke' if smoke else 'formal'} C_v4 at {updates:,}, warmup {warmup:,}, budget {budget:,}", flush=True)
        while updates < budget:
            training = vstep * env.size >= warmup
            active = env.active_mask.astype(bool)
            actions.fill(0.)
            if training:
                actions[active] = policy_actions(agent, env.actor_observations()[active], deterministic=False)
            else:
                actions[active] = np.random.uniform(-1., 1., size=(active.sum(),2)).astype(np.float32)
            if not np.isfinite(actions).all() or np.any(np.abs(actions)>1):
                raise FloatingPointError("Nonfinite or unbounded sampled action")
            step = env.step_all_agents(actions, selected)
            vstep += 1
            info = collector.observe_and_commit(env, actions, step, replay, logs["episodes"], vstep*env.size)
            total_agents += int(info["agent_transitions"])
            if vstep*env.size == warmup:
                warm_committed = collector.total_committed_transitions
                assert warm_committed and replay.num_eps > 0
                print(f"Warmup complete, {warm_committed:,} first-life transitions, {replay.num_eps:,} episodes", flush=True)
            if training:
                training_agents += int(info["agent_transitions"])
                sampled = replay.sample_updates(env.size, world_step=vstep*env.size)
                batches = base.UpdateBatches(sampled,replay)
                for _ in range(env.size):
                    report = (updates+1) % (16 if smoke else 2000) == 0 or updates+1 == 16
                    stats, gradients = learner.update(batches.sample(),updates,compute_grad_diag=report)
                    updates += 1
                    if report:
                        metrics = {k:float(v) for k,v in stats.items()}
                        grad = {k:float(v) for k,v in gradients.items()}
                        if not np.isfinite([*metrics.values(),*grad.values()]).all():
                            raise FloatingPointError(f"Nonfinite update {updates}")
                if updates != vstep*env.size-warmup or updates != int(agent.model.actor_update_count):
                    raise RuntimeError("Inconsistent update/world-step accounting")
                if updates % 50000 == 0 or updates == 16:
                    current_emp = replay.recent_cost_budget()
                if updates == spec["safety_start"]:
                    last_cal = current_emp
                    learner.calibrate(last_cal["c_emp"])
                    base.atomic_write_json(out / "configs/cost_budget_100k.json", last_cal)
                if updates % (16 if smoke else 2000) == 0 or updates == 16:
                    row = dict(**counts(), metrics=metrics, grad_diag=grad, replay_age=replay.age_statistics(),
                        map_sampling=env.sampling_summary(), empirical=current_emp, timestamp=base.now_iso())
                    life = collector.lifecycle_summary(updates)
                    row["reward_components"] = {k:v for k,v in life.items() if k.startswith("ddr_")}
                    base.write_jsonl(logs["training"],row)
                if perf_counter()-last_clock >= 30 or (smoke and updates==budget):
                    now=perf_counter()
                    print(f"{updates:,}/{budget:,}, {(updates-last_count)/(now-last_clock):.2f} updates/s", flush=True)
                    last_clock,last_count=now,updates
                if smoke and updates==16 and "parameter_deltas" not in smoke_verified:
                    changes={n:max(float((p.detach()-old).abs().max()) for p,old in zip(m,smoke_pre[n])) for n,m in smoke_modules.items()}
                    if not all(x>0 and np.isfinite(x) for x in changes.values()) or grad["g_C_raw"] <= 0:
                        raise RuntimeError(f"Smoke update failed: {changes} {grad}")
                    smoke_verified.update(parameter_deltas=changes, post_update_cost_gradient=grad["g_C_raw"])
                    base.atomic_torch_save(weights(), out / "checkpoints/step-00000016.pt")
                    save()
                    if smoke_split:
                        return
                if updates in milestones:
                    ckpt=out/"checkpoints"/f"step-{updates:08d}.pt"
                    base.atomic_torch_save(weights(),ckpt)
                    if updates==budget:
                        checkpoint_link(ckpt, out/"checkpoints/final.pt")
                    save()
                    evaluate(updates)
                elif updates%50000==0:
                    save()
            if flags["save"]:
                save()
                if flags["stop"]:
                    print(f"Paused with full state at {updates:,} updates",flush=True)
                    return
                flags["save"]=False
        if smoke:
            if smoke_verified.get("restored_at")!=16:
                raise RuntimeError("Expected a separate process reload at smoke midpoint")
        result=dict(**counts(), configured_budget=budget, smoke_verified=smoke_verified,
            lifecycle=collector.lifecycle_summary(updates),map_sampling=env.sampling_summary(),
            final_metrics=metrics, final_gradient=grad, calibration_100k=last_cal, timestamp=base.now_iso())
        base.atomic_write_json(out/"logs/complete.json",result)
        print(f"Completed {updates:,} C_v4 {'smoke' if smoke else 'formal'} updates",flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--smoke-split",action="store_true",help="save and exit at 16 smoke updates")
    args=cli.parse_args()
    main(args.smoke,args.smoke_split)
