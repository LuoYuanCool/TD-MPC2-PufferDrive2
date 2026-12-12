"""Independent from-scratch C_v6 training with first-life, finite-horizon labels."""
import dataclasses
import subprocess
import sys
from datetime import datetime
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import signal
from time import perf_counter

import numpy as np
import torch

from cv6_model import Learner, create_agent, cv4, policy_actions
from cv6_env import CV6Env
from cv6_replay import CV6Collector, TaskReplay

ROOT = Path(__file__).resolve().parent
base = cv4.base


def route_spec(route):
    config = json.loads((ROOT / "configs/experiment.json").read_text())
    config.update(route=route, cost_kind="frame", actor_constraint=True, route_end=config["training_world_steps"])
    return config


def link_once(source, dst):
    if dst.exists():
        if not os.path.samefile(source, dst):
            raise RuntimeError(f"Existing immutable checkpoint differs from {source}: {dst}")
    else:
        os.link(source, dst)


def verify_same_initial_weights(agent, step_zero):
    state = torch.load(step_zero, mmap=True, map_location="cpu", weights_only=False)["model"]
    current = agent.model.state_dict()
    if current.keys() != state.keys():
        raise RuntimeError("Global and Deadline model layouts differ")
    for name, tensor in current.items():
        expected = state[name]
        if isinstance(tensor, torch.Tensor):
            matches = (tensor.shape == expected.shape and tensor.dtype == expected.dtype) if tensor.is_meta else torch.equal(tensor.detach().cpu(), expected)
        else:
            matches = tensor == expected
        if not matches:
            raise RuntimeError(f"Global and Deadline initial tensors differ at {name}")


def run(route, until=None):
    spec = route_spec(route)
    out = ROOT / route
    for sub in ("logs", "configs", "checkpoints"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    warmup = spec["warmup_world_steps"]
    budget = spec["route_end"]
    target = budget if until is None else until
    if target <= 0 or target > budget or target % spec["parallel_envs"]:
        raise ValueError(f"--until must be a multiple of {spec['parallel_envs']} in (0, {budget}]")
    seed = spec["seed"]
    with ExitStack() as stack:
        lock = stack.enter_context((out / "logs/train.lock").open("a+"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "logs/complete.json").is_file():
            print(f"{route} already completed", flush=True)
            return
        precision = base.enforce_strict_fp32(seed, label=f"C_v6/{route}")
        cfg0, _ = cv4.load_spowl_cfg_and_safety(lr=spec["learning_rate"], compile_flag=True, seed=seed)
        env = CV6Env(cfg0.drive_map_dir, cfg0.drive_envs, seed, cfg0.drive_workers, evaluation=False, route=route)
        stack.callback(env.close)
        if env.pool_info["candidate_maps"] != 10000:
            raise ValueError(f"Unexpected C_v6 training pool {env.pool_info}")
        agent, cfg, safety = create_agent(env.envs[0], seed=seed, compile_flag=True,
                                          reward_discount=spec["reward_discount"], cost_discount=spec["cost_discount"])
        discounts = dict(reward=float(agent.discount), cost=float(agent.cost_discount))
        layout = base.layout_of(env.envs[0])
        learner = Learner(agent)
        replay = TaskReplay(cfg, spec["recent_replay_rows"], env.max_steps)
        collector = CV6Collector(env)
        assert discounts == {"reward":0.95,"cost":0.997}
        assert env.max_steps == 90 and env.actor_observations().shape[-1] == 1126
        runtime = dict(algorithm=dataclasses.asdict(cfg), safety=safety, replay_capacity=replay.capacity,
                       native=dict(env.cfg), native_layout=layout, effective_discounts=discounts)
        runtime = json.loads(json.dumps(runtime,default=str))
        assert env.size == spec["parallel_envs"] and cfg.batch_size == spec["batch_size"] and cfg.horizon == spec["horizon"]
        assert replay.capacity == spec["replay_capacity"] and cfg.steps == cv4.BUDGET_END
        assert math.isclose(agent.pi_optim.param_groups[0]["lr"], spec["learning_rate"])
        assert math.isclose(agent.optim.param_groups[0]["lr"], spec["learning_rate"]*spec["encoder_lr_scale"])
        ck = out / "checkpoints"
        resume = ck / "resume.pt"
        full100 = ck / "resume_100k.pt"
        load_path = resume
        logs = {key: stack.enter_context((out / f"logs/{key}.jsonl").open("a+", buffering=1))
                for key in ("episodes", "training")}
        updates = vstep = total_agents = training_agents = warm_committed = 0
        elapsed = 0.
        metrics, grad, calibration, empirical = {}, {}, None, None
        if load_path.exists():
            saved = torch.load(load_path, weights_only=False, mmap=True, map_location="cpu")
            expected = spec
            if saved["experiment"] != "C_v6" or saved["spec"] != expected or saved["effective_discounts"] != discounts:
                raise ValueError("Resume configuration or effective discounts differ")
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
            warm_committed, elapsed = saved["warmup_committed"], saved["train_seconds"]
            metrics, grad = saved["last_metrics"], saved["grad_diag"]
            calibration, empirical = saved["calibration_100k"], saved["recent_empirical_cost"]
            # Preserve uncommitted tail records separately after an interrupted save.
            for key, log in logs.items():
                offset = saved["offsets"][key]
                if log.tell() < offset:
                    raise RuntimeError(f"Missing committed {route}/{key} records")
                if log.tell() > offset:
                    log.seek(offset)
                    tail = out/"logs"/f"{key}.uncommitted.{datetime.now():%Y%m%d%H%M%S%f}.jsonl"
                    tail.write_text(log.read())
                    log.truncate(offset)
                log.seek(0, 2)
            base.restore_rng(saved["rng"])
            assert updates == int(agent.model.actor_update_count) == max(0, vstep*env.size-warmup)
            del saved
            print(f"{route} restored {load_path} at {updates:,} updates", flush=True)
        else:
            if any(log.tell() for log in logs.values()):
                # Handles an early crash, before the first complete resume exists,
                # without consuming phantom log rows as new training data.
                raise RuntimeError(f"Existing nonempty {route} logs without a matching resume.pt")
            if replay.num_eps or agent.optim.state or agent.pi_optim.state or int(agent.model.actor_update_count):
                raise RuntimeError("Expected empty scratch state")
            if route == "Deadline":
                verify_same_initial_weights(agent, ROOT / "Global/checkpoints/step-00000000.pt")

        resolved = out / "configs/resolved.json"
        if not resolved.exists():
            base.atomic_write_json(resolved, dict(**spec, effective_discounts=discounts, precision=precision,
                native_layout=layout, spowl=safety, start_time=base.now_iso(), map_sampling=env.sampling_summary(),
                parent_checkpoint=None, runtime=runtime, startup_gpu=base.gpu_snapshot(),
                same_seed_initial_weights_verified=(route == "Deadline")))
        print(f"{route}: reward_discount={discounts['reward']}, cost_discount={discounts['cost']}, "
              f"cost={spec['cost_kind']}, Actor constraint={spec['actor_constraint']}", flush=True)
        clock = perf_counter() - elapsed
        last_clock, last_count = perf_counter(), updates
        signals = {"save": False, "stop": False}
        def on_signal(sig, _frame):
            signals["save"] = True
            signals["stop"] |= sig != signal.SIGUSR1
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            signal.signal(sig, on_signal)

        def counts():
            return dict(gradient_updates=updates, vector_steps=vstep, total_world_steps=vstep*env.size,
                        training_world_steps=max(0, vstep*env.size-warmup), agent_transitions=total_agents,
                        training_agent_transitions=training_agents, replay_committed_transitions=collector.total_committed_transitions,
                        replay_total_rows=int(replay.total_rows), warmup_committed=warm_committed,
                        cost_totals=dict(replay.totals), train_seconds=perf_counter()-clock, eval_seconds=0.)

        def weights():
            budget_now = calibration["c_emp"] if updates == spec["safety_start"] and calibration else metrics.get("d_k", safety["cost_limit"])
            return dict(**counts(), experiment="C_v6", route=route, spec=spec, native_layout=layout, runtime=runtime,
                        effective_discounts=discounts, model=agent.model.state_dict(), scale=agent.scale.state_dict(),
                        learner=learner.state_dict(), pid_state=learner.state_dict(), last_metrics=metrics,
                        grad_diag=grad, calibration_100k=calibration, recent_empirical_cost=empirical, cost_limit=budget_now)

        def save_full():
            for log in logs.values():
                log.flush()
            obj = dict(**weights(), optimizer=agent.optim.state_dict(), policy_optimizer=agent.pi_optim.state_dict(),
                       replay=replay.save_state(), simulator=env.save(), collector=collector.save(),
                       rng=base.rng_state(), offsets={k:v.tell() for k,v in logs.items()})
            base.atomic_torch_save(obj, resume)
            if updates == spec["safety_start"] and not full100.exists():
                link_once(resume, full100)

        def save_model():
            path = ck / f"step-{updates:08d}.pt"
            base.atomic_torch_save(weights(), path)

        if not load_path.exists() and not updates:
            save_model()
            save_full()
        if updates == spec["safety_start"] and not full100.exists():
            link_once(resume, full100)
        def evaluate_milestone(step):
            nonlocal clock, last_clock, last_count
            start=perf_counter()
            checkpoint=ck/f"step-{step:08d}.pt"
            result=out/"evaluations"/str(step)/"default_actor.json"
            if not result.exists():
                print(f"{route} {step:,} default_actor evaluation",flush=True)
                subprocess.run([sys.executable,"-B","-u","evaluate.py","--route",route,
                                "--step",str(step),"--mode","default_actor","--checkpoint",str(checkpoint),
                                "--output",str(out/"evaluations")],cwd=ROOT,check=True)
            clock+=perf_counter()-start
            last_clock,last_count=perf_counter(),updates
        for done in spec["milestones"]:
            if done <= updates:
                evaluate_milestone(done)
        if updates > target:
            raise ValueError(f"Existing run has passed requested {target}")
        selected = np.ones(env.size, dtype=bool)
        actions = np.zeros((env.size, env.cap, 2), dtype=np.float32)
        print(f"{route}: {updates:,} -> {target:,} formal world steps", flush=True)
        while updates < target:
            training = vstep*env.size >= warmup
            active = env.active_mask.astype(bool)
            actions.fill(0.)
            if training:
                actions[active] = policy_actions(agent, env.actor_observations()[active], deterministic=False)
            else:
                actions[active] = np.random.uniform(-1, 1, size=(active.sum(), 2)).astype(np.float32)
            if not np.isfinite(actions).all() or np.any(np.abs(actions)>1):
                raise FloatingPointError("Invalid sampled native action")
            step = env.step_all_agents(actions, selected)
            vstep += 1
            info = collector.observe_and_commit(env, actions, step, replay, logs["episodes"], vstep*env.size)
            total_agents += int(info["agent_transitions"])
            if vstep*env.size == warmup:
                warm_committed = collector.total_committed_transitions
                print(f"{route} 10K warmup complete, {total_agents=} {warm_committed=}, capacity={replay.capacity}", flush=True)
                assert warm_committed and replay.num_eps
            if training:
                training_agents += int(info["agent_transitions"])
                batches = base.UpdateBatches(replay.sample_updates(env.size, world_step=vstep*env.size), replay)
                for _ in range(env.size):
                    report = (updates+1)%2000 == 0 or updates+1 == 16
                    stats, gradients = learner.update(batches.sample(), updates, compute_grad_diag=report)
                    updates += 1
                    if report:
                        metrics = {k:float(v) for k,v in stats.items()}
                        grad = {k:float(v) for k,v in gradients.items()}
                        if not np.isfinite([*metrics.values(), *grad.values()]).all():
                            raise FloatingPointError(f"Nonfinite update {updates}")
                assert updates == vstep*env.size-warmup == int(agent.model.actor_update_count)
                if updates % 50000 == 0 or updates == 16:
                    empirical = replay.recent_cost_budget(gamma=discounts["cost"])
                    empirical["cost_kind"] = spec["cost_kind"]
                if updates == spec["safety_start"]:
                    calibration = empirical
                    learner.calibrate(calibration["c_emp"])
                    base.atomic_write_json(out / "configs/cost_budget_100k.json", calibration)
                if updates % 2000 == 0 or updates == 16:
                    if updates > spec["safety_start"]:
                        frac = (updates-spec["safety_start"])/(spec["budget_end"]-spec["safety_start"])
                        expected_budget = calibration["c_emp"] * (1-spec["budget_end_fraction"]*frac)
                        assert math.isclose(metrics["d_k"], expected_budget, rel_tol=1e-6)
                        assert math.isclose(metrics["beta"], cv4.beta(updates), rel_tol=1e-6)
                    life = collector.lifecycle_summary(updates)
                    base.write_jsonl(logs["training"], dict(**counts(), metrics=metrics, grad_diag=grad,
                        replay_age=replay.age_statistics(), map_sampling=env.sampling_summary(), empirical=empirical,
                        reward_components={k:v for k,v in life.items() if k.startswith("ddr_")}, timestamp=base.now_iso()))
                if perf_counter()-last_clock >= 30:
                    now = perf_counter()
                    print(f"{route} {updates:,}/{target:,}, {(updates-last_count)/(now-last_clock):.2f} updates/s", flush=True)
                    last_clock, last_count = now, updates
                if updates in spec["milestones"]:
                    save_model()
            periodic = updates in spec["milestones"] and training
            if periodic or signals["save"] or updates == target or vstep*env.size == warmup:
                save_full()
                if signals["stop"]:
                    print(f"Paused {route} with full state at {updates:,}", flush=True)
                    return
                signals["save"] = False
                if periodic:
                    evaluate_milestone(updates)
        if updates == budget:
            link_once(ck / f"step-{updates:08d}.pt", ck / "final.pt")
            base.atomic_write_json(out / "logs/complete.json", dict(**counts(), route=route,
                lifecycle=collector.lifecycle_summary(updates), map_sampling=env.sampling_summary(),
                episode_cost_histograms={k:dict(v) for k,v in replay.episode_histograms.items()},
                effective_discounts=discounts, final_metrics=metrics, final_gradient=grad, timestamp=base.now_iso()))
        print(f"Finished {route} at {updates:,} formal updates", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route", choices=("Global","Deadline"), required=True)
    p.add_argument("--until", type=int, help="optional resumable formal world-step boundary")
    args = p.parse_args()
    run(args.route, args.until)
