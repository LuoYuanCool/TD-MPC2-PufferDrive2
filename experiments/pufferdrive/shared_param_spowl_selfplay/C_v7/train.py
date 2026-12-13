"""C_v7 single-group training, including R/S forks from the read-only Global 100K snapshot."""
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

from cv7_model import Learner, create_agent, cv4, policy_actions, v6, MonitorOnly
from cv7_replay import Collector, Replay
import cv6_env
from cv6_env import CV6Env
from cv6_replay import CV6Collector, TaskReplay

ROOT = Path(__file__).resolve().parent
base = cv4.base
cv6_env.ROOT = ROOT
cv6_env.BUILD = ROOT/'build/native'
PARENT = ROOT.parent/'C_v6/Global/checkpoints'



def route_spec(route):
    config = json.loads((ROOT / "configs/experiment.json").read_text())
    fork = route in ('R','S')
    start = 100000 if fork else 0
    stop = start + config['formal_new_updates'][route]
    config.update(group=route, actor_constraint=route!='S', route_end=stop, start_updates=start,
                  milestones=list(range(125000 if fork else 50000,stop+1,25000)),
                  gamma_goal=None if fork else .95 if route=='A' else .99,
                  output_classes=0 if fork else 93 if route=='D' else 1,
                  outcome_supervision=route in ('C','D'), initialization="Global100" if fork else "seed1_scratch")
    if fork:
        config['loss_coefficients']['task']=0.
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
    if state.keys() != {k for k in current if not k.startswith(("task_values.","target_task_values."))}:
        raise RuntimeError("C_v6 and C_v7 model layouts differ")
    for name in state:
        tensor=current[name]
        expected = state[name]
        if isinstance(tensor, torch.Tensor):
            matches = (tensor.shape == expected.shape and tensor.dtype == expected.dtype) if tensor.is_meta else torch.equal(tensor.detach().cpu(), expected)
        else:
            matches = tensor == expected
        if not matches:
            raise RuntimeError(f"C_v6 and C_v7 initial tensors differ at {name}")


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
        precision = base.enforce_strict_fp32(seed, label=f"C_v7/{route}")
        cfg0, _ = cv4.load_spowl_cfg_and_safety(lr=spec["learning_rate"], compile_flag=True, seed=seed)
        env = CV6Env(cfg0.drive_map_dir, cfg0.drive_envs, seed, cfg0.drive_workers, evaluation=False, route="Global")
        stack.callback(env.close)
        if env.pool_info["candidate_maps"] != 10000:
            raise ValueError(f"Unexpected C_v6 training pool {env.pool_info}")
        agent, cfg, safety = create_agent(env.envs[0],route,seed=seed)
        fork = route in ('R','S')
        if fork:
            learner = v6.Learner(agent)
            if route == 'S':
                learner.pid = MonitorOnly()
            collector = CV6Collector(env)
            replay = TaskReplay(cfg, spec["recent_replay_rows"], env.max_steps)
        else:
            learner = Learner(agent)
            collector = Collector(env)
            replay = Replay(cfg, spec["recent_replay_rows"], env.max_steps,route)
        discounts = dict(reward=float(agent.discount), cost=float(agent.cost_discount))
        layout = base.layout_of(env.envs[0])
        assert spec["loss_coefficients"] == dict(consistency=cfg.consistency_coef,reward=cfg.reward_coef,
            value=cfg.value_coef,termination=cfg.termination_coef,cost=safety["cost_coef"],
            cost_value=safety["cvalue_coef"],task=0 if fork else cfg.value_coef)
        assert spec['gamma_goal'] == getattr(agent,'gamma_goal',None)
        assert discounts == {"reward":0.95,"cost":0.997}
        assert env.max_steps == 90 and env.actor_observations().shape[-1] == 1126
        runtime = dict(trainable_parameters=sum(p.numel() for p in agent.model.parameters() if p.requires_grad and not p.is_meta),
                       task_parameters=0 if fork else sum(p.numel() for p in agent.model.task_values.parameters() if not p.is_meta),
                       algorithm=dataclasses.asdict(cfg), safety=safety, replay_capacity=replay.capacity,
                       native=dict(env.cfg), native_layout=layout, effective_discounts=discounts)
        runtime = json.loads(json.dumps(runtime,default=str))
        assert env.size == spec["parallel_envs"] and cfg.batch_size == spec["batch_size"] and cfg.horizon == spec["horizon"]
        assert replay.capacity == spec["replay_capacity"] and cfg.steps == cv4.BUDGET_END
        assert math.isclose(agent.pi_optim.param_groups[0]["lr"], spec["learning_rate"])
        assert math.isclose(agent.optim.param_groups[0]["lr"], spec["learning_rate"]*spec["encoder_lr_scale"])
        ck = out / "checkpoints"
        resume = ck / "resume.pt"
        full100 = ck / "resume_100k.pt"
        parent_start = fork and not resume.exists()
        load_path = PARENT/'resume_100k.pt' if parent_start else resume
        initial_counts = {}
        logs = {key: stack.enter_context((out / f"logs/{key}.jsonl").open("a+", buffering=1))
                for key in ("episodes", "training", "task_grad")}
        updates = vstep = total_agents = training_agents = warm_committed = 0
        elapsed = 0.
        metrics, grad, calibration, empirical = {}, {}, None, None
        if load_path.exists():
            saved = torch.load(load_path, weights_only=False, mmap=True, map_location="cpu")
            expected = spec
            if parent_start:
                assert saved['experiment']=='C_v6' and saved['route']=='Global' and saved['gradient_updates']==100000
                assert saved['calibration_100k'] and saved['effective_discounts']==discounts
                initial_counts={k:saved[k] for k in ('agent_transitions','training_agent_transitions','replay_committed_transitions','total_world_steps','train_seconds')}
            elif saved["experiment"] != "C_v7" or saved["spec"] != expected or saved["effective_discounts"] != discounts:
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
            if parent_start:
                elapsed = 0.
            else:
                initial_counts = saved['initial_counts']
            # Preserve uncommitted tail records separately after an interrupted save.
            for key, log in logs.items():
                offset = 0 if parent_start else saved["offsets"][key]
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
            verify_same_initial_weights(agent,PARENT/"step-00000000.pt")

        resolved = out / "configs/resolved.json"
        if not resolved.exists():
            base.atomic_write_json(resolved, dict(**spec, effective_discounts=discounts, precision=precision,
                native_layout=layout, spowl=safety, start_time=base.now_iso(), map_sampling=env.sampling_summary(),
                parent_checkpoint=str(PARENT/"resume_100k.pt") if fork else None, runtime=runtime, startup_gpu=base.gpu_snapshot(),
                same_seed_initial_weights_verified=not fork))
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
            return dict(gradient_updates=updates,new_updates=updates-spec["start_updates"],initial_counts=initial_counts,
                        supervision={} if fork else replay.supervision_summary(), vector_steps=vstep, total_world_steps=vstep*env.size,
                        training_world_steps=max(0, vstep*env.size-warmup), agent_transitions=total_agents,
                        training_agent_transitions=training_agents, replay_committed_transitions=collector.total_committed_transitions,
                        replay_total_rows=int(replay.total_rows), warmup_committed=warm_committed,
                        cost_totals=dict(replay.totals), train_seconds=perf_counter()-clock, eval_seconds=0.)

        def weights():
            budget_now = calibration["c_emp"] if updates == spec["safety_start"] and calibration else metrics.get("d_k", safety["cost_limit"])
            return dict(**counts(), experiment="C_v7", group=route, route="Global", spec=spec, native_layout=layout, runtime=runtime,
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
            if updates == spec["safety_start"] and not fork and not full100.exists():
                link_once(resume, full100)
            if route in ("C","D") and updates==200000 and not (ck/"resume_200k.pt").exists():
                link_once(resume,ck/"resume_200k.pt")

        def save_model():
            path = ck / f"step-{updates:08d}.pt"
            base.atomic_torch_save(weights(), path)

        if not load_path.exists() and not updates:
            save_model()
            save_full()
        if updates == spec["safety_start"] and not fork and not full100.exists():
            link_once(resume, full100)
        def evaluate_milestone(step):
            nonlocal clock, last_clock, last_count
            start=perf_counter()
            checkpoint=ck/f"step-{step:08d}.pt"
            result=out/"evaluations"/str(step)/"default_actor.json"
            if not result.exists():
                print(f"{route} {step:,} default_actor evaluation",flush=True)
                subprocess.run([sys.executable,"-B","-u","evaluate.py","--group",route,"--step",str(step)],cwd=ROOT,check=True)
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
            due = None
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
                for j in range(env.size):
                    report = (updates+1)%2000 == 0 or updates+1 == 16 or updates+1 in spec["milestones"]
                    if fork:
                        stats, gradients = learner.update(batches.sample(),updates,compute_grad_diag=report)
                    else:
                        outcome = replay.pop_outcome(vstep*env.size,env.size-j)
                        stats, gradients = learner.update(batches.sample(),updates,outcome=outcome,compute_grad_diag=report)
                        if learner.task_diag is not None:
                            base.write_jsonl(logs["task_grad"],dict(step=updates+1,**learner.task_diag))
                    updates += 1
                    if report:
                        metrics = {k:float(v) for k,v in stats.items()}
                        grad = {k:float(v) for k,v in gradients.items()}
                        if not np.isfinite([*metrics.values(), *grad.values()]).all():
                            raise FloatingPointError(f"Nonfinite update {updates}")
                        if route=='S' and (metrics["lambda_eff"] or grad["g_C_weighted"]):
                            raise RuntimeError('S has non-zero Actor safety contribution')
                    if updates in spec["milestones"]:
                        due=updates
                        if j+1 < env.size:
                            save_model()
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
            periodic = due is not None
            if periodic or signals["save"] or updates == target or vstep*env.size == warmup:
                save_full()
                if signals["stop"]:
                    print(f"Paused {route} with full state at {updates:,}", flush=True)
                    return
                signals["save"] = False
                if periodic:
                    evaluate_milestone(due)
        if updates == budget:
            link_once(ck / f"step-{updates:08d}.pt", ck / "final.pt")
            base.atomic_write_json(out / "logs/complete.json", dict(**counts(), route=route,
                lifecycle=collector.lifecycle_summary(updates), map_sampling=env.sampling_summary(),
                episode_cost_histograms={k:dict(v) for k,v in replay.episode_histograms.items()},
                effective_discounts=discounts, final_metrics=metrics, final_gradient=grad, timestamp=base.now_iso()))
        print(f"Finished {route} at {updates:,} formal updates", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=tuple("DCBARS"), required=True)
    p.add_argument("--until", type=int, help="optional resumable formal world-step boundary")
    args = p.parse_args()
    run(args.group, args.until)
