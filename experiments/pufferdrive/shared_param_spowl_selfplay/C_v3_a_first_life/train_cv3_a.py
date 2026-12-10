"""First-life shared-policy self-play, using the original C_v2 loss, PID and replay sampler."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "C_v2_pid_curriculum"))
import train_cv2 as base
from common_sp import load_spowl_cfg_and_safety
from first_life import FirstLifeCollector

ARM = "C_v3_a_first_life"


def logged_update(learner, batch, index):
    """Observe the exact unnormalized qs[0] passed to RunningScale during the original update."""
    scale = learner.agent.scale
    update_scale = scale.update
    samples = []

    def record(q):
        samples.append(q.detach().clone())
        return update_scale(q)

    with patch.object(scale, "update", record):
        stats, grad = learner.update(batch, index, compute_grad_diag=True)
    assert len(samples) == 1
    q = samples[0].flatten()
    levels = q.new_tensor([0.05, 0.50, 0.95])
    p05, p50, p95 = torch.quantile(q, levels).tolist()
    out = {name: float(value) for name, value in stats.items()}
    out.update(reward_q_mean=q.mean().item(), reward_q_p05=p05, reward_q_p50=p50,
               reward_q_p95=p95, reward_q_p95_minus_p05=p95 - p05)
    if not np.isfinite([*out.values(), *grad.values()]).all():
        raise FloatingPointError(f"Nonfinite training telemetry at update {index + 1}")
    return out, grad


def train(smoke=False, eval_milestones=False):
    out = ROOT / "smoke" if smoke else ROOT
    for name in ("logs", "checkpoints", "configs"):
        (out / name).mkdir(parents=True, exist_ok=True)
    done = out / "logs/complete.json"
    if done.is_file():
        print(f"Already completed: {done}", flush=True)
        return
    warmup = 1_600 if smoke else base.WARMUP_WORLD_STEPS
    budget = 16 if smoke else base.TRAIN_WORLD_STEPS
    checkpoints = set() if smoke else set(base.MILESTONE_WORLD_STEPS)
    precision = base.enforce_strict_fp32(base.TRAIN_SEED, label=ARM)
    initial_cfg, _ = load_spowl_cfg_and_safety(lr=base.LR_WARMSTART, compile_flag=True, seed=base.TRAIN_SEED)
    env = base.AllAgentsDenseBatch(initial_cfg.drive_map_dir, initial_cfg.drive_envs, base.TRAIN_SEED,
                                   initial_cfg.drive_workers, load_ppo_background=False, evaluation=False)
    with ExitStack() as stack:
        stack.callback(env.close)
        assert env.size == 16 and warmup % env.size == budget % env.size == 0
        agent, cfg, safety, warm_meta = base.create_warmstart_spowl_agent(
            env.envs[0], checkpoint_path=base.RESUME_10M, lr=base.LR_WARMSTART,
            compile_flag=True, seed=base.TRAIN_SEED, reset_actor_update_count=True)
        layout = base.layout_of(env.envs[0])
        d_old = float(safety["cost_limit"])
        replay = base.CostReplay(cfg)
        assert replay.capacity == 1_000_000
        collector = FirstLifeCollector(env, collect_mode="all")
        logs = {name: stack.enter_context((out / f"logs/{name}.jsonl").open("a+", buffering=1))
                for name in ("episodes", "training")}
        resume = out / "checkpoints/resume.pt"
        pid = learner = costs = None
        updates = total_agent = train_agent = vstep = 0
        elapsed = 0.
        warm_replay_transitions = 0
        metrics, grad = {}, {}
        if resume.is_file():
            saved = torch.load(resume, mmap=True, weights_only=False, map_location="cpu")
            if saved["arm"] != ARM:
                raise ValueError("Resume checkpoint belongs to another experiment")
            agent.load(saved)
            agent.optim.load_state_dict(saved["optimizer"])
            agent.pi_optim.load_state_dict(saved["policy_optimizer"])
            agent.scale.load_state_dict(saved["scale"])
            if saved["episodes"]:
                replay.restore(saved)
            env.restore(saved["simulator"])
            collector.restore(saved["collector"])
            updates, vstep = int(saved["gradient_updates"]), int(saved["vector_steps"])
            total_agent, train_agent = saved["total_agent_transitions"], saved["train_agent_transitions"]
            costs, elapsed = saved["c_emp_stats"], saved["elapsed_seconds"]
            warm_replay_transitions = saved["warm_replay_transitions"]
            metrics, grad = saved["last_metrics"], saved["last_grad_diag"]
            if costs is not None:
                pid = base.PIDLagrangianState(costs["c_emp_first"], d_old, base.TRAIN_WORLD_STEPS)
                pid.load_state_dict(saved["pid_state"])
                learner = base.CV2PIDLearner(agent, pid)
            for name, stream in logs.items():
                pos = saved["offsets"][name]
                if stream.tell() < pos:
                    raise RuntimeError(f"Missing committed log records in {name}")
                stream.truncate(pos)
                stream.seek(0, 2)
            base.restore_rng(saved["rng"])
            del saved
            assert updates == max(0, vstep * env.size - warmup) == int(agent.model.actor_update_count.item())
            print(f"Restored {vstep} vector steps and {updates} updates", flush=True)
        else:
            temp = base.CV2PIDLearner(agent, base.PIDLagrangianState(d_old, d_old, base.TRAIN_WORLD_STEPS))
            check = temp.verify_actor_safety_gradient(torch.as_tensor(
                env.obs_all[env.active_mask.astype(bool)], device=agent.device, dtype=torch.float32))
            del temp
            base.atomic_write_json(out / "configs/resolved.json", dict(
                arm=ARM, smoke=smoke, seed=base.TRAIN_SEED, native_layout=layout, precision=precision,
                warmstart=warm_meta, d_old_exact=d_old, batch_size=int(cfg.batch_size), horizon=int(cfg.horizon),
                lr=base.LR_WARMSTART, enc_lr_scale=cfg.enc_lr_scale, replay_capacity=replay.capacity,
                spowl_safety=safety, num_envs=env.size, warmup_world_steps=warmup, train_world_steps=budget,
                milestones=sorted(checkpoints), updates_per_vector_step=env.size, startup_safety_grad_check=check,
                pid_hyperparams=dict(alpha_ema=base.ALPHA_EMA, K_P=base.PID_KP, K_I=base.PID_KI,
                                     K_D=base.PID_KD, lam_max=base.LAM_MAX)))
        # In smoke mode check exact before/after actor and world-model parameters.
        smoke_weight = None
        if smoke:
            smoke_weight = [next(agent.model._pi.parameters()), next(agent.model._encoder.parameters())]
            originals = [p.detach().clone() for p in smoke_weight]

        started = perf_counter() - elapsed
        last_progress, last_updates = perf_counter(), updates
        signal_request = {"save": False, "stop": False}

        def on_signal(signum, _frame):
            signal_request["save"] = True
            signal_request["stop"] |= signum != signal.SIGUSR1

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
            signal.signal(sig, on_signal)
        def summary():
            life = collector.lifecycle_summary(updates)
            committed = life["replay_transitions"]
            life["training_replay_transitions_committed_after_warmup"] = committed - warm_replay_transitions
            life["updates_per_post_warmup_committed_transition"] = (
                updates / (committed - warm_replay_transitions) if committed > warm_replay_transitions else None)
            return dict(arm=ARM, vector_steps=vstep, train_world_steps=max(0, vstep * env.size - warmup),
                        total_world_steps=vstep * env.size, gradient_updates=updates, total_agent_transitions=total_agent,
                        train_agent_transitions=train_agent, replay_episodes=int(replay.num_eps), replay_total_rows=int(replay.total_rows),
                        warm_replay_transitions=warm_replay_transitions, lifecycle=life, elapsed_seconds=perf_counter()-started)

        def weights():
            return dict(**summary(), checkpoint_kind="model_eval_and_optim_checkpoint", model=agent.model.state_dict(),
                        scale=agent.scale.state_dict(), pid_state=pid.state_dict() if pid is not None else None,
                        c_emp_stats=costs, optimizer=agent.optim.state_dict(), policy_optimizer=agent.pi_optim.state_dict(),
                        rng=base.rng_state(), native_layout=layout, precision=precision)

        def save_resume():
            payload = weights()
            for stream in logs.values():
                stream.flush()
            payload.update(checkpoint_kind="full_resumable_checkpoint", last_metrics=metrics, last_grad_diag=grad, episodes=replay.num_eps,
                           total_replay_rows=replay.total_rows, episode_boundaries=list(replay.episodes),
                           buffer=replay._buffer.state_dict() if replay.num_eps else None, simulator=env.save(),
                           collector=collector.save(), offsets={key: f.tell() for key, f in logs.items()})
            base.atomic_torch_save(payload, resume)

        enabled = np.ones(env.size, dtype=bool)
        actions = np.zeros((env.size, env.cap, 2), dtype=np.float32)
        print(f"Starting {ARM}: warmup={warmup}, train={budget}, updates={updates}", flush=True)
        while vstep * env.size < warmup + budget:
            train_step = vstep * env.size >= warmup
            active = env.active_mask.astype(bool)
            actions.fill(0.)
            actions[active] = base.sample_stochastic_actions(agent, env.obs_all[active])
            result = env.step_all_agents(actions, enabled)
            vstep += 1
            info = collector.observe_and_commit(env, actions, result, replay, logs["episodes"], vstep * env.size)
            total_agent += int(info["agent_transitions"])
            if vstep * env.size == warmup:
                costs = collector.warmup_budget(replay)
                first = costs["c_emp_first"]
                if not np.isclose(first, costs["c_emp_adopted"], rtol=1e-7, atol=1e-7):
                    raise ValueError("First-life and actual replay budget disagree")
                costs.update(d_start=base.scheduled_budget(0, base.TRAIN_WORLD_STEPS, first, d_old),
                             d_end=base.scheduled_budget(base.TRAIN_WORLD_STEPS-1, base.TRAIN_WORLD_STEPS, first, d_old),
                             d_old_exact=d_old, curriculum_active=first > d_old)
                warm_replay_transitions = collector.lifecycle_summary(0)["replay_transitions"]
                base.atomic_write_json(out / "configs/warmup_c_emp.json", costs)
                pid = base.PIDLagrangianState(first, d_old, base.TRAIN_WORLD_STEPS)
                learner = base.CV2PIDLearner(agent, pid)
                with torch.no_grad():
                    agent.model.lagrange_multiplier.zero_()
                print(f"Warmup complete: all={costs['c_emp_all']:.6f}, first={first:.6f}, "
                      f"respawn={costs['c_emp_respawn']:.6f}, replay={warm_replay_transitions}", flush=True)
            if train_step:
                train_agent += int(info["agent_transitions"])
                batches = base.UpdateBatches(replay.sample_updates(env.size), replay)
                for _ in range(env.size):
                    batch = batches.sample()
                    if (updates+1) % 1_000 == 0 or updates+1 == budget:
                        metrics, grad = logged_update(learner, batch, updates)
                        updates += 1
                        base.write_jsonl(logs["training"], dict(**summary(), **metrics, phase="train", grad_diag=grad,
                                                               d_t=metrics["d_k"], anti_windup_hits=pid.anti_windup_hits))
                    else:
                        learner.update(batch, updates)
                        updates += 1
                assert updates == vstep * env.size - warmup == int(agent.model.actor_update_count.item())
                if perf_counter() - last_progress >= 30:
                    now = perf_counter()
                    print(f"{updates:,}/{budget:,} updates, {(updates-last_updates)/(now-last_progress):.1f} updates/s", flush=True)
                    last_progress, last_updates = now, updates
                if updates in checkpoints:
                    base.atomic_torch_save(weights(), out / "checkpoints" / f"step-{updates:08d}.pt")
                    if updates == budget:
                        base.atomic_torch_save(weights(), out / "checkpoints/final.pt")
                    save_resume()
                    print(f"Saved milestone and resume at {updates:,} updates", flush=True)
                    if eval_milestones:
                        eval_start = perf_counter()
                        torch.cuda.empty_cache()
                        subprocess.run([sys.executable, "-u", str(ROOT / "evaluate_cv3.py"), "--group", "cv3",
                                        "--step", str(updates), "--track", "homo_actor"], check=True)
                        started += perf_counter() - eval_start
                        last_progress, last_updates = perf_counter(), updates
            if signal_request["save"]:
                save_resume()
                if signal_request["stop"]:
                    print(f"Paused with full state at {updates:,} updates", flush=True)
                    return
                signal_request["save"] = False

        result = summary()
        if smoke:
            change = [float((p.detach()-q).abs().max()) for p,q in zip(smoke_weight, originals)]
            if not all(x > 0 for x in change) or not all((agent.optim.state, agent.pi_optim.state)):
                raise ValueError(f"Smoke failed: optimizer did not update actor and encoder {change}")
            result["actor_encoder_max_parameter_change"] = change
        assert updates == budget and vstep*env.size == warmup + budget
        result.update(warmup_world_steps=warmup, c_emp_stats=costs, pid_final_state=pid.state_dict(), final_metrics=metrics,
                      final_grad_diag=grad, train_only_seconds=result["elapsed_seconds"], timestamp=base.now_iso())
        base.atomic_write_json(done, result)
        print(f"Completed {updates:,} updates in {result['elapsed_seconds']:.1f}s", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="isolated 1,600-world-step warmup and 16 real updates")
    parser.add_argument("--eval-milestones", action="store_true", help="run the homo_actor track after each durable milestone")
    args = parser.parse_args()
    train(smoke=args.smoke, eval_milestones=args.eval_milestones)
