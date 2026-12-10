"""Shared-Parameter Full SPOWL training script for Group C (all-agent self-play) and Group B (single-target control).

Strictly enforces:
  - FP32 highest precision, TF32 disabled (Section VI.9).
  - Independent warm-start from read-only 10M resume.pt (model + scale ONLY; fresh optim + pi_optim with lr=1e-4,
    enc_lr_scale=0.3; fresh CostReplay capacity=1,000,000; actor_update_count=0; seed=1).
  - Exact step accounting (Section VI.1):
      Warmup: 625 Vector Steps = 10,000 World Steps (0 Gradient Updates)
      Formal: 12,500 Vector Steps = 200,000 World Steps (200,000 Gradient Updates; 16 sequential updates per Vector Step)
      Milestones: every 50,000 formal World Steps (= every 3,125 formal Vector Steps).
"""
import argparse
import gc
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "bridge") not in sys.path:
    sys.path.insert(0, str(ROOT / "bridge"))

from common_sp import (
    B_DIR,
    C_DIR,
    EVAL_DIR,
    LR_WARMSTART,
    MILESTONE_WORLD_STEPS,
    RESUME_10M,
    TRAIN_SEED,
    TRAIN_WORLD_STEPS,
    WARMUP_WORLD_STEPS,
    add_readonly_sys_paths,
    atomic_torch_save,
    atomic_write_json,
    create_warmstart_spowl_agent,
    enforce_strict_fp32,
    ensure_cache_env,
    ensure_output_dirs,
    gpu_snapshot,
    now_iso,
)
from all_agents_env import AllAgentsDenseBatch
from collector import MultiAgentCollector

ensure_cache_env()
ensure_output_dirs()
add_readonly_sys_paths()

from spowl_agent import CostReplay, layout_of
from offline_common import rng_state, restore_rng
from replay_mix import UpdateBatches
from trainer.pufferdrive import write_jsonl


@torch.no_grad()
def sample_stochastic_actions(agent, obs_batch: np.ndarray) -> np.ndarray:
    """Original model.encode + model.pi independent stochastic action sampling, clamped to [-1, 1]."""
    x = torch.as_tensor(obs_batch, device=agent.device, dtype=torch.float32)
    z = agent.model.encode(x, None)
    act, _ = agent.model.pi(z, None)
    return act.clamp(-1.0, 1.0).cpu().numpy()


def run_milestone_eval_subprocess(arm: str, train_world_steps: int, ckpt_path: Path, tracks: tuple[str, ...]):
    """Run lightweight isolated subprocess evaluations at intermediate checkpoints."""
    env_vars = {**os.environ, **ensure_cache_env()}
    for track in tracks:
        out_json = EVAL_DIR / f"{arm}_{train_world_steps}" / f"{track}.json"
        if out_json.is_file():
            print(f"[Milestone Eval] Skipping existing {out_json}", flush=True)
            continue
        cmd = [
            sys.executable, "-u", "-X", "faulthandler",
            str(ROOT / "evaluate_tracks.py"),
            "--tag", f"{arm}_{train_world_steps}",
            "--checkpoint", str(ckpt_path),
            "--track", track,
            "--output", str(out_json),
        ]
        print(f"[Milestone Eval] Running {arm}@{train_world_steps} {track} ...", flush=True)
        subprocess.run(cmd, env=env_vars, check=True)


def train_arm(arm: str, *, run_mid_evals: bool = True):
    assert arm in ("C", "B")
    out_dir = C_DIR if arm == "C" else B_DIR
    complete_path = out_dir / "logs/complete.json"
    if complete_path.is_file():
        print(f"[TRAIN {arm}] Already complete: {complete_path}", flush=True)
        return

    for sub in ("logs", "checkpoints", "configs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    prec = enforce_strict_fp32(TRAIN_SEED, label=f"TRAIN_{arm}")
    is_shared = (arm == "C")

    # Independent environment & model initialization from read-only 10M resume.pt
    from common_sp import load_spowl_cfg_and_safety

    cfg_init, _ = load_spowl_cfg_and_safety(lr=LR_WARMSTART, compile_flag=True, seed=TRAIN_SEED)
    env = AllAgentsDenseBatch(
        cfg_init.drive_map_dir,
        cfg_init.drive_envs,
        TRAIN_SEED,
        cfg_init.drive_workers,
        load_ppo_background=(not is_shared),
        evaluation=False,
    )
    assert env.size == 16
    assert WARMUP_WORLD_STEPS % env.size == 0 and TRAIN_WORLD_STEPS % env.size == 0
    warmup_vsteps = WARMUP_WORLD_STEPS // env.size       # 625
    train_vsteps = TRAIN_WORLD_STEPS // env.size         # 12,500
    total_vsteps = warmup_vsteps + train_vsteps          # 13,125
    milestone_vsteps = {m // env.size: m for m in MILESTONE_WORLD_STEPS}  # 3125, 6250, 9375, 12500

    try:
        agent, cfg, safety, warm_meta = create_warmstart_spowl_agent(
            env.envs[0],
            checkpoint_path=RESUME_10M,
            lr=LR_WARMSTART,
            compile_flag=True,
            seed=TRAIN_SEED,
            reset_actor_update_count=True,
        )
        native_layout = layout_of(env.envs[0])
        replay = CostReplay(cfg)
        assert replay.capacity == 1_000_000
        collector = MultiAgentCollector(env, collect_mode=("all" if is_shared else "target_only"))

        resolved_cfg = {
            "arm": arm,
            "collect_mode": collector.collect_mode,
            "behavior_policy": "shared_per_agent_stochastic_pi" if is_shared else "target_stochastic_pi_bg_frozen_2b_ppo",
            "precision": prec,
            "warmstart": warm_meta,
            "native_layout": native_layout,
            "budget": {
                "num_envs": env.size,
                "warmup_vector_steps": warmup_vsteps,
                "warmup_world_steps": WARMUP_WORLD_STEPS,
                "train_vector_steps": train_vsteps,
                "train_world_steps": TRAIN_WORLD_STEPS,
                "total_vector_steps": total_vsteps,
                "total_world_steps": WARMUP_WORLD_STEPS + TRAIN_WORLD_STEPS,
                "gradient_updates_target": TRAIN_WORLD_STEPS,
                "updates_per_vector_step": env.size,
                "milestones_train_world_steps": list(MILESTONE_WORLD_STEPS),
            },
            "lr": LR_WARMSTART,
            "enc_lr_scale": cfg.enc_lr_scale,
            "replay_capacity": replay.capacity,
            "seed": TRAIN_SEED,
            "gpu": torch.cuda.get_device_name(0),
            "spowl_safety": safety,
        }
        atomic_write_json(out_dir / "configs/resolved.json", resolved_cfg)

        resume_path = out_dir / "checkpoints/resume.pt"
        train_log = (out_dir / "logs/training.jsonl").open("a+", buffering=1)
        ep_log = (out_dir / "logs/episodes.jsonl").open("a+", buffering=1)
        files = {"training": train_log, "episodes": ep_log}

        # Counters
        vstep = 0
        total_world_steps = 0
        train_world_steps = 0
        total_agent_transitions = 0
        train_agent_transitions = 0
        gradient_updates = 0
        elapsed = 0.0
        eval_seconds = 0.0
        last_metrics = {}

        if resume_path.is_file():
            saved = torch.load(resume_path, map_location="cpu", weights_only=False, mmap=True)
            assert saved["arm"] == arm
            agent.load(saved)
            agent.optim.load_state_dict(saved["optimizer"])
            agent.pi_optim.load_state_dict(saved["policy_optimizer"])
            agent.scale.load_state_dict(saved["scale"])
            if saved["episodes"]:
                replay.restore(saved)
            env.restore(saved["simulator"])
            collector.restore(saved["collector"])
            vstep = int(saved["vector_steps"])
            total_world_steps = int(saved["total_world_steps"])
            train_world_steps = int(saved["train_world_steps"])
            total_agent_transitions = int(saved["total_agent_transitions"])
            train_agent_transitions = int(saved["train_agent_transitions"])
            gradient_updates = int(saved["gradient_updates"])
            elapsed = float(saved["elapsed_seconds"])
            eval_seconds = float(saved["evaluation_seconds"])
            restore_rng(saved["rng"])
            for k, f in files.items():
                off = saved["offsets"][k]
                if f.tell() < off:
                    raise RuntimeError(f"Missing committed log data for {k}")
                f.truncate(off)
                f.seek(0, 2)
            del saved
            print(
                f"[TRAIN {arm}] Resumed at vstep={vstep:,} | train_world_steps={train_world_steps:,} | "
                f"updates={gradient_updates:,} | agent_transitions={total_agent_transitions:,}",
                flush=True,
            )

        pending = {"save": False, "stop": False}

        def handle_sig(sig, _):
            pending["save"] = True
            pending["stop"] |= (sig != signal.SIGUSR1)

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
            signal.signal(sig, handle_sig)

        t_begin = perf_counter() - elapsed

        def milestone_payload():
            return dict(
                arm=arm,
                model=agent.model.state_dict(),
                scale=agent.scale.state_dict(),
                native_layout=native_layout,
                precision=prec,
                vector_steps=vstep,
                total_world_steps=total_world_steps,
                train_world_steps=train_world_steps,
                total_agent_transitions=total_agent_transitions,
                train_agent_transitions=train_agent_transitions,
                gradient_updates=gradient_updates,
                replay_episodes=replay.num_eps,
                replay_total_rows=replay.total_rows,
                elapsed_seconds=perf_counter() - t_begin,
            )

        def save_resume():
            for f in files.values():
                f.flush()
            payload = dict(
                **milestone_payload(),
                optimizer=agent.optim.state_dict(),
                policy_optimizer=agent.pi_optim.state_dict(),
                evaluation_seconds=eval_seconds,
                episodes=replay.num_eps,
                episode_boundaries=list(replay.episodes),
                buffer=replay._buffer.state_dict() if replay.num_eps else None,
                simulator=env.save(),
                collector=collector.save(),
                rng=rng_state(),
                offsets={k: f.tell() for k, f in files.items()},
            )
            atomic_torch_save(payload, resume_path)

        enabled = np.ones(env.size, dtype=bool)
        actions_all = np.zeros((env.size, env.cap, 2), dtype=np.float32)
        last_log_t = perf_counter()
        last_log_world = total_world_steps
        last_log_upd = gradient_updates

        print(
            f"[TRAIN {arm}] Starting: warmup={WARMUP_WORLD_STEPS:,} world steps ({warmup_vsteps} vsteps) + "
            f"train={TRAIN_WORLD_STEPS:,} world steps ({train_vsteps} vsteps, {TRAIN_WORLD_STEPS:,} updates) | "
            f"lr={LR_WARMSTART}, enc_lr={LR_WARMSTART * cfg.enc_lr_scale}",
            flush=True,
        )

        try:
            while vstep < total_vsteps:
                in_warmup = (vstep < warmup_vsteps)
                actions_all.fill(0.0)

                if is_shared:
                    # Group C: batch all active agents across 16 envs -> independent stochastic pi sampling
                    mask_bool = env.active_mask.astype(bool)
                    obs_batch = env.obs_all[mask_bool]
                    act_batch = sample_stochastic_actions(agent, obs_batch)
                    actions_all[mask_bool] = act_batch
                    step_out = env.step_all_agents(actions_all, enabled)
                else:
                    # Group B: target car stochastic pi sampling; background frozen 2B-PPO
                    tgt_act = sample_stochastic_actions(agent, env.target_obs)
                    actions_all[np.arange(env.size), env.targets] = tgt_act
                    step_out = env.step_with_ppo_background(tgt_act, enabled)

                vstep += 1
                total_world_steps += env.size
                if not in_warmup:
                    train_world_steps += env.size

                c_info = collector.observe_and_commit(env, actions_all, step_out, replay, ep_log, total_world_steps)
                n_ag = c_info["agent_transitions"]
                total_agent_transitions += n_ag
                if not in_warmup:
                    train_agent_transitions += n_ag

                # Perform exactly 16 sequential shared StructuredSPOWL updates per formal Vector Step
                if not in_warmup:
                    batches = UpdateBatches(replay.sample_updates(env.size), replay)
                    for _ in range(env.size):
                        last_metrics = agent.update(batches)
                        gradient_updates += 1
                    assert gradient_updates == train_world_steps
                    assert int(agent.model.actor_update_count.item()) == gradient_updates

                now = perf_counter()
                formal_vstep = max(0, vstep - warmup_vsteps)
                at_warmup_end = (vstep == warmup_vsteps)
                at_milestone = (not in_warmup) and (formal_vstep in milestone_vsteps)

                if now - last_log_t >= 30.0 or at_warmup_end or at_milestone or pending["save"]:
                    dt = max(now - last_log_t, 1e-6)
                    w_sps = (total_world_steps - last_log_world) / dt
                    u_sps = (gradient_updates - last_log_upd) / dt
                    raw = {k: float(v) for k, v in last_metrics.items()} if last_metrics else {}
                    if raw and not np.isfinite(list(raw.values())).all():
                        raise RuntimeError(f"Nonfinite training metrics at train_world_steps={train_world_steps}: {raw}")
                    row = dict(
                        phase="warmup" if in_warmup else "train",
                        vector_steps=vstep,
                        total_world_steps=total_world_steps,
                        train_world_steps=train_world_steps,
                        total_agent_transitions=total_agent_transitions,
                        train_agent_transitions=train_agent_transitions,
                        gradient_updates=gradient_updates,
                        replay_episodes=replay.num_eps,
                        replay_total_rows=replay.total_rows,
                        elapsed_seconds=now - t_begin,
                        world_sps=w_sps,
                        update_sps=u_sps,
                        mean_active_agents=total_agent_transitions / max(total_world_steps, 1),
                        **raw,
                    )
                    write_jsonl(train_log, row)
                    print(
                        f"[{arm}] vstep={vstep:,}/{total_vsteps:,} | train_world={train_world_steps:,}/{TRAIN_WORLD_STEPS:,} | "
                        f"upd={gradient_updates:,} ({u_sps:.1f} upd/s) | agent_tr={total_agent_transitions:,} "
                        f"({row['mean_active_agents']:.2f}/env) | ep={replay.num_eps:,} | "
                        f"loss={raw.get('total_loss', float('nan')):.3f} | "
                        f"lam={raw.get('lagrange_multiplier', float('nan')):.4f} mu={raw.get('penalty_multiplier', float('nan')):.4f}",
                        flush=True,
                    )
                    last_log_t = now
                    last_log_world = total_world_steps
                    last_log_upd = gradient_updates

                if at_milestone:
                    ms_step = milestone_vsteps[formal_vstep]
                    ckpt_file = out_dir / "checkpoints" / f"step-{ms_step:08d}.pt"
                    atomic_torch_save(milestone_payload(), ckpt_file)
                    if ms_step == TRAIN_WORLD_STEPS:
                        atomic_torch_save(milestone_payload(), out_dir / "checkpoints/final.pt")
                    save_resume()
                    print(f"[{arm}] Saved milestone checkpoint {ckpt_file.name}", flush=True)

                    # Lightweight intermediate tracking evals during C training (50K / 100K / 150K)
                    if run_mid_evals and arm == "C" and ms_step < TRAIN_WORLD_STEPS:
                        t_ev0 = perf_counter()
                        run_milestone_eval_subprocess("C", ms_step, ckpt_file, ("homo_actor", "target_actor_bg_ppo"))
                        eval_seconds += perf_counter() - t_ev0
                        last_log_t = perf_counter()

                elif pending["save"]:
                    save_resume()
                    pending["save"] = False
                    if pending["stop"]:
                        print(f"[{arm}] Cleanly paused via signal at train_world_steps={train_world_steps:,}", flush=True)
                        return

            # Sanity assertions at completion
            assert vstep == total_vsteps
            assert total_world_steps == WARMUP_WORLD_STEPS + TRAIN_WORLD_STEPS
            assert train_world_steps == TRAIN_WORLD_STEPS
            assert gradient_updates == TRAIN_WORLD_STEPS
            assert int(agent.model.actor_update_count.item()) == TRAIN_WORLD_STEPS

            complete_obj = {
                "timestamp": now_iso(),
                "arm": arm,
                "precision": prec,
                "vector_steps": vstep,
                "warmup_world_steps": WARMUP_WORLD_STEPS,
                "train_world_steps": train_world_steps,
                "total_world_steps": total_world_steps,
                "total_agent_transitions": total_agent_transitions,
                "train_agent_transitions": train_agent_transitions,
                "mean_active_agents_per_env": total_agent_transitions / max(total_world_steps, 1),
                "gradient_updates": gradient_updates,
                "replay_episodes": replay.num_eps,
                "replay_total_rows": replay.total_rows,
                "replay_storage_device": str(replay._storage_device),
                "elapsed_seconds": perf_counter() - t_begin,
                "evaluation_seconds": eval_seconds,
                "train_only_seconds": (perf_counter() - t_begin) - eval_seconds,
                "final_checkpoint": str(out_dir / "checkpoints/final.pt"),
                "final_metrics": {k: float(v) for k, v in last_metrics.items()},
                "ddr_target_means": dict(zip(env.columns, (env.component_sum_target / max(env.measured_world_steps, 1)).tolist())),
                "ddr_all_agents_means": dict(zip(env.columns, (env.component_sum_all / max(env.measured_agent_transitions, 1)).tolist())),
                "gpu_end": gpu_snapshot(),
            }
            atomic_write_json(complete_path, complete_obj)
            # Clean up bulky rolling replay resume.pt once complete.json & final.pt are safely committed
            if resume_path.is_file():
                resume_path.unlink()
            print(
                f"[TRAIN {arm} COMPLETE] train_world={train_world_steps:,}, updates={gradient_updates:,}, "
                f"agent_transitions={total_agent_transitions:,}, train_time={complete_obj['train_only_seconds']/60:.1f} min",
                flush=True,
            )
        finally:
            for f in files.values():
                if not f.closed:
                    f.close()
    finally:
        env.close()
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("C", "B"), required=True)
    p.add_argument("--no-mid-evals", action="store_true")
    args = p.parse_args()
    train_arm(args.arm, run_mid_evals=not args.no_mid_evals)


if __name__ == "__main__":
    main()
