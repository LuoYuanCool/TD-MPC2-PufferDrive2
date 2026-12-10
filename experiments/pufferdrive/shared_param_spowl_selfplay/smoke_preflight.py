"""Automatic preflight 32-vector-step smoke test (Section III & Section VI.2-3).

Runs in complete isolation; destroys all temporary smoke Replay & model state before exiting.
Formal C & B training always re-initialize independently from read-only 10M resume.pt.
"""
import gc
from pathlib import Path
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
    REPORT_DIR,
    RESUME_10M,
    TRAIN_SEED,
    add_readonly_sys_paths,
    atomic_write_json,
    create_warmstart_spowl_agent,
    enforce_strict_fp32,
    ensure_cache_env,
    ensure_output_dirs,
    gpu_snapshot,
    now_iso,
    protected_tree_signature,
)
from all_agents_env import AllAgentsDenseBatch
from collector import MultiAgentCollector

ensure_cache_env()
ensure_output_dirs()
add_readonly_sys_paths()

from native_reward_env import DenseBatch
from spowl_agent import CostReplay
from replay_mix import UpdateBatches


@torch.no_grad()
def sample_stochastic_actions_per_agent(agent, obs_batch: np.ndarray) -> np.ndarray:
    """Exact original model.encode + model.pi independent stochastic sampling, clamped to [-1, 1]."""
    x = torch.as_tensor(obs_batch, device=agent.device, dtype=torch.float32)
    z = agent.model.encode(x, None)
    act, _ = agent.model.pi(z, None)
    act = act.clamp(-1.0, 1.0)
    return act.cpu().numpy()


def verify_target_ddr_parity_vs_legacy(cfg, seed: int = 12345, steps: int = 16) -> dict:
    """Verify target-slot DDR-v1 reward in AllAgentsDenseBatch matches legacy DenseBatch < 1e-6 under identical maps/actions."""
    rng = np.random.default_rng(seed)
    map_ids = [0, 1, 2, 3]
    env_old = DenseBatch(cfg.drive_map_dir, len(map_ids), seed, 1, map_ids=map_ids, evaluation=False)
    env_new = AllAgentsDenseBatch(
        cfg.drive_map_dir,
        len(map_ids),
        seed,
        1,
        map_ids=map_ids,
        load_ppo_background=True,
        ppo_network=env_old.network,
        evaluation=False,
    )
    try:
        max_rew_diff = 0.0
        max_obs_diff = 0.0
        max_nat_diff = 0.0
        enabled = np.ones(len(map_ids), dtype=bool)
        for t in range(steps):
            act = rng.uniform(-1.0, 1.0, size=(len(map_ids), 2)).astype(np.float32)
            # Check pre-step obs parity
            obs_diff = float(np.max(np.abs(env_new.target_obs - env_old.obs)))
            max_obs_diff = max(max_obs_diff, obs_diff)

            old_next, old_rew, old_term, old_trunc = env_old.step(act, enabled)
            out = env_new.step_with_ppo_background(act, enabled)
            tgts = env_new.targets
            idx = np.arange(len(map_ids))
            new_next = out["next_obs_all"][idx, tgts]
            new_rew = out["rewards_ddr"][idx, tgts]
            new_nat = out["native_reward"][idx, tgts]
            new_term = out["terminated"][idx, tgts]
            new_trunc = out["truncated"][idx, tgts]
            old_nat = env_old.stats["reward"]

            rew_diff = float(np.max(np.abs(new_rew - old_rew)))
            nat_diff = float(np.max(np.abs(new_nat - old_nat)))
            next_diff = float(np.max(np.abs(new_next - old_next)))
            max_rew_diff = max(max_rew_diff, rew_diff)
            max_nat_diff = max(max_nat_diff, nat_diff)
            max_obs_diff = max(max_obs_diff, next_diff)

            assert np.array_equal(new_term, old_term), f"Step {t} terminal mismatch: {new_term} vs {old_term}"
            assert np.array_equal(new_trunc, old_trunc), f"Step {t} truncated mismatch: {new_trunc} vs {old_trunc}"
            assert rew_diff < 1e-6, f"Step {t} target DDR diff {rew_diff} >= 1e-6"
            assert next_diff < 1e-6, f"Step {t} target next_obs diff {next_diff} >= 1e-6"

        return {
            "steps_checked": steps,
            "envs_checked": len(map_ids),
            "max_ddr_reward_abs_diff": max_rew_diff,
            "max_native_reward_abs_diff": max_nat_diff,
            "max_obs_abs_diff": max_obs_diff,
            "pass_1e6": max_rew_diff < 1e-6 and max_obs_diff < 1e-6,
        }
    finally:
        env_old.close()
        env_new.close()


def run_preflight() -> dict:
    t0 = perf_counter()
    prec = enforce_strict_fp32(TRAIN_SEED, label="PREFLIGHT")

    # Save read-only protected baseline snapshot BEFORE anything else
    prot_base_path = REPORT_DIR / "protected_baseline.json"
    if not prot_base_path.exists():
        atomic_write_json(prot_base_path, protected_tree_signature())

    # 1. Inspect 10M resume.pt
    assert RESUME_10M.is_file(), f"Missing 10M checkpoint: {RESUME_10M}"
    ckpt_probe = torch.load(RESUME_10M, map_location="cpu", weights_only=False, mmap=True)
    for req_key in ("model", "scale"):
        assert req_key in ckpt_probe, f"Missing key {req_key} in resume.pt"
    for buf in ("lagrange_multiplier", "penalty_multiplier", "cost_limit"):
        assert buf in ckpt_probe["model"], f"Missing buffer {buf} in resume.pt['model']"
    ckpt_info = {
        "path": str(RESUME_10M),
        "step": int(ckpt_probe["step"]),
        "updates": int(ckpt_probe["updates"]),
        "scale_value": float(ckpt_probe["scale"]["value"].item()),
        "lagrange_multiplier": float(ckpt_probe["model"]["lagrange_multiplier"].item()),
        "penalty_multiplier": float(ckpt_probe["model"]["penalty_multiplier"].item()),
        "cost_limit": float(ckpt_probe["model"]["cost_limit"].item()),
    }
    del ckpt_probe

    # 2. Build temporary 16-env C-group smoke environment + warm-start SPOWL agent
    from common_sp import load_spowl_cfg_and_safety

    cfg_tmp, _ = load_spowl_cfg_and_safety(compile_flag=True, seed=TRAIN_SEED)

    # 2a. Verify exact target-slot DDR parity vs legacy DenseBatch
    parity = verify_target_ddr_parity_vs_legacy(cfg_tmp)
    print(f"[PREFLIGHT] Target DDR parity vs legacy DenseBatch: {parity}", flush=True)
    assert parity["pass_1e6"]

    # 2b. Run 32 Vector Steps (= 512 World Steps) of Group C shared self-play
    env = AllAgentsDenseBatch(cfg_tmp.drive_map_dir, cfg_tmp.drive_envs, TRAIN_SEED, cfg_tmp.drive_workers)
    try:
        agent, cfg, safety, warm_meta = create_warmstart_spowl_agent(
            env.envs[0], checkpoint_path=RESUME_10M, lr=1e-4, compile_flag=True, seed=TRAIN_SEED
        )
        replay = CostReplay(cfg)
        assert replay.capacity == 1_000_000, f"Unexpected replay capacity: {replay.capacity}"
        collector = MultiAgentCollector(env, collect_mode="all")

        distinct_obs_maps_checked = 0
        distinct_action_maps_checked = 0
        total_agent_transitions = 0
        total_world_steps = 0
        total_cost_events = 0
        enabled = np.ones(env.size, dtype=bool)
        actions_all = np.zeros((env.size, env.cap, 2), dtype=np.float32)

        for vstep in range(32):
            # Gather all active observations across 16 envs into one single batch (N_active, 1121)
            mask_bool = env.active_mask.astype(bool)
            active_idx = np.argwhere(mask_bool)
            obs_batch = env.obs_all[mask_bool]
            assert np.isfinite(obs_batch).all(), f"Nonfinite obs at vstep={vstep}"

            # Check same-map distinct 1121-dim observations across active cars
            if vstep == 0:
                for i in range(env.size):
                    slots = np.flatnonzero(mask_bool[i])
                    if len(slots) >= 2:
                        o_map = env.obs_all[i, slots]
                        # Every pair of cars on same map must have distinct observations
                        diffs = np.abs(o_map[:, None, :] - o_map[None, :, :]).max(axis=-1)
                        np.fill_diagonal(diffs, 1.0)
                        assert (diffs > 1e-4).all(), f"Duplicate obs on env {i}"
                        distinct_obs_maps_checked += 1

            # Independent stochastic per-agent action sampling a_i ~ pi_theta(.|o_i)
            act_batch = sample_stochastic_actions_per_agent(agent, obs_batch)
            assert np.isfinite(act_batch).all(), f"Nonfinite actions at vstep={vstep}"
            assert (act_batch >= -1.0).all() and (act_batch <= 1.0).all(), "Actions out of [-1, 1]"

            actions_all.fill(0.0)
            actions_all[mask_bool] = act_batch
            if vstep == 0:
                for i in range(env.size):
                    slots = np.flatnonzero(mask_bool[i])
                    if len(slots) >= 2:
                        a_map = actions_all[i, slots]
                        assert not np.allclose(a_map[0], a_map[1], atol=1e-7), "Suspicious identical actions"
                        distinct_action_maps_checked += 1

            step_out = env.step_all_agents(actions_all, enabled)
            total_world_steps += int(enabled.sum())
            c_info = collector.observe_and_commit(env, actions_all, step_out, replay, None, total_world_steps)
            total_agent_transitions += c_info["agent_transitions"]
            ev = step_out["events"][step_out["step_mask"]]
            assert np.all(ev <= 2), "Invalid native event code > 2"
            total_cost_events += int(np.isin(ev, [1, 2]).sum())

        assert distinct_obs_maps_checked > 0, "Expected at least one multi-agent map in 16 envs"
        # Flush in-flight trajectories as test-truncated (Section VI.2) into temp Replay
        flushed = collector.flush_truncated_for_smoke(replay)
        assert replay.num_eps > 0, "No trajectories written to temporary smoke CostReplay"
        assert replay.total_rows >= total_agent_transitions, (replay.total_rows, total_agent_transitions)

        # Verify 8 shared StructuredSPOWL.update() steps (includes 3 CapturedUpdate warmups + 5 graph replays)
        update_losses = []
        t_upd_start = None
        for u in range(8):
            if u == 4:
                torch.cuda.synchronize()
                t_upd_start = perf_counter()
            batches = UpdateBatches(replay.sample_updates(1), replay)
            metrics = agent.update(batches)
            vals = {k: float(v) for k, v in metrics.items()}
            assert np.isfinite(list(vals.values())).all(), f"Nonfinite update {u}: {vals}"
            update_losses.append(vals["total_loss"])
        torch.cuda.synchronize()
        steady_upd_sps = 4.0 / max(perf_counter() - t_upd_start, 1e-6)
        assert int(agent.model.actor_update_count.item()) == 8

        summary = {
            "timestamp": now_iso(),
            "status": "PASS",
            "elapsed_seconds": perf_counter() - t0,
            "precision": prec,
            "checkpoint_10m": ckpt_info,
            "warmstart_meta": warm_meta,
            "target_ddr_parity": parity,
            "smoke_32_vector_steps": {
                "vector_steps": 32,
                "world_steps": total_world_steps,
                "agent_transitions": total_agent_transitions,
                "mean_active_agents_per_env": total_agent_transitions / max(total_world_steps, 1),
                "distinct_obs_maps_checked": distinct_obs_maps_checked,
                "distinct_action_maps_checked": distinct_action_maps_checked,
                "natural_committed_before_flush": int(collector.total_committed_trajectories - flushed),
                "flushed_truncated_for_smoke": int(flushed),
                "replay_episodes": int(replay.num_eps),
                "replay_total_rows": int(replay.total_rows),
                "replay_capacity": int(replay.capacity),
                "replay_storage_device": str(replay._storage_device),
                "total_cost_events": total_cost_events,
                "updates_verified": 8,
                "update_losses": update_losses,
                "steady_update_sps_fp32": steady_upd_sps,
                "estimated_200k_train_hours_this_gpu_load": 200_000.0 / max(steady_upd_sps, 1e-3) / 3600.0,
            },
            "gpu_snapshot": gpu_snapshot(),
        }
        atomic_write_json(REPORT_DIR / "preflight_smoke.json", summary)
        print(
            f"[PREFLIGHT PASS] 32 vsteps = {total_world_steps} world steps / {total_agent_transitions} agent transitions "
            f"(avg {summary['smoke_32_vector_steps']['mean_active_agents_per_env']:.2f} cars/env) | "
            f"target DDR diff={parity['max_ddr_reward_abs_diff']:.3e} | "
            f"8 updates OK (steady {steady_upd_sps:.1f} upd/s, 200K ETA ~{summary['smoke_32_vector_steps']['estimated_200k_train_hours_this_gpu_load']:.2f}h) | "
            f"replay={replay._storage_device}",
            flush=True,
        )
        return summary
    finally:
        # Explicitly destroy all temporary smoke state!
        env.close()
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run_preflight()
