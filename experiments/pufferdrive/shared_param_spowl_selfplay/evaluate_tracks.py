"""Isolated 256-scene 4-track evaluator with dual perspectives (All Controlled Agents & Target Vehicle).

Tracks:
  1. homo_actor                 (Track 1): ALL active cars use tested deterministic Actor-only tanh(mean).
  2. target_spowl_bg_same_actor (Track 2): Target uses original Full SPOWL (H=3); others use tested deterministic Actor-only.
  3. target_spowl_bg_ppo        (Track 3A): Target uses original Full SPOWL (H=3); others use frozen 2B-PPO.
  4. target_actor_bg_ppo        (Track 3B): Target uses tested deterministic Actor-only; others use frozen 2B-PPO.
  5. target_spowl_bg_10m_actor  (Track 4): Target uses original Full SPOWL (H=3); others use frozen 10M SPOWL Actor-only.

Strictly obeys:
  - Runs as an isolated subprocess (`python -u -X faulthandler`) to avoid PufferDrive C lifecycle issues.
  - Strictly locks FP32 highest precision (TF32 disabled).
  - Fixed 256 validation scenarios (224 outside-goal), seed 20261119, deterministic inference.
  - All-Agents metrics track EVERY active controlled vehicle's complete independent first lifecycle (raw numerator/denominator
    AND per-scene counts for 20,000-draw scene-cluster paired bootstrap).
  - Target-Vehicle metrics (including cost_budget_violation_rate) are computed strictly on target vehicle only.
  - Optional `--save-diag-trajs` saves the exact first 64 scenes' real trajectories (zero extra simulation runs!).
"""
import argparse
import csv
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
    EVAL_SEED,
    RESUME_10M,
    VAL_MAP_IDS_PATH,
    add_readonly_sys_paths,
    atomic_torch_save,
    atomic_write_json,
    create_warmstart_spowl_agent,
    enforce_strict_fp32,
    ensure_cache_env,
    ensure_output_dirs,
    gpu_snapshot,
    now_iso,
    read_json,
)
from all_agents_env import AllAgentsDenseBatch

ensure_cache_env()
ensure_output_dirs()
add_readonly_sys_paths()

from spowl_agent import TELEMETRY, layout_for_loading
from cost_budget import cost_to_go, windows
from validation import summarize
from mixed_env import frozen_policy


def weighted_percentile(values, weights, quantiles):
    ix = np.argsort(values)
    x, w = values[ix], weights[ix]
    return np.interp(quantiles, np.cumsum(w) / w.sum(), x).tolist()


def budget_statistics(events, limit):
    windows_by_episode = [windows(cost_to_go(np.isin(e, [1, 2]))) for e in events if len(e) >= 3]
    if not windows_by_episode:
        return dict(eligible_episodes=0, windows=0, mean=None, violation_rate=None)
    values = np.concatenate([w.flatten() for w in windows_by_episode])
    weights = np.concatenate([np.full(w.size, 1.0 / w.size) for w in windows_by_episode])
    return dict(
        eligible_episodes=len(windows_by_episode),
        windows=sum(map(len, windows_by_episode)),
        state_occurrences=int(len(values)),
        mean=float(np.average(values, weights=weights)),
        violation_rate=float(np.average(values > limit, weights=weights)),
        quantiles_percent=[0, 25, 50, 75, 90, 95, 99, 100],
        cost_to_go_quantiles=weighted_percentile(values, weights, np.array([0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0])),
    )

ALL_TRACKS = (
    "homo_actor",
    "target_spowl_bg_same_actor",
    "target_spowl_bg_ppo",
    "target_actor_bg_ppo",
    "target_spowl_bg_10m_actor",
)


@torch.no_grad()
def deterministic_actor_actions(agent, obs_batch: np.ndarray) -> np.ndarray:
    """Original model.encode + model.pi deterministic tanh(mean) inference."""
    x = torch.as_tensor(obs_batch, device=agent.device, dtype=torch.float32)
    z = agent.model.encode(x, None)
    _, info = agent.model.pi(z, None)
    return info["mean"].clamp(-1.0, 1.0).cpu().numpy()


def aggregate_target(rows: list[dict]) -> dict:
    res = summarize(rows)
    for k in ("safe_success", "dnf_rate", "episode_cost", "initial_discounted_cost", "ddr_episode_return"):
        res[k] = float(np.mean([r[k] for r in rows]))
    res["n_scenes"] = len(rows)
    res["n_safe_success"] = int(sum(bool(r["safe_success"]) for r in rows))
    res["n_reached"] = int(sum(bool(r["success"]) for r in rows))
    res["n_collision"] = int(sum(bool(r["collision_rate"]) for r in rows))
    res["n_offroad"] = int(sum(bool(r["offroad_rate"]) for r in rows))
    res["n_timeout"] = int(sum(bool(r["timeout_rate"]) for r in rows))
    return res


def aggregate_all_agents(vehicle_rows: list[dict]) -> dict:
    n = len(vehicle_rows)
    assert n > 0
    n_reached = int(sum(bool(r["success"]) for r in vehicle_rows))
    n_safe = int(sum(bool(r["safe_success"]) for r in vehicle_rows))
    n_col = int(sum(bool(r["collision_rate"]) for r in vehicle_rows))
    n_off = int(sum(bool(r["offroad_rate"]) for r in vehicle_rows))
    n_to = int(sum(bool(r["timeout_rate"]) for r in vehicle_rows))
    return {
        "n_vehicles": n,
        "n_reached": n_reached,
        "reached_rate": n_reached / n,
        "n_safe_success": n_safe,
        "safe_success_rate": n_safe / n,
        "n_collision": n_col,
        "collision_rate": n_col / n,
        "n_offroad": n_off,
        "offroad_rate": n_off / n,
        "n_timeout": n_to,
        "timeout_rate": n_to / n,
        "route_completion": float(np.mean([r["route_completion"] for r in vehicle_rows])),
        "average_speed": float(np.mean([r["average_speed"] for r in vehicle_rows])),
        "episode_cost": float(np.mean([r["episode_cost"] for r in vehicle_rows])),
        "ddr_episode_return": float(np.mean([r["ddr_episode_return"] for r in vehicle_rows])),
    }


def evaluate_track(
    tag: str,
    checkpoint_path: Path,
    track: str,
    output_json: Path,
    *,
    save_diag_trajs: Path | None = None,
    diag_scenes: int = 64,
):
    assert track in ALL_TRACKS
    if output_json.is_file() and (save_diag_trajs is None or save_diag_trajs.is_file()):
        print(f"[EVAL SKIP] Already exists: {output_json}", flush=True)
        return

    t0 = perf_counter()
    prec = enforce_strict_fp32(EVAL_SEED, label=f"EVAL_{tag}_{track}")

    maps = read_json(VAL_MAP_IDS_PATH)
    assert len(maps) == len(set(maps)) == 256

    saved_meta = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    layout_spec = saved_meta["native_layout"]
    del saved_meta
    driver_spec = layout_for_loading(layout_spec)

    use_spowl_target = track in ("target_spowl_bg_same_actor", "target_spowl_bg_ppo", "target_spowl_bg_10m_actor")
    use_ppo_bg = track in ("target_spowl_bg_ppo", "target_actor_bg_ppo")
    use_10m_bg = (track == "target_spowl_bg_10m_actor")

    agent, cfg, safety, load_meta = create_warmstart_spowl_agent(
        driver_spec,
        checkpoint_path=checkpoint_path,
        compile_flag=use_spowl_target,
        seed=EVAL_SEED,
        reset_actor_update_count=False,
    )
    agent.model.eval()
    limit = float(safety["cost_limit"])

    bg_10m_agent = None
    if use_10m_bg:
        bg_10m_agent, _, _, _ = create_warmstart_spowl_agent(
            driver_spec,
            checkpoint_path=RESUME_10M,
            compile_flag=False,
            seed=EVAL_SEED,
            reset_actor_update_count=False,
        )
        bg_10m_agent.model.eval()

    shared_ppo = None
    target_rows = []
    target_events = []
    all_vehicle_rows = []
    scene_all_agents = []
    plan_stats = []
    changed_actions = 0
    changed_distances = []
    numeric_failures = []
    diag_trajectories = [] if save_diag_trajs is not None else None

    for offset in range(0, 256, cfg.drive_envs):
        group = maps[offset : offset + cfg.drive_envs]
        env = AllAgentsDenseBatch(
            cfg.drive_validation_dir,
            len(group),
            EVAL_SEED,
            cfg.drive_workers,
            map_ids=group,
            load_ppo_background=use_ppo_bg,
            ppo_network=shared_ppo,
            evaluation=True,
        )
        if use_ppo_bg and shared_ppo is None:
            shared_ppo = env.network

        try:
            agent.plan_mean.zero_()
            n_envs = env.size
            cap = env.cap
            max_steps = env.max_steps
            active0 = env.active_mask.astype(bool).copy()
            # Track first complete independent lifecycle for EVERY active controlled vehicle
            life_open = active0.copy()
            life_len = np.zeros((n_envs, cap), dtype=np.int32)
            life_hit = np.zeros((n_envs, cap), dtype=np.int32)
            life_off = np.zeros((n_envs, cap), dtype=np.int32)
            life_spd = np.zeros((n_envs, cap), dtype=np.float64)
            life_ddr = np.zeros((n_envs, cap), dtype=np.float64)
            life_nat = np.zeros((n_envs, cap), dtype=np.float64)
            life_events = [[[] for _ in range(cap)] for _ in range(n_envs)]
            life_start_dist = env.init_distances.copy()
            life_identities = [
                [env.slot_identity(i, s) if active0[i, s] else None for s in range(cap)]
                for i in range(n_envs)
            ]
            target_identities = [env.identity(i) for i in range(n_envs)]
            target_done = np.zeros(n_envs, dtype=bool)
            target_first = np.ones(n_envs, dtype=bool)

            # Optional trajectory recording for first `diag_scenes` scenes (zero extra sim!)
            record_block = (diag_trajectories is not None) and (offset < diag_scenes)
            if record_block:
                rec_obs = [[ [env.obs_all[i, s].copy()] if active0[i, s] else [] for s in range(cap)] for i in range(n_envs)]
                rec_act = [[ [] for _ in range(cap)] for _ in range(n_envs)]
                rec_rew = [[ [] for _ in range(cap)] for _ in range(n_envs)]
                rec_ev = [[ [] for _ in range(cap)] for _ in range(n_envs)]
                rec_term = [[ [] for _ in range(cap)] for _ in range(n_envs)]
                rec_trunc = [[ [] for _ in range(cap)] for _ in range(n_envs)]

            block_vehicle_rows = [[] for _ in range(n_envs)]
            block_target_rows = [None] * n_envs
            block_target_events = [None] * n_envs

            def finalize_vehicle(i: int, s: int, term: bool, trunc: bool, *, failed: bool = False):
                st = env.stats_all[i, s]
                ident = life_identities[i][s]
                L = int(life_len[i, s])
                hit = int(life_hit[i, s])
                off = int(life_off[i, s])
                ev_arr = np.asarray(life_events[i][s], dtype=np.uint8)
                if failed:
                    success = False
                    timeout = False
                    dist = float(ident["start_goal_distance"]) if L == 0 else float(st["distance"])
                    nat_log_ret = 0.0 if L == 0 else float(st["native_log_return"])
                else:
                    success = bool(st["reached"])
                    timeout = bool(st["time_limit"] and not success)
                    dist = float(st["distance"])
                    nat_log_ret = float(st["native_log_return"])
                sd = float(life_start_dist[i, s])
                route = 1.0 if success else (0.0 if (failed and L == 0) else float(np.clip(1.0 - dist / max(sd, 1e-6), 0.0, 1.0)))
                safe_ok = bool(success and hit == 0 and off == 0)
                gt = cost_to_go(np.isin(ev_arr, [1, 2])) if len(ev_arr) else np.array([0.0])
                vrow = dict(
                    **ident,
                    end_goal_distance=dist,
                    starts_inside_goal_radius=bool(sd < 2.0),
                    episode_length=L,
                    success=success,
                    safe_success=safe_ok,
                    collision_rate=bool(hit > 0),
                    offroad_rate=bool(off > 0),
                    timeout_rate=timeout,
                    dnf_rate=bool(not (success or hit > 0 or off > 0)),
                    collision_steps=hit,
                    offroad_steps=off,
                    episode_cost=int(hit + off),
                    initial_discounted_cost=float(gt[0]),
                    route_completion=route,
                    average_speed=float(life_spd[i, s] / max(L, 1)),
                    episode_reward=float(life_nat[i, s]),
                    native_episode_return=float(life_nat[i, s]),
                    native_log_return=nat_log_ret,
                    ddr_episode_return=float(life_ddr[i, s]),
                    terminated=bool(term),
                    truncated=bool(trunc),
                    outer_map_replacement=False,
                    numeric_failure=bool(failed),
                )
                block_vehicle_rows[i].append(vrow)

                if s == int(env.targets[i]):
                    trow = dict(
                        **target_identities[i],
                        start_goal_distance=sd,
                        end_goal_distance=dist,
                        starts_inside_goal_radius=bool(sd < 2.0),
                        episode_length=L,
                        success=success,
                        safe_success=safe_ok,
                        collision_rate=bool(hit > 0),
                        offroad_rate=bool(off > 0),
                        timeout_rate=timeout,
                        dnf_rate=bool(not (success or hit > 0 or off > 0)),
                        collision_steps=hit,
                        offroad_steps=off,
                        episode_cost=int(hit + off),
                        initial_discounted_cost=float(gt[0]),
                        route_completion=route,
                        average_speed=float(life_spd[i, s] / max(L, 1)),
                        episode_reward=float(life_nat[i, s]),
                        native_episode_return=float(life_nat[i, s]),
                        native_log_return=nat_log_ret,
                        ddr_episode_return=float(life_ddr[i, s]),
                        terminated=bool(term),
                        truncated=bool(trunc),
                        outer_map_replacement=False,
                        numeric_failure=bool(failed),
                    )
                    block_target_rows[i] = trow
                    block_target_events[i] = ev_arr
                    target_done[i] = True

                if record_block and L >= 1:
                    diag_trajectories.append(
                        dict(
                            scene_idx=offset + i,
                            map_id=int(group[i]),
                            agent_slot=int(s),
                            is_target=bool(s == int(env.targets[i])),
                            obs=np.asarray(rec_obs[i][s], dtype=np.float32),        # (L+1, 1121)
                            action=np.asarray(rec_act[i][s], dtype=np.float32),     # (L, 2)
                            reward_ddr=np.asarray(rec_rew[i][s], dtype=np.float32), # (L,)
                            event=np.asarray(rec_ev[i][s], dtype=np.uint8),         # (L,)
                            terminated=np.asarray(rec_term[i][s], dtype=np.bool_),  # (L,)
                            truncated=np.asarray(rec_trunc[i][s], dtype=np.bool_),  # (L,)
                        )
                    )

            actions_all = np.zeros((n_envs, cap, 2), dtype=np.float32)

            for tick in range(max_steps):
                env_enabled = life_open.any(axis=1)
                if not env_enabled.any():
                    break
                torch.manual_seed(EVAL_SEED + offset * 1000 + tick)
                actions_all.fill(0.0)

                if track == "homo_actor":
                    step_slot_mask = active0 & env_enabled[:, None]
                    obs_batch = env.obs_all[step_slot_mask]
                    act_batch = deterministic_actor_actions(agent, obs_batch)
                    actions_all[step_slot_mask] = act_batch
                    step_out = env.step_all_agents(actions_all, env_enabled)

                elif track == "target_actor_bg_ppo":
                    tgt_act = deterministic_actor_actions(agent, env.target_obs)
                    actions_all[np.arange(n_envs), env.targets] = tgt_act
                    step_out = env.step_with_ppo_background(tgt_act, env_enabled)

                else:
                    # Tracks 2, 3A, 4: target runs original Full SPOWL (H=3)
                    tgt_act, mean, stats, bad, diagnostics = agent.step_actions(
                        env.target_obs, target_first, mode="full_spowl", evaluation=True
                    )
                    tgt_active_now = env_enabled & (~target_done)
                    if tgt_active_now.any():
                        plan_stats.extend(stats[tgt_active_now].tolist())
                        planned = diagnostics[1].cpu().numpy()
                        rejected = tgt_active_now & (~bad) & stats[:, TELEMETRY.index("plan_rejected")].astype(bool)
                        changed = rejected & ((planned != tgt_act).any(1) | (~np.isfinite(planned).all(1)))
                        changed_actions += int(changed.sum())
                        elig = changed & np.isfinite(planned).all(1)
                        if elig.any():
                            changed_distances.extend(np.linalg.norm(planned[elig] - tgt_act[elig], axis=1).tolist())
                    agent.plan_mean.copy_(mean)

                    # Handle any numeric failure on target cleanly
                    for i in np.flatnonzero(tgt_active_now & bad):
                        numeric_failures.append(dict(map_id=int(group[i]), tick=tick))
                        finalize_vehicle(int(i), int(env.targets[i]), False, True, failed=True)
                        life_open[i, int(env.targets[i])] = False
                        tgt_act[i] = 0.0

                    # Guard nonfinite actions on already-finished targets if scene continues for other cars
                    bad_any = ~np.isfinite(tgt_act).all(1)
                    if bad_any.any():
                        tgt_act[bad_any] = 0.0

                    env_enabled = life_open.any(axis=1)
                    if not env_enabled.any():
                        break

                    if track == "target_spowl_bg_ppo":
                        actions_all[np.arange(n_envs), env.targets] = tgt_act
                        step_out = env.step_with_ppo_background(tgt_act, env_enabled)
                    else:
                        # Background cars use either same model's deterministic Actor (Track 2) or 10M Actor (Track 4)
                        bg_model = agent if track == "target_spowl_bg_same_actor" else bg_10m_agent
                        bg_mask = active0 & env_enabled[:, None]
                        bg_mask[np.arange(n_envs), env.targets] = False
                        if bg_mask.any():
                            bg_obs = env.obs_all[bg_mask]
                            bg_act = deterministic_actor_actions(bg_model, bg_obs)
                            actions_all[bg_mask] = bg_act
                        actions_all[np.arange(n_envs), env.targets] = tgt_act
                        step_out = env.step_all_agents(actions_all, env_enabled)

                # Capture executed actions for PPO background slots too (for diagnostic recording!)
                if use_ppo_bg:
                    for i in np.flatnonzero(env_enabled):
                        n_i = int(env.active_counts[i])
                        actions_all[i, :n_i] = env.envs[i].actions[:n_i]

                term = step_out["terminated"]
                trunc = step_out["truncated"]
                rew_ddr = step_out["rewards_ddr"]
                rew_nat = step_out["native_reward"]
                evs = step_out["events"]
                next_obs_all = step_out["next_obs_all"]

                # Update target_first for SPOWL plan_mean reset if target respawns while scene keeps stepping
                tgt_ended_now = term[np.arange(n_envs), env.targets] | trunc[np.arange(n_envs), env.targets]
                target_first = tgt_ended_now.copy()

                for i in np.flatnonzero(env_enabled):
                    i = int(i)
                    for s in np.flatnonzero(life_open[i]):
                        s = int(s)
                        life_len[i, s] += 1
                        ev = int(evs[i, s])
                        life_events[i][s].append(ev)
                        if ev == 1:
                            life_hit[i, s] += 1
                        elif ev == 2:
                            life_off[i, s] += 1
                        life_spd[i, s] += float(env.stats_all["speed"][i, s])
                        life_ddr[i, s] += float(rew_ddr[i, s])
                        life_nat[i, s] += float(rew_nat[i, s])

                        if record_block:
                            rec_obs[i][s].append(next_obs_all[i, s].copy())
                            rec_act[i][s].append(actions_all[i, s].copy())
                            rec_rew[i][s].append(float(rew_ddr[i, s]))
                            rec_ev[i][s].append(ev)
                            rec_term[i][s].append(bool(term[i, s]))
                            rec_trunc[i][s].append(bool(trunc[i, s]))

                        if term[i, s] or trunc[i, s]:
                            finalize_vehicle(i, s, bool(term[i, s]), bool(trunc[i, s]), failed=False)
                            life_open[i, s] = False

            if life_open.any():
                raise RuntimeError(f"Unfinished vehicles after {max_steps} ticks in block offset={offset}")

            for i in range(n_envs):
                assert block_target_rows[i] is not None
                target_rows.append(block_target_rows[i])
                target_events.append(block_target_events[i])
                vrows = block_vehicle_rows[i]
                all_vehicle_rows.extend(vrows)
                # Scene-level numerator/denominator record for 20,000-draw scene-cluster paired bootstrap
                scene_all_agents.append(
                    dict(
                        map_id=int(group[i]),
                        scenario_id=block_target_rows[i]["scenario_id"],
                        n_vehicles=len(vrows),
                        n_reached=int(sum(bool(r["success"]) for r in vrows)),
                        n_safe_success=int(sum(bool(r["safe_success"]) for r in vrows)),
                        n_collision=int(sum(bool(r["collision_rate"]) for r in vrows)),
                        n_offroad=int(sum(bool(r["offroad_rate"]) for r in vrows)),
                        n_timeout=int(sum(bool(r["timeout_rate"]) for r in vrows)),
                        sum_route_completion=float(sum(r["route_completion"] for r in vrows)),
                        sum_episode_cost=float(sum(r["episode_cost"] for r in vrows)),
                    )
                )
        finally:
            env.close()

        print(
            f"[EVAL {tag} | {track}] {len(target_rows)}/256 scenes ({len(all_vehicle_rows)} vehicles) "
            f"elapsed={perf_counter() - t0:.1f}s",
            flush=True,
        )

    assert len(target_rows) == 256 and len({r["map_id"] for r in target_rows}) == 256
    order = {m: idx for idx, m in enumerate(maps)}
    paired = sorted(zip(target_rows, target_events, scene_all_agents), key=lambda x: order[x[0]["map_id"]])
    target_rows, target_events, scene_all_agents = map(list, zip(*paired))
    outside_idx = [i for i, r in enumerate(target_rows) if r["start_goal_distance"] >= 2.0]
    assert len(outside_idx) == 224

    plan_summary = {}
    if plan_stats:
        arr = np.asarray(plan_stats)
        for j, k in enumerate(TELEMETRY):
            good = arr[np.isfinite(arr[:, j]), j]
            plan_summary[k] = float(good.mean()) if len(good) else None
        plan_summary["choices"] = int(len(arr))
        plan_summary["bootstrap_changed_actions"] = int(changed_actions)
        plan_summary["bootstrap_changed_action_rate"] = float(changed_actions / len(arr))
        plan_summary["bootstrap_changed_action_mean_l2"] = float(np.mean(changed_distances)) if changed_distances else None

    target_all_agg = aggregate_target(target_rows)
    target_out_agg = aggregate_target([target_rows[i] for i in outside_idx])
    disc_all = budget_statistics(target_events, limit)
    disc_out = budget_statistics([target_events[i] for i in outside_idx], limit)
    target_all_agg["cost_budget_violation_rate"] = disc_all["violation_rate"]
    target_out_agg["cost_budget_violation_rate"] = disc_out["violation_rate"]

    all_agents_agg = aggregate_all_agents(all_vehicle_rows)
    elapsed_s = perf_counter() - t0

    out_obj = {
        "timestamp": now_iso(),
        "tag": tag,
        "track": track,
        "checkpoint": str(checkpoint_path),
        "load_meta": load_meta,
        "precision": prec,
        "evaluation_seed": EVAL_SEED,
        "cost_limit": limit,
        "elapsed_seconds": elapsed_s,
        "all_agents": all_agents_agg,
        "target_all": target_all_agg,
        "target_outside": target_out_agg,
        "target_discounted_cost_all": disc_all,
        "target_discounted_cost_outside": disc_out,
        "planning": plan_summary,
        "numeric_failures": numeric_failures,
        "scene_all_agents": scene_all_agents,
        "scenarios": target_rows,
        "gpu_end": gpu_snapshot(),
    }
    atomic_write_json(output_json, out_obj)

    csv_path = output_json.with_suffix(".csv")
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(target_rows[0].keys()))
        w.writeheader()
        w.writerows(target_rows)

    if save_diag_trajs is not None and diag_trajectories is not None:
        atomic_torch_save(
            {
                "tag": tag,
                "track": track,
                "n_scenes": diag_scenes,
                "n_trajectories": len(diag_trajectories),
                "trajectories": diag_trajectories,
            },
            save_diag_trajs,
        )
        print(f"[EVAL {tag} | {track}] Saved {len(diag_trajectories)} diagnostic trajectories to {save_diag_trajs}", flush=True)

    print(
        f"[EVAL DONE {tag} | {track}] {elapsed_s:.1f}s | "
        f"AllAgents({all_agents_agg['n_vehicles']}): safe={all_agents_agg['n_safe_success']} ({all_agents_agg['safe_success_rate']*100:.2f}%), "
        f"reach={all_agents_agg['reached_rate']*100:.2f}%, col={all_agents_agg['collision_rate']*100:.2f}%, off={all_agents_agg['offroad_rate']*100:.2f}% | "
        f"Target(256/224): safe={target_all_agg['n_safe_success']}/256 ({target_all_agg['safe_success']*100:.2f}%) / "
        f"{target_out_agg['n_safe_success']}/224 ({target_out_agg['safe_success']*100:.2f}%), "
        f"viol256={disc_all['violation_rate']*100:.2f}%",
        flush=True,
    )
    del agent, bg_10m_agent, shared_ppo
    gc.collect()
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--track", choices=ALL_TRACKS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--save-diag-trajs", type=Path, default=None)
    p.add_argument("--diag-scenes", type=int, default=64)
    args = p.parse_args()
    evaluate_track(
        args.tag,
        args.checkpoint,
        args.track,
        args.output,
        save_diag_trajs=args.save_diag_trajs,
        diag_scenes=args.diag_scenes,
    )


if __name__ == "__main__":
    main()
