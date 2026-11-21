#!/usr/bin/env python3
"""Extract exploration evidence from a saved TD-MPC2 experiment."""

import argparse
from collections import Counter
from functools import cache
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "migration_audit"))
sys.path.insert(0, str(HERE.parents[2] / "tdmpc2"))

from check_womd import read_tracks
from common import math as tdmath
from common.world_model import WorldModel
from trainer.pufferdrive_telemetry import GOAL_RADIUS, goal_is_learnable


DRIVING_DISTANCE = 15.0


def read_jsonl(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


@cache
def initial_distance(map_dir, map_id):
    _, sdc, tracks = read_tracks(map_dir / f"map_{map_id:03d}.bin")
    track = tracks[sdc]
    return float(np.hypot(track["x"][0] - track["goal"][0], track["y"][0] - track["goal"][1]))


def read_episodes(output, label, scenes, limit=None):
    rows = read_jsonl(output / "logs" / f"{label}-episodes.jsonl")
    by_episode = {int(row.get("replay_episode", index)): row for index, row in enumerate(rows)}
    if limit is not None:
        by_episode = {key: row for key, row in by_episode.items() if key < limit}
        if len(by_episode) != limit:
            raise ValueError("The completed-episode log is missing replay episode IDs")
    for row in by_episode.values():
        if "start_goal_distance" not in row:
            row["start_goal_distance"] = initial_distance(scenes, row["map_id"])
    return [by_episode[key] for key in sorted(by_episode)]


def episode_totals(rows, horizon):
    count = len(rows)
    success = [r for r in rows if r["success"]]
    learnable = [r for r in success if goal_is_learnable(r, horizon)]
    clean = [r for r in learnable if not (r["collision_rate"] or r["offroad_rate"])]
    clean_all = [r for r in rows if not (r["collision_rate"] or r["offroad_rate"])]
    transitions = sum(r["episode_length"] for r in rows)
    return {
        "episodes": count,
        "episode_steps": transitions,
        "successes": len(success),
        "success_rate": len(success) / max(count, 1),
        "starts_inside_goal_successes": sum(r["start_goal_distance"] < GOAL_RADIUS for r in success),
        "one_step_successes": sum(r["episode_length"] == 1 for r in success),
        "positive_rewards": sum(r["reward_goal_total"] > 0 for r in rows),
        "learnable_goals": len(learnable),
        "clean_learnable_goals": len(clean),
        "clean_learnable_goal_maps": len({r["map_id"] for r in clean}),
        "clean_goals_from_15m": sum(r["start_goal_distance"] >= DRIVING_DISTANCE for r in clean),
        "collision_episodes": sum(bool(r["collision_rate"]) for r in rows),
        "offroad_episodes": sum(bool(r["offroad_rate"]) for r in rows),
        "collision_steps": int(sum(r["collision_steps"] for r in rows)),
        "offroad_steps": int(sum(r["offroad_steps"] for r in rows)),
        "mean_episode_speed": float(np.mean([r["average_speed"] for r in rows])) if count else None,
        "mean_route_completion": float(np.mean([r["route_completion"] for r in rows])) if count else None,
        "clean_episode_fraction": len(clean_all) / max(count, 1),
        "start_distance_histogram_of_successes": dict(Counter(
            "under_2m" if r["start_goal_distance"] < 2 else "2_to_5m" if r["start_goal_distance"] < 5 else
            "5_to_15m" if r["start_goal_distance"] < 15 else "15m_or_more" for r in success
        )),
    }


def replay_window_stats(rows, horizon, capacity):
    counts = np.array([r["episode_length"] + 1 for r in rows], dtype=np.int64)
    ends = counts.cumsum()
    if not len(ends):
        return dict(eligible_episodes=0, eligible_successes=0, eligible_learnable_goals=0,
                    eligible_clean_goals=0, eligible_clean_goals_from_15m=0, window_learnable_goal_probability=0,
                    window_clean_goal_probability=0, window_clean_goal_from_15m_probability=0)
    starts = np.maximum(ends - counts, ends[-1] - capacity)
    choices = ends - starts - horizon
    eligible = choices > 0
    successful = np.array([bool(r["success"]) for r in rows], dtype=bool) & eligible
    learnable = np.array([goal_is_learnable(r, horizon) for r in rows], dtype=bool) & eligible
    clean = learnable & np.array([not (r["collision_rate"] or r["offroad_rate"]) for r in rows], dtype=bool)
    clean_driving = clean & np.array([r["start_goal_distance"] >= DRIVING_DISTANCE for r in rows], dtype=bool)
    eligible_count = int(eligible.sum())
    return dict(eligible_episodes=eligible_count, eligible_successes=int(successful.sum()),
                eligible_learnable_goals=int(learnable.sum()), eligible_clean_goals=int(clean.sum()),
                eligible_clean_goals_from_15m=int(clean_driving.sum()),
                window_learnable_goal_probability=float((1 / choices[learnable]).sum()) / max(eligible_count, 1),
                window_clean_goal_probability=float((1 / choices[clean]).sum()) / max(eligible_count, 1),
                window_clean_goal_from_15m_probability=float((1 / choices[clean_driving]).sum()) / max(eligible_count, 1))


def action_distribution(x):
    if not len(x):
        return {"count": 0}
    return {
        "count": len(x),
        "mean": x.mean().item(),
        "std": x.std().item(),
        "quantiles_05_25_50_75_95": np.quantile(x, [.05, .25, .5, .75, .95]).tolist(),
        "saturated_fraction": (np.abs(x) >= .99).mean().item(),
        "near_zero_fraction": (np.abs(x) < .05).mean().item(),
    }


def grouped_rewards(rewards, groups):
    output = {}
    for group, mask in groups.items():
        data = rewards[mask]
        if len(data):
            output[group] = dict(count=len(data), mean=data.mean().item(), positive_count=int((data > 0).sum()),
                                 negative_event_count=int((data <= -.49).sum()),
                                 quantiles_05_50_95=np.quantile(data, [.05, .5, .95]).tolist())
    return output


def model_predictions(cfg, checkpoint, obs, actions, rewards, subsets):
    device = torch.device("cpu")
    cfg = SimpleNamespace(**cfg)
    agent = WorldModel(cfg).to(device).eval()
    agent.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"])
    rng = np.random.default_rng(25)
    results = {}
    with torch.inference_mode():
        for name, mask in subsets.items():
            indices = np.flatnonzero(mask)
            if len(indices) > 1024:
                indices = rng.choice(indices, size=1024, replace=False)
            if not len(indices):
                results[name] = {"count": 0}
                continue
            a = torch.from_numpy(actions[indices]).to(device)
            z = agent.encode(torch.from_numpy(obs[indices]).to(device), None)
            reward = tdmath.two_hot_inv(agent.reward(z, a, None), cfg).flatten()
            q_values = tdmath.two_hot_inv(agent.Q(z, a, None, return_type="all"), cfg).squeeze(-1)
            results[name] = dict(count=len(indices), actual_reward=float(rewards[indices].mean()),
                                 predicted_reward=float(reward.mean()),
                                 positive_prediction_fraction=float((reward > 0).float().mean()),
                                 mean_online_q=float(q_values.mean()),
                                 mean_absolute_reward_error=float((reward.cpu() - torch.from_numpy(rewards[indices])).abs().mean()))
    return results


def analyze(output, seed, *, assess_model=True):
    label = f"tdmpc2-seed-{seed}"
    config = json.loads((output / "configs" / f"{label}.json").read_text())
    checkpoint_dir = output / "checkpoints" / label
    resume = torch.load(checkpoint_dir / "resume.pt", mmap=True, weights_only=False, map_location="cpu")
    cfg = SimpleNamespace(**config)
    rows = read_episodes(output, label, Path(cfg.drive_map_dir), limit=resume["episodes"])
    fields = resume["buffer"]["_storage"]["_storage"]
    capacity = len(fields["reward"])
    first = max(0, resume["total_replay_rows"] - capacity)
    serial = np.arange(first, resume["total_replay_rows"])
    physical = serial % capacity
    stored_rewards = fields["reward"].numpy()[physical]
    ids = fields["episode"].numpy()[physical]
    finished_at = np.array([row["env_steps"] for row in rows])
    start = np.array([row["start_goal_distance"] for row in rows])
    observed = np.isfinite(stored_rewards)
    have_previous = (serial > first) & np.r_[False, ids[1:] == ids[:-1]]
    valid = observed & have_previous
    action = fields["action"].numpy()[physical][valid]
    reward = stored_rewards[valid]
    transition_ids = ids[valid]
    predecessor = (physical[valid] - 1) % capacity
    state_column = fields["obs"].numpy()
    state_speed = np.abs(state_column[predecessor, 2]) * 100
    state_distance = np.linalg.norm(state_column[predecessor, :2], axis=1) * 200
    learnable = np.array([goal_is_learnable(r, cfg.horizon) for r in rows], dtype=bool)
    groups = {
        "speed_under_2_mps": state_speed < 2,
        "speed_2_to_5_mps": (state_speed >= 2) & (state_speed < 5),
        "speed_5_to_10_mps": (state_speed >= 5) & (state_speed < 10),
        "speed_10_mps_or_more": state_speed >= 10,
        "goal_within_2m": state_distance < GOAL_RADIUS,
        "goal_2_to_10m": (state_distance >= GOAL_RADIUS) & (state_distance < 10),
        "goal_10m_or_more": state_distance >= 10,
        "braking": action[:, 0] < -.25,
        "acceleration_near_zero": np.abs(action[:, 0]) <= .25,
        "accelerating": action[:, 0] > .25,
        "steering_near_zero": np.abs(action[:, 1]) <= .1,
        "turning": np.abs(action[:, 1]) > .1,
        "hard_turn_at_5_mps_or_more": (state_speed >= 5) & (np.abs(action[:, 1]) >= .5),
    }
    replay_stats = replay_window_stats(rows, cfg.horizon, capacity)
    retained = dict(transitions=int(observed.sum()), positive_rewards=int((stored_rewards > 0).sum()),
                    penalized_transitions=int((stored_rewards <= -.49).sum()), storage_rows=len(physical),
                    episodes_represented=int(np.unique(ids).size), **replay_stats)
    if "event" in fields:
        events = fields["event"].numpy()[physical][observed]
        retained.update(collision_steps=int((events == 1).sum()), offroad_steps=int((events == 2).sum()))
    steps = resume["step"]
    stage_edges = ([0, 1000, 25000, 50000, 75000, steps] if steps <= 100000 else
                   [0, 1000, 100000, 500000, 1_000_000, 2_500_000, 5_000_000, 7_500_000, steps])
    stage_edges = sorted(set(n for n in stage_edges if n <= steps))
    stage_rows = []
    for lower, upper in zip(stage_edges, stage_edges[1:]):
        mask = (finished_at > lower) & (finished_at <= upper)
        sample = mask[transition_ids]
        stage_rows.append(dict(after_step=lower, through_step=upper, **episode_totals([row for row, take in zip(rows, mask) if take], cfg.horizon),
                               acceleration=action_distribution(action[sample, 0]),
                               steering=action_distribution(action[sample, 1]),
                               replay_at_stage_end=replay_window_stats(rows[:int((finished_at <= upper).sum())], cfg.horizon, capacity)))
    online = [row for row in rows if row.get("experience_source") != "womd_expert"]
    expert_episodes = len(rows) - len(online)
    retained["expert_transitions"] = int((observed & (ids < expert_episodes)).sum())
    online_rows = np.cumsum([row["episode_length"] + 1 for row in online])
    evicted = next((row["env_steps"] for row, crossed in zip(online, online_rows >= capacity) if crossed), None) if expert_episodes else None
    result = dict(env_steps=steps, seed=seed, completed_training=episode_totals(online, cfg.horizon),
                  initial_expert_episodes=expert_episodes, expert_replay_evicted_at=evicted, replay=retained,
                  stages_by_episode_completion=stage_rows, rewards_by_state_and_action=grouped_rewards(reward, groups),
                  replay_actions=dict(acceleration=action_distribution(action[:, 0]), steering=action_distribution(action[:, 1])))
    if assess_model:
        final = checkpoint_dir / ("final.pt" if steps == cfg.steps else f"step-{steps:08d}.pt")
        labels = {
            "positive_trivial": (reward > 0) & (start[transition_ids] < GOAL_RADIUS),
            "positive_learnable": (reward > 0) & learnable[transition_ids],
            "collision_or_offroad_penalty": reward <= -.49,
            "smooth_step_without_goal_or_penalty": (reward > -.49) & (reward <= 0),
        }
        selection = np.zeros(len(action), dtype=bool)
        rng = np.random.default_rng(34)
        for mask in labels.values():
            indices = np.flatnonzero(mask)
            selection[rng.choice(indices, min(len(indices), 1024), replace=False)] = True
        result["model_on_replay"] = model_predictions(
            config, final, state_column[predecessor[selection]], action[selection], reward[selection],
            {name: mask[selection] for name, mask in labels.items()}
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()
    result = analyze(args.source, args.seed, assess_model=not args.skip_model)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
