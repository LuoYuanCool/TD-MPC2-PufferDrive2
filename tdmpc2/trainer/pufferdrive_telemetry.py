"""Read-only exploration metrics for the WOMD SDC experiment."""

import numpy as np
import torch


GOAL_RADIUS = 2.0
ACTION_EDGES = np.linspace(-1, 1, 21)


def goal_is_learnable(row, horizon):
    return bool(row["success"] and row["start_goal_distance"] >= GOAL_RADIUS and row["episode_length"] >= horizon)


class ExplorationInterval:
    def __init__(self):
        self.transitions = []
        self.episodes = []

    def add_steps(self, actions, rewards, events, next_obs):
        self.transitions.append(np.column_stack((actions, rewards, events, np.abs(next_obs[:, 2]) * 100)))

    def collect(self, horizon):
        actions = np.concatenate(self.transitions)
        episodes = self.episodes
        finished = len(episodes)
        successful = sum(row["success"] for row in episodes)
        learnable = sum(goal_is_learnable(row, horizon) for row in episodes)
        stats = {
            "collected_steps": len(actions),
            "collected_positive_rewards": int((actions[:, 2] > 0).sum()),
            "collected_collision_steps": int((actions[:, 3] == 1).sum()),
            "collected_offroad_steps": int((actions[:, 3] == 2).sum()),
            "collected_speed_mps": actions[:, 4].mean().item(),
            "acceleration_histogram": np.histogram(actions[:, 0], bins=ACTION_EDGES)[0].tolist(),
            "steering_histogram": np.histogram(actions[:, 1], bins=ACTION_EDGES)[0].tolist(),
            "finished_episodes": finished,
            "successful_episodes": int(successful),
            "learnable_goal_episodes": learnable,
            "episode_success_rate": successful / finished if finished else None,
            "average_route_completion": float(np.mean([row["route_completion"] for row in episodes])) if finished else None,
        }
        self.transitions.clear()
        self.episodes.clear()
        return stats


def replay_statistics(buffer):
    if not buffer.episodes:
        return {}
    field = buffer._buffer._storage._storage
    population = min(buffer.total_rows, buffer.capacity)
    rewards = field["reward"][:population]
    events = field["event"][:population]
    length = torch.isfinite(rewards).sum()
    positive = (rewards > 0).sum()
    achieved = (field["terminated"][:population] == 1).sum()
    counts = torch.stack((length, positive, (events == 1).sum(), (events == 2).sum(), achieved)).tolist()
    transitions, positive, collisions, offroad, achieved = counts

    starts, choices = buffer.sampling_ranges()
    horizon = buffer.cfg.horizon
    endpoints = torch.as_tensor((starts + choices + horizon - 1) % buffer.capacity, device=rewards.device)
    successful = field["terminated"][endpoints] == 1
    learnable = successful & (field["initial_goal_distance"][endpoints] >= GOAL_RADIUS)
    clean = learnable & field["clean_goal"][endpoints]
    weights = torch.as_tensor(choices, device=rewards.device).reciprocal()
    success_count, learnable_count, clean_count = torch.stack((successful.sum(), learnable.sum(), clean.sum())).tolist()
    if len(endpoints):
        p_goal, p_learnable, p_clean = torch.stack([
            weights.masked_fill(~mask, 0).mean() for mask in (successful, learnable, clean)
        ]).tolist()
    else:
        p_goal = p_learnable = p_clean = 0.0
    eligible = len(endpoints)
    return {
        "replay_episodes": len(buffer.episodes),
        "replay_transitions": transitions,
        "replay_positive_rewards": positive,
        "replay_positive_fraction": positive / max(transitions, 1),
        "replay_collision_fraction": collisions / max(transitions, 1),
        "replay_offroad_fraction": offroad / max(transitions, 1),
        "replay_success_fraction": achieved / len(buffer.episodes),
        "replay_eligible_episodes": eligible,
        "replay_eligible_successes": success_count,
        "replay_eligible_learnable_goals": learnable_count,
        "replay_eligible_clean_goals": clean_count,
        "replay_eligible_success_fraction": success_count / max(eligible, 1),
        "replay_window_goal_probability": p_goal,
        "replay_window_learnable_goal_probability": p_learnable,
        "replay_window_clean_goal_probability": p_clean,
    }
