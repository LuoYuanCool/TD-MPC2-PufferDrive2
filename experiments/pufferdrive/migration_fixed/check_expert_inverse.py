#!/usr/bin/env python3
"""Check whether WOMD routes can be replayed by feasible Classic controls."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from tensordict import TensorDict
import torch

from analyze_online import read_tracks
from envs.pufferdrive import ScenarioBatch
from trainer.pufferdrive_telemetry import GOAL_RADIUS


DT = .1
STEERING = np.linspace(-1, 1, 129)
TAN_STEERING = np.tan(STEERING)
BETA = np.tanh(.5 * TAN_STEERING)
POSITION_SCALE, HEADING_SCALE, SPEED_SCALE = .2, .10, 1.5


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def signed_speed(velocity, heading):
    direction = np.array([np.cos(heading), np.sin(heading)])
    return float(np.copysign(np.linalg.norm(velocity), np.dot(velocity, direction)))


def classic_action(position, heading, speed, length, reference_pos, reference_heading, reference_speed):
    # At fixed steering, each Classic next-state component is linear in the next signed speed.
    dx = DT * np.cos(heading + BETA)
    dy = DT * np.sin(heading + BETA)
    yaw = DT * np.cos(BETA) * TAN_STEERING / length
    design = np.column_stack((dx / POSITION_SCALE, dy / POSITION_SCALE, yaw / HEADING_SCALE,
                              np.full(len(STEERING), 1 / SPEED_SCALE)))
    delta = (reference_pos - position) / POSITION_SCALE
    target = np.array([*delta, wrap(reference_heading - heading) / HEADING_SCALE, reference_speed / SPEED_SCALE])
    requested_speed = (design @ target) / np.einsum("ij,ij->i", design, design)
    speed_next = np.clip(requested_speed, max(-100, speed - 4 * DT), min(100, speed + 4 * DT))
    error = np.square(design * speed_next[:, None] - target).sum(axis=1)
    order = np.lexsort((np.abs(STEERING), error))
    selected = order[0]
    acceleration = np.clip((speed_next[selected] - speed) / (4 * DT), -1, 1)
    return np.array([acceleration, STEERING[selected]], dtype=np.float32)


def evaluate_track(batch, map_id, pack=None):
    _, sdc, tracks = read_tracks(batch.map_dir / f"map_{map_id:03d}.bin")
    track = tracks[sdc]
    invalid = np.flatnonzero(~track["valid"].astype(bool))
    valid_length = int(invalid[0]) if len(invalid) else len(track["valid"])
    positions = np.stack((track["x"], track["y"]), axis=-1)[:valid_length]
    goal_distances = np.linalg.norm(positions - track["goal"][:2], axis=-1)
    if valid_length < 4:
        return dict(map_id=map_id, status="short_or_invalid_sdc")
    if goal_distances[0] < GOAL_RADIUS:
        return dict(map_id=map_id, status="starts_inside_goal")
    if not (goal_distances < GOAL_RADIUS).any():
        return dict(map_id=map_id, status="no_goal_on_continuous_logged_route")
    if (np.linalg.norm(np.diff(positions, axis=0), axis=-1) > 10).any():
        return dict(map_id=map_id, status="logged_position_jump")

    velocities = np.stack((track["vx"], track["vy"]), axis=-1)[:valid_length]
    headings = track["heading"][:valid_length]
    reference_vs = np.array([signed_speed(v, h) for v, h in zip(velocities, headings)])
    raw_speed = (np.abs(np.diff(reference_vs) / (4 * DT)) > 1.01).mean()
    batch.reset_slot(0, map_id)
    snapshot = batch.snapshot(0)
    if pack is not None:
        states = [batch.obs[0].copy()]
        rewards = [np.nan]
        terminations = [np.nan]
        truncations = [False]
        events = [0]
    total_reward = 0.0
    position_errors, heading_errors, speed_errors, actions = [], [], [], []
    for tick in range(1, valid_length):
        ego = snapshot["actors"][0]
        actual_pos = np.add(ego["position"], snapshot["world_mean"])
        speed = signed_speed(ego["velocity"], ego["heading"])
        action = classic_action(actual_pos, ego["heading"], speed, track["dimensions"][1],
                                positions[tick], headings[tick], reference_vs[tick])
        _, reward, terminated, truncated = batch.step(action[None])
        total_reward += float(reward[0])
        snapshot = batch.snapshot(0)
        ego = snapshot["actors"][0]
        actual_pos = np.add(ego["position"], snapshot["world_mean"])
        position_errors.append(float(np.linalg.norm(actual_pos - positions[tick])))
        heading_errors.append(abs(float(wrap(ego["heading"] - headings[tick]))))
        actions.append(batch.executed_actions[0].copy())
        if pack is not None:
            states.append(batch.obs[0].copy())
            rewards.append(reward[0])
            terminations.append(float(terminated[0]))
            truncations.append(truncated[0])
            events.append(batch.event[0])
        if terminated[0] or truncated[0]:
            break
        speed_errors.append(abs(signed_speed(ego["velocity"], ego["heading"]) - reference_vs[tick]))
    result = batch.metrics(0)
    max_pos, max_yaw, max_speed = max(position_errors), max(heading_errors), max(speed_errors, default=0)
    action_array = np.stack(actions)
    if not result["success"]:
        status = "no_native_goal"
    elif result["collision_rate"] or result["offroad_rate"]:
        status = "native_collision_or_offroad"
    elif tick < 3:
        status = "short_native_episode"
    elif max_pos > 1.2 or max_yaw > .20 or max_speed > 2:
        status = "tracking_error"
    else:
        status = "usable"
        if pack is not None:
            length = tick + 1
            keys = dict(obs=torch.as_tensor(np.stack(states)),
                        action=torch.as_tensor(np.stack([np.full(2, np.nan, dtype=np.float32), *actions])),
                        reward=torch.tensor(rewards, dtype=torch.float32),
                        terminated=torch.tensor(terminations, dtype=torch.float32),
                        truncated=torch.tensor(truncations, dtype=torch.bool),
                        event=torch.tensor(events, dtype=torch.uint8),
                        initial_goal_distance=torch.full((length,), result["start_goal_distance"], dtype=torch.float32),
                        clean_goal=torch.ones(length, dtype=torch.bool))
            row = dict(**result, map_id=map_id, episode_length=tick, episode_reward=total_reward,
                       terminated=bool(terminated[0]), truncated=bool(truncated[0]))
            pack.append((row, TensorDict(keys, batch_size=(length,))))
    return dict(map_id=map_id, status=status, scenario_id=result["scenario_id"], decisions=tick,
                initial_goal_distance=result["start_goal_distance"], native_reward=total_reward,
                native_goal=bool(result["success"]), native_collision=bool(result["collision_rate"]),
                native_offroad=bool(result["offroad_rate"]), native_truncated=bool(truncated[0]),
                max_position_error_m=max_pos, max_heading_error_rad=max_yaw, max_speed_error_mps=max_speed,
                position_rmse_m=float(np.sqrt(np.mean(np.square(position_errors)))),
                reference_out_of_range_acceleration_fraction=float(raw_speed),
                acceleration_saturation_fraction=float((np.abs(action_array[:, 0]) >= .99).mean()),
                steering_saturation_fraction=float((np.abs(action_array[:, 1]) >= .99).mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=256)
    parser.add_argument("--replay-dir", type=Path, help="Export usable native transitions as TD-MPC2 TensorDict episodes")
    args = parser.parse_args()
    rng = np.random.default_rng(282)
    ids = rng.choice(10000, args.sample, replace=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shards, rows = [], []
    pack = None
    if args.replay_dir is not None:
        args.replay_dir.mkdir(parents=True, exist_ok=True)
        if (args.replay_dir / "manifest.json").exists():
            raise FileExistsError(f"An expert replay pack already exists at {args.replay_dir}")
        pack = []
    batch = ScenarioBatch(args.maps, 10000, 1, seed=282)
    try:
        for index, map_id in enumerate(ids, 1):
            rows.append(evaluate_track(batch, int(map_id), pack))
            if pack and (len(pack) >= 256 or index == len(ids)):
                name = f"episodes-{len(shards):03d}.pt"
                torch.save(pack, args.replay_dir / name)
                shards.append(name)
                pack.clear()
    finally:
        batch.close()
    usable = [row for row in rows if row["status"] == "usable"]
    result = dict(training_maps=len(rows), selection_seed=282, usable=len(usable),
                  usable_decisions=sum(row["decisions"] for row in usable),
                  status_counts=dict(Counter(row["status"] for row in rows)),
                  acceptance=dict(position_error_m=1.2, heading_error_rad=.20, speed_error_mps=2,
                                  native_goal=True, native_collision=False, native_offroad=False),
                  scenes=rows)
    if args.replay_dir is not None:
        manifest = dict(train_map_dir=str(args.maps.resolve()), horizon=3, shards=shards,
                        episodes=len(usable), transitions=result["usable_decisions"],
                        drive_adapter_version=ScenarioBatch.adapter_version)
        path = args.replay_dir / "manifest.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(path)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({key: value for key, value in result.items() if key != "scenes"})


if __name__ == "__main__":
    main()
