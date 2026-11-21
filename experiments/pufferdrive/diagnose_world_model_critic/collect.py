"""Run each saved checkpoint on the original fixed validation set in original order."""

import argparse
import numpy as np
import torch
from pathlib import Path
from diagnostic_common import MODELS, RAW, ScenarioBatch, config, get_agent, ids, native, read, write
from check_womd import read_tracks


def visibility(obs, snapshot, types):
    ego, *others = snapshot["actors"]
    valid = [a for a in others if a["valid"]]
    if not valid:
        return np.zeros(7, dtype=np.int16)
    delta = np.asarray([a["position"] for a in valid]) - ego["position"]
    distance = np.linalg.norm(delta, axis=1)
    vehicles = np.array([types[a["index"]] == 1 for a in valid])
    rows = obs[native.EGO_FEATURES : native.EGO_FEATURES + native.PARTNER_ROWS * native.PARTNER_FEATURES]
    rows = rows.reshape(native.PARTNER_ROWS, native.PARTNER_FEATURES)
    rows = rows[np.any(rows != 0, axis=1)]
    h = ego["heading"]
    local = delta @ np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
    visible = np.zeros(len(delta), bool)
    in_range = distance <= 50.00001
    if len(rows) and in_range.any():
        error2 = ((local[in_range, None] - 50 * rows[None, :, :2]) ** 2).sum(-1)
        visible[in_range] = error2.min(1) < 0.01**2
    near = vehicles & (distance <= 10)
    close = vehicles & (distance <= 5)
    return np.array(
        [
            in_range.sum(),
            len(rows),
            near.sum(),
            (near & ~visible).sum(),
            close.sum(),
            (close & ~visible).sum(),
            ((distance <= 10) & ~visible).sum(),
        ],
        np.int16,
    )


@torch.inference_mode()
def collect(model):
    cfg = config(model)
    map_ids = ids(model)
    base = RAW / model
    base.mkdir(parents=True, exist_ok=True)
    size = cfg.drive_envs
    if (base / "episodes.json").exists():
        stored = read(base / "episodes.json")
        if {int(mid) for mid in stored} == set(map_ids) and all(
            (base / f"trajectories-{offset:03d}.npz").is_file() for offset in range(0, len(map_ids), size)
        ):
            print(f"{model}: reusing completed 256-scene validation trajectories", flush=True)
            return
    agent = get_agent(model)
    batch = ScenarioBatch(
        cfg.drive_validation_dir, cfg.drive_num_maps, size, cfg.drive_eval_seed, cfg.drive_workers
    )
    torch.manual_seed(cfg.drive_eval_seed)
    prev = torch.zeros_like(agent.plan_mean)
    meta = {}
    for offset in range(0, len(map_ids), size):
        group = map_ids[offset : offset + size]
        batch.reset(group)
        types = [read_tracks(Path(cfg.drive_validation_dir) / f"map_{m:03d}.bin")[2]["type"] for m in group]
        selected = np.ones(size, bool)
        first = selected.copy()
        if offset == 0:
            agent.act_batch(batch.obs, first, True, prev)
        length = batch.max_episode_steps
        obs = np.zeros((size, length + 1, native.OBS_SIZE), np.float32)
        actions = np.zeros((size, length, 2), np.float32)
        rewards = np.zeros((size, length), np.float32)
        events = np.zeros((size, length), np.uint8)
        visible = np.zeros((size, length, 7), np.int16)
        obs[:, 0] = batch.obs
        for t in range(length):
            action = agent.act_batch(batch.obs, first, True, prev)
            first[:] = False
            for i in np.flatnonzero(selected):
                visible[i, t] = visibility(batch.obs[i], batch.snapshot(i), types[i])
            new_obs, reward, term, trunc = batch.step(action, selected=selected)
            obs[:, t + 1] = new_obs
            actions[:, t] = action
            rewards[:, t] = reward
            events[:, t] = batch.event
            for i in np.flatnonzero(term | trunc):
                meta[str(group[i])] = dict(
                    **batch.metrics(i),
                    length=t + 1,
                    truncated=bool(trunc[i]),
                    terminated=bool(term[i]),
                    total_reward=float(rewards[i, : t + 1].sum(dtype=float)),
                )
            selected &= ~(term | trunc)
            if not selected.any():
                break
        assert not selected.any()
        np.savez_compressed(
            base / f"trajectories-{offset:03d}.npz",
            ids=group,
            obs=obs,
            actions=actions,
            rewards=rewards,
            events=events,
            visible=visible,
        )
        print(f"{model} fixed validation {offset + size}/256", flush=True)
    write(base / "episodes.json", meta)
    batch.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", default=MODELS, choices=MODELS)
    for model in parser.parse_args().models:
        collect(model)
