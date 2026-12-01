"""Replay the original Full SPOWL validation episodes and retain real transitions."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
RAW = OUT / "raw"
sys.path.insert(0, str(ROOT))
from spowl_agent import StructuredSPOWL, DenseBatch, configuration, initialize, layout_for_loading, read
from mixed_env import rng_copy
from offline_common import load

HORIZONS = (1, 3, 5)
CHECKPOINT = ROOT / "checkpoints/final.pt"


def model():
    initialize()
    torch._inductor.config.triton.cudagraphs = False
    cfg, safety = configuration()
    cfg.compile = False
    saved = load(CHECKPOINT)
    assert saved["step"] == saved["updates"] == 10_000_000 and saved["configuration"]["spowl"] == safety
    agent = StructuredSPOWL(cfg, layout_for_loading(saved["native_layout"]), safety)
    agent.load(saved)
    agent.model.eval().requires_grad_(False)
    return agent, saved["native_layout"]


def make_env(cfg, maps, network=None):
    return DenseBatch(cfg.drive_validation_dir, len(maps), cfg.drive_eval_seed, cfg.drive_workers,
                      map_ids=maps, network=network, evaluation=True)


def write_csv(name, rows):
    path = OUT / name
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


@torch.no_grad()
def collect():
    agent, _ = model()
    cfg = agent.cfg
    maps = read(ROOT / "configs/validation-map-ids.json")
    expected = {s["map_id"]: s for s in read(ROOT / "evaluations/full_spowl/step-10000000.json")["scenarios"]}
    assert len(set(maps)) == len(expected) == 256 and cfg.drive_eval_seed == 20261119
    network = None
    for offset in range(0, len(maps), cfg.drive_envs):
        path = RAW / f"validation-{offset:03d}.npz"
        if path.exists():
            continue
        group = maps[offset:offset + cfg.drive_envs]
        before = rng_copy()
        env = make_env(cfg, group, network)
        try:
            network = env.network
            after = rng_copy()
            shape = (env.size, env.max_steps)
            observations = np.zeros((env.size, env.max_steps + 1, env.width), np.float32)
            actions = np.zeros((*shape, 2), np.float32)
            reward = np.zeros(shape, np.float32)
            native = np.zeros_like(reward)
            event = np.zeros(shape, np.uint8)
            terminated = np.zeros(shape, bool)
            truncated = np.zeros_like(terminated)
            lengths = np.zeros(env.size, int)
            agent.plan_mean.zero_()
            observations[:, 0] = env.obs
            active = np.ones(env.size, bool)
            track_ids = [env.identity(i)["target_track_id"] for i in range(env.size)]
            scene_ids = [env.identity(i)["scenario_id"] for i in range(env.size)]
            starts = [float(env.layouts[i].initial_distance) for i in range(env.size)]
            for i, mid in enumerate(group):
                old = expected[mid]
                assert (scene_ids[i], track_ids[i]) == (old["scenario_id"], old["target_track_id"])
            for tick in range(env.max_steps):
                torch.manual_seed(cfg.drive_eval_seed + offset * 1000 + tick)
                action, mean, _, bad, _ = agent.step_actions(env.obs, lengths == 0, evaluation=True)
                if bad[active].any():
                    raise ValueError(f"Nonfinite official planner action at {offset}/{tick}")
                agent.plan_mean.copy_(mean)
                obs, ret, term, trunc = env.step(action, active)
                actions[active, tick] = action[active]
                observations[active, tick + 1] = obs[active]
                reward[active, tick] = ret[active]
                native[active, tick] = env.stats["reward"][active]
                event[active, tick] = env.stats["event"][active]
                terminated[active, tick] = term[active]
                truncated[active, tick] = trunc[active]
                lengths += active
                active &= ~(term | trunc)
                if not active.any():
                    break
            assert not active.any() and lengths.min() >= 1
            mismatches = sum(
                (int(lengths[i]), bool(terminated[i].any()), bool((event[i] == 1).any()),
                 bool((event[i] == 2).any())) !=
                (expected[mid]["episode_length"], expected[mid]["success"],
                 expected[mid]["collision_rate"], expected[mid]["offroad_rate"])
                for i, mid in enumerate(group))
            with path.with_suffix(".tmp").open("wb") as file:
                np.savez_compressed(file, obs=observations, action=actions, reward=reward, native=native,
                                    event=event, term=terminated, trunc=truncated, length=lengths,
                                    map_id=group, track_id=track_ids, scenario_id=scene_ids, start=starts,
                                    rng_before=np.frombuffer(before, np.uint8),
                                    rng_after=np.frombuffer(after, np.uint8), historical_mismatches=mismatches)
            path.with_suffix(".tmp").replace(path)
            print(f"Validation {offset + len(group)}/256, {lengths.sum()} transitions, "
                  f"{mismatches} historical outcome differences", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    collect()
