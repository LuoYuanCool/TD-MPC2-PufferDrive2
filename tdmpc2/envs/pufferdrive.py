import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from envs import _pufferdrive_sdc as native


def reward_parameters(cfg):
    mode = getattr(cfg, "drive_reward_mode", "native")
    if mode == "native":
        return None
    if mode != "ddr_v1":
        raise ValueError(f"Unknown driving reward {mode}")
    path = Path(getattr(cfg, "drive_reward_file", Path(__file__).with_name("ddr_v1.json")))
    return json.loads(path.read_text())


class ScenarioBatch:
    """Each slot controls the SDC in one native WOMD scenario."""

    observation_space = gym.spaces.Box(-np.inf, np.inf, (native.OBS_SIZE,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
    max_episode_steps = native.MAX_EPISODE_STEPS
    adapter_version = native.ADAPTER_VERSION

    def __init__(self, map_dir, num_maps, size, seed, workers=1, *, ddr_params=None):
        self.ddr_params = ddr_params
        self.reward_columns = tuple(native.DDR_COLUMNS) if ddr_params is not None else ()
        self.components = np.zeros((size, len(self.reward_columns)), np.float32) if self.reward_columns else None
        self.component_sums = np.zeros_like(self.components, dtype=np.float64) if self.reward_columns else None
        self.map_dir = Path(map_dir)
        self.num_maps = num_maps
        self.size = size
        self.workers = workers
        self.rng = np.random.default_rng(seed)
        self.handles = [None] * size
        self.maps = np.empty(size, dtype=np.int32)
        self.obs = np.zeros((size, *self.observation_space.shape), dtype=np.float32)
        self.reward = np.zeros(size, dtype=np.float32)
        self.terminated = np.zeros(size, dtype=bool)
        self.truncated = np.zeros(size, dtype=bool)
        self.event = np.zeros(size, dtype=np.uint8)
        self.executed_actions = np.zeros((size, 2), dtype=np.float32)
        self.all_selected = np.ones(size, dtype=bool)

    def reset_slot(self, index, map_id=None):
        if map_id is None:
            map_id = int(self.rng.integers(self.num_maps))
        if not 0 <= map_id < self.num_maps:
            raise ValueError(f"Map index {map_id} is outside [0, {self.num_maps})")
        path = str(self.map_dir / f"map_{map_id:03d}.bin")
        if self.ddr_params is None:
            self.handles[index] = native.open_scenario(path)
        else:
            self.handles[index] = native.open_scenario(path, self.ddr_params)
            self.component_sums[index] = 0
        self.maps[index] = map_id
        self.obs[index] = native.observation(self.handles[index])
        self.terminated[index] = self.truncated[index] = False
        self.event[index] = 0
        return self.obs[index]

    def reset(self, map_ids=None):
        if map_ids is not None and len(map_ids) != self.size:
            raise ValueError(f"Expected {self.size} map ids, received {len(map_ids)}")
        for i in range(self.size):
            self.reset_slot(i, None if map_ids is None else map_ids[i])
        return self.obs

    def step(self, actions, active=None, *, selected=None):
        active = self.size if active is None else active
        if not 1 <= active <= self.size:
            raise ValueError(f"Invalid active scenario count {active}")
        if torch.is_tensor(actions):
            actions = actions.detach().cpu().numpy()
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape not in ((active, 2), (self.size, 2)):
            raise ValueError(f"Expected one [acceleration, steering] pair per slot, got {actions.shape}")
        selected = self.all_selected[:active] if selected is None else np.ascontiguousarray(selected, dtype=bool)
        if selected.shape != (active,):
            raise ValueError(f"Expected a one-dimensional mask with {active} entries")
        if not np.isfinite(actions[:active][selected]).all():
            raise ValueError("SDC action contains NaN or infinity")
        np.clip(actions[:active], -1.0, 1.0, out=self.executed_actions[:active])
        args = (self.handles, self.executed_actions, self.obs, self.reward, self.terminated,
                self.truncated, active, self.workers, selected, self.event)
        if self.components is None:
            native.step_many(*args)
        else:
            native.step_many(*args, self.components)
            self.component_sums[:active] += self.components[:active]
        return self.obs[:active], self.reward[:active], self.terminated[:active], self.truncated[:active]

    def rand_act(self):
        return self.rng.uniform(-1, 1, (self.size, 2)).astype(np.float32)

    def metrics(self, index):
        result = native.metrics(self.handles[index])
        if self.component_sums is not None:
            result.update({f"ddr_{key}_sum": float(value) for key, value in
                           zip(self.reward_columns, self.component_sums[index])})
        return result

    def snapshot(self, index):
        return native.snapshot(self.handles[index])

    def render(self, index=0):
        native.render(self.handles[index])

    def close(self):
        self.handles.clear()


class PufferDriveSDC(gym.Env):
    """Single-scenario API for the official TD-MPC2 environment factory."""

    observation_space = ScenarioBatch.observation_space
    action_space = ScenarioBatch.action_space
    max_episode_steps = ScenarioBatch.max_episode_steps

    def __init__(self, cfg):
        self.batch = ScenarioBatch(cfg.drive_map_dir, cfg.drive_num_maps, 1, cfg.seed, ddr_params=reward_parameters(cfg))

    def reset(self):
        return self.batch.reset()[0].copy()

    def step(self, action):
        if action.shape != self.action_space.shape:
            raise ValueError(f"Expected a single [acceleration, steering] vector, got {action.shape}")
        obs, reward, terminated, truncated = self.batch.step(action[None])
        done = bool(terminated[0] or truncated[0])
        info = self.batch.metrics(0) if done else {"success": 0.0}
        info.update(terminated=bool(terminated[0]), truncated=bool(truncated[0]))
        return obs[0].copy(), float(reward[0]), done, info

    def rand_act(self):
        return self.batch.rand_act()[0]

    def close(self):
        self.batch.close()
