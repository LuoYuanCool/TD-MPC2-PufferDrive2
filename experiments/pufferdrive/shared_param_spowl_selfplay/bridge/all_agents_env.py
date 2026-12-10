"""Per-agent multiagent DDR-v1 C bridge wrapper supporting both shared self-play and 2B-PPO background."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common_sp import BRIDGE_DIR, PROJECT_ROOT, add_readonly_sys_paths, ensure_cache_env

ensure_cache_env()
add_readonly_sys_paths()

from pufferlib.ocean.drive import drive
from mixed_env import (
    ARRAYS,
    CAP,
    NATIVE_CONFIG,
    PTR,
    PUFFER,
    Layout,
    frozen_policy,
    selected_map,
)
from snapshots import native_copy, rng_copy
from offline_common import read

DDR_PARAMS_PATH = PROJECT_ROOT / "tdmpc2/envs/ddr_v1.json"
DDR_HEADER_PATH = DDR_PARAMS_PATH.with_name("pufferdrive_ddr_v1.h")


class TripStepAll(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in "event reached time_limit terminal truncated captured".split()] + [
        (k, ct.c_float) for k in "speed distance reward native_log_return".split()
    ]


@lru_cache(maxsize=1)
def bridge_all():
    build = BRIDGE_DIR / "build"
    build.mkdir(parents=True, exist_ok=True)
    dest = build / "ddr_bridge_all.so"
    src = PUFFER / "pufferlib/ocean/drive"
    inputs = (
        src / "drive.h",
        BRIDGE_DIR / "native_hooks_all.h",
        BRIDGE_DIR / "ddr_hook_all.h",
        BRIDGE_DIR / "ddr_bridge_all.c",
        DDR_HEADER_PATH,
        Path(__file__),
    )
    if not dest.exists() or dest.stat().st_mtime < max(f.stat().st_mtime for f in inputs):
        text = (src / "drive.h").read_text()
        replacements = [
            (
                "void c_step(Drive *env) {",
                '#include "native_hooks_all.h"\n#include "ddr_hook_all.h"\nvoid c_step(Drive *env) {',
            ),
            (
                "        if (within_distance && within_speed && !env->entities[agent_idx].current_goal_reached) {",
                "        measure_ddr_all(env,i,agent_idx,distance_to_goal,"
                "within_distance && within_speed && !env->entities[agent_idx].current_goal_reached);\n"
                "        if (within_distance && within_speed && !env->entities[agent_idx].current_goal_reached) {",
            ),
            (
                "env->logs[i].lane_alignment_rate = lane_aligned;\n    }\n",
                "env->logs[i].lane_alignment_rate = lane_aligned;\n    }\n    record_all_agents(env);\n",
            ),
            (
                "        add_log(env);\n        c_reset(env);",
                "        save_all_observations(env);\n        add_log(env);\n        c_reset(env);",
            ),
        ]
        for old, new in replacements:
            if text.count(old) != 1:
                raise RuntimeError(f"Cannot uniquely place per-agent hook for: {old!r}")
            text = text.replace(old, new)
        (build / "drive_observed_all.h").write_text(text)

        ray = PUFFER / "raylib-5.5_linux_amd64"
        tmp = dest.with_suffix(".tmp")
        cmd = [
            "gcc", "-O2", "-flto", "-fPIC", "-fwrapv", "-DNDEBUG", "-shared", "-fopenmp",
            "-fvisibility=hidden", "-ffunction-sections", "-fdata-sections",
            "-Wl,--gc-sections", "-Wl,-Bsymbolic-functions",
            "-Wno-unused-result", "-Wno-implicit-function-declaration",
        ]
        for inc in (build, BRIDGE_DIR, DDR_HEADER_PATH.parent, src, ray / "include", sysconfig.get_path("include")):
            cmd += ["-I", str(inc)]
        subprocess.run(
            cmd + [str(BRIDGE_DIR / "ddr_bridge_all.c"), str(ray / "lib/libraylib.a"), "-lm", "-o", str(tmp)],
            check=True,
        )
        tmp.replace(dest)

    lib = ct.CDLL(str(dest))
    lib.controllable_count.argtypes = [ct.c_char_p] + [ct.c_int] * 4
    lib.controllable_count.restype = ct.c_int
    lib.target_layout.argtypes = [PTR, ct.POINTER(Layout)]
    lib.target_layout.restype = ct.c_int
    lib.agent_slot_info.argtypes = [PTR, ct.c_int, PTR, PTR, PTR, PTR]
    lib.agent_slot_info.restype = ct.c_int
    lib.reward_life_size.argtypes = []
    lib.reward_life_size.restype = ct.c_int
    lib.reward_params_size.argtypes = []
    lib.reward_params_size.restype = ct.c_int
    lib.reward_columns.argtypes = []
    lib.reward_columns.restype = ct.c_int
    lib.reward_column.argtypes = [ct.c_int]
    lib.reward_column.restype = ct.c_char_p
    lib.step_ddr_all.argtypes = [
        ct.POINTER(PTR), ct.c_int, ct.c_int,
        PTR, PTR, ct.c_int,
        PTR, ct.POINTER(TripStepAll), ct.c_int,
        PTR, PTR, PTR, PTR,
    ]
    lib.step_ddr_all.restype = None

    configure = ct.PyDLL(str(dest)).configure_ddr
    configure.argtypes = [ct.py_object, PTR]
    configure.restype = ct.c_int
    params = ct.create_string_buffer(lib.reward_params_size())
    mapping = read(DDR_PARAMS_PATH)
    if configure(mapping, ct.byref(params)) != 0:
        raise ValueError("DDR-v1 parameter loader rejected mapping")
    cols = tuple(lib.reward_column(i).decode() for i in range(lib.reward_columns()))
    return lib, params, cols


@lru_cache(maxsize=21000)
def active_count_all(map_dir: str, map_id: int) -> int:
    lib, _, _ = bridge_all()
    path = Path(map_dir) / f"map_{map_id:03d}.bin"
    n = lib.controllable_count(os.fsencode(path), CAP, 1, 0, NATIVE_CONFIG["env"]["init_steps"])
    if n < 0:
        raise FileNotFoundError(path)
    return n


class AllAgentsDenseBatch:
    """Multi-agent native Drive batch computing DDR-v1 & pre-respawn observations for ALL active slots."""

    def __init__(
        self,
        map_dir: str | Path,
        size: int,
        seed: int,
        threads: int,
        *,
        map_ids=None,
        load_ppo_background: bool = False,
        ppo_network=None,
        evaluation: bool = False,
    ):
        self.map_dir = str(map_dir)
        self.size = int(size)
        self.seed = int(seed)
        self.threads = int(threads)
        self.evaluation = bool(evaluation)
        self.cap = CAP
        self.cfg = dict(NATIVE_CONFIG["env"], map_dir=self.map_dir)
        if (
            self.cfg["control_mode"] != "control_agents"
            or self.cfg["action_type"] != "continuous"
            or self.cfg["dynamics_model"] != "classic"
            or self.cfg["goal_behavior"] != 0
        ):
            raise ValueError("Unexpected native environment configuration")
        if evaluation:
            self.cfg["termination_mode"] = 0
        self.max_steps = self.cfg["episode_length"] - self.cfg["init_steps"] - 1

        self.lib, self.ddr_params, self.columns = bridge_all()
        self.ix = {name: i for i, name in enumerate(self.columns)}
        self.life_bytes = self.lib.reward_life_size()

        self.rng = np.random.default_rng(seed)
        self.envs = [None] * self.size
        self.layouts = [None] * self.size
        self.background = [None] * self.size
        self.maps = np.empty(self.size, np.int32)
        self.ticks = np.zeros(self.size, np.int32)
        self.targets = np.zeros(self.size, np.int32)
        self.active_counts = np.zeros(self.size, np.int32)
        self.active_mask = np.zeros((self.size, self.cap), dtype=np.uint8)
        self.track_ids = np.zeros((self.size, self.cap), dtype=np.int32)
        self.entity_indices = np.zeros((self.size, self.cap), dtype=np.int32)
        self.init_distances = np.zeros((self.size, self.cap), dtype=np.float32)

        self.ptrs = (PTR * self.size)()
        self.rows_flat = (TripStepAll * (self.size * self.cap))()
        self.stats_all = np.ctypeslib.as_array(self.rows_flat).reshape(self.size, self.cap)
        self.ddr_lives = np.zeros((self.size, self.cap, self.life_bytes), dtype=np.uint8)
        self.components = np.zeros((self.size, self.cap, len(self.columns)), dtype=np.float32)
        self.checks = np.zeros((self.size, self.cap, 6), dtype=np.float32)
        self.replaced = np.zeros(self.size, dtype=bool)

        self.bg_actions = 0
        self.bg_resets = 0
        self.map_switches = 0
        self.measured_world_steps = 0
        self.measured_agent_transitions = 0
        self.component_sum_target = np.zeros(len(self.columns), dtype=np.float64)
        self.component_sum_all = np.zeros(len(self.columns), dtype=np.float64)

        for i in range(self.size):
            self.open(i, None if map_ids is None else int(map_ids[i]))

        driver = self.envs[0]
        self.observation_space = driver.single_observation_space
        self.action_space = driver.single_action_space
        (self.width,) = self.observation_space.shape

        self.obs_all = np.zeros((self.size, self.cap, self.width), dtype=self.observation_space.dtype)
        self.next_obs_all = np.zeros((self.size, self.cap, self.width), dtype=self.observation_space.dtype)
        for i in range(self.size):
            n = int(self.active_counts[i])
            self.obs_all[i, :n] = self.envs[i].observations[:n]

        self.network = None
        self.h = None
        self.c = None
        if load_ppo_background or ppo_network is not None:
            self.network = frozen_policy(driver) if ppo_network is None else ppo_network
            self.h = torch.zeros(self.size * self.cap, self.network.hidden_size, device="cuda:0")
            self.c = torch.zeros_like(self.h)

    @property
    def target_obs(self) -> np.ndarray:
        """Return (size, width) array of current target-vehicle observations."""
        return self.obs_all[np.arange(self.size), self.targets]

    def open(self, i: int, map_id=None):
        i = int(i)
        if self.envs[i] is not None:
            self.envs[i].close()
            self.envs[i] = None
        while True:
            m = int(self.rng.integers(self.cfg["num_maps"])) if map_id is None else int(map_id)
            n = active_count_all(self.map_dir, m)
            if n:
                with selected_map(m, n):
                    env = drive.Drive(**dict(self.cfg, num_agents=n), seed=self.seed + i)
                env.reset(seed=self.seed + i)
                layout = Layout()
                if self.lib.target_layout(env.env_ids[0], ct.byref(layout)):
                    break
                env.close()
            if map_id is not None:
                raise ValueError(f"No valid controllable target on map {m}")
        if layout.active != n or env.control_mode != 1 or env.init_mode != 0:
            env.close()
            raise ValueError(f"Native agent allocation mismatch on map {m}")

        self.envs[i] = env
        self.maps[i] = m
        self.ticks[i] = 0
        self.ptrs[i] = env.env_ids[0]
        self.targets[i] = layout.slot
        self.layouts[i] = layout
        self.ddr_lives[i].fill(0)

        active_n = self.lib.agent_slot_info(
            self.ptrs[i],
            self.cap,
            self.active_mask[i].ctypes.data,
            self.track_ids[i].ctypes.data,
            self.entity_indices[i].ctypes.data,
            self.init_distances[i].ctypes.data,
        )
        assert active_n == n and self.active_mask[i, layout.slot] == 1, (active_n, n, layout.slot)
        self.active_counts[i] = active_n
        self.background[i] = np.delete(np.flatnonzero(self.active_mask[i]), np.where(np.flatnonzero(self.active_mask[i]) == layout.slot))

        if hasattr(self, "obs_all"):
            self.obs_all[i].fill(0.0)
            self.obs_all[i, :active_n] = env.observations[:active_n]
        if getattr(self, "h", None) is not None:
            self.h[i * self.cap : (i + 1) * self.cap].zero_()
            self.c[i * self.cap : (i + 1) * self.cap].zero_()

    def identity(self, i: int) -> dict:
        x = self.layouts[i]
        return dict(
            map_id=int(self.maps[i]),
            scenario_id=self.envs[i].scenario_ids[0],
            target_track_id=int(x.track_id),
            target_entity_index=int(x.entity_index),
            sdc_index=int(x.sdc_index),
            target_is_sdc=bool(x.entity_index == x.sdc_index),
            target_entity_type=int(x.entity_type),
            controlled_agents=int(x.active),
            valid_controlled_agents=int(self.active_mask[i].sum()),
            ppo_agents=int(x.active - 1),
            noncontrolled_agents=int(x.other),
            native_replay_agents=int(x.expert),
        )

    def slot_identity(self, i: int, slot: int) -> dict:
        return dict(
            map_id=int(self.maps[i]),
            scenario_id=self.envs[i].scenario_ids[0],
            agent_slot=int(slot),
            track_id=int(self.track_ids[i, slot]),
            entity_index=int(self.entity_indices[i, slot]),
            is_target=bool(slot == int(self.targets[i])),
            start_goal_distance=float(self.init_distances[i, slot]),
            controlled_agents=int(self.active_counts[i]),
        )

    @torch.no_grad()
    def _fill_ppo_background_actions(self, lanes: np.ndarray):
        assert self.network is not None, "PPO background network not loaded"
        # Include all slots != target_slot up to active_counts[i] (matching mixed_env.py exactly)
        groups = []
        for i in lanes:
            n = int(self.active_counts[i])
            k = int(self.targets[i])
            ind = np.delete(np.arange(n, dtype=np.int64), k)
            if ind.size:
                groups.append((int(i), ind))
        if not groups:
            return
        flat = np.concatenate([i * self.cap + ind for i, ind in groups])
        obs = np.concatenate([self.envs[i].observations[ind] for i, ind in groups])
        ids = torch.as_tensor(flat, device=self.h.device)
        state = dict(lstm_h=self.h.index_select(0, ids), lstm_c=self.c.index_select(0, ids))
        distribution, _ = self.network.forward_eval(torch.as_tensor(obs, device=self.h.device), state)
        result = distribution.mean.tanh().cpu().numpy()
        self.h.index_copy_(0, ids, state["lstm_h"])
        self.c.index_copy_(0, ids, state["lstm_c"])
        pos = 0
        for i, ind in groups:
            self.envs[i].actions[ind] = result[pos : pos + len(ind)]
            pos += len(ind)
        self.bg_actions += pos

    def _finish_step(self, env_enabled: np.ndarray):
        lanes = np.flatnonzero(env_enabled)
        # Snapshot the active_mask USED for this step before any outer map switch alters active_mask!
        step_mask = np.zeros((self.size, self.cap), dtype=bool)
        for i in lanes:
            step_mask[i] = self.active_mask[i].astype(bool)

        self.lib.step_ddr_all(
            self.ptrs,
            self.size,
            self.cap,
            env_enabled.ctypes.data,
            self.active_mask.ctypes.data,
            self.width,
            self.next_obs_all.ctypes.data,
            self.rows_flat,
            self.threads,
            ct.byref(self.ddr_params),
            self.ddr_lives.ctypes.data,
            self.components.ctypes.data,
            self.checks.ctypes.data,
        )

        # Validate per-agent DDR completeness & consistency across EVERY active masked slot
        ddr_idx = self.ix["training_reward"]
        nat_idx = self.ix["native_reward"]
        rewards_ddr = self.components[:, :, ddr_idx].copy()
        native_rew = self.stats_all["reward"].copy()
        terminated = self.stats_all["terminal"].astype(bool)
        truncated = self.stats_all["truncated"].astype(bool)
        events = self.stats_all["event"].astype(np.uint8)
        reached = self.stats_all["reached"].astype(bool)

        if step_mask.any():
            vals = self.components[step_mask]
            chks = self.checks[step_mask]
            if (
                not np.isfinite(vals).all()
                or not np.all(chks[:, 5] == 1.0)
                or not np.array_equal(vals[:, nat_idx], native_rew[step_mask])
                or not np.array_equal(chks[:, 3].astype(bool), reached[step_mask])
                or not np.array_equal(terminated[step_mask], reached[step_mask])
            ):
                raise RuntimeError("Incomplete per-agent pre-respawn DDR or native terminal/goal mismatch")

            self.component_sum_all += vals.sum(axis=0, dtype=np.float64)
            self.measured_agent_transitions += int(step_mask.sum())

        self.replaced[:] = False
        reset_lstm = []
        for i in lanes:
            env = self.envs[i]
            self.ticks[i] += 1
            env.tick = int(self.ticks[i])
            k = int(self.targets[i])
            self.component_sum_target += self.components[i, k].astype(np.float64)
            self.measured_world_steps += 1

            ended = np.flatnonzero(env.terminals | env.truncations)
            if len(ended):
                if self.h is not None:
                    reset_lstm.append(i * self.cap + ended)
                self.bg_resets += int(len(ended) - (k in ended))

            n = int(self.active_counts[i])
            self.obs_all[i].fill(0.0)
            self.obs_all[i, :n] = env.observations[:n]

            if (not self.evaluation) and self.ticks[i] == self.cfg["resample_frequency"]:
                # End all outgoing active trajectories on env i BEFORE resetting/switching map!
                self.replaced[i] = True
                truncated[i, step_mask[i]] = True
                self.map_switches += 1
                self.open(i)

        if reset_lstm and self.h is not None:
            idx = torch.as_tensor(np.concatenate(reset_lstm), device=self.h.device)
            self.h.index_fill_(0, idx, 0)
            self.c.index_fill_(0, idx, 0)

        return {
            "step_mask": step_mask,
            "next_obs_all": self.next_obs_all,
            "rewards_ddr": rewards_ddr,
            "native_reward": native_rew,
            "terminated": terminated,
            "truncated": truncated,
            "events": events,
            "reached": reached,
            "replaced": self.replaced.copy(),
        }

    def step_all_agents(self, actions_all: np.ndarray, env_enabled: np.ndarray) -> dict:
        """Write actions_all (size, cap, 2) to ALL active slots of enabled envs and advance 1 tick."""
        env_enabled = np.ascontiguousarray(env_enabled, dtype=np.uint8)
        for i in np.flatnonzero(env_enabled):
            n = int(self.active_counts[i])
            self.envs[i].actions[:n] = actions_all[i, :n]
        return self._finish_step(env_enabled)

    def step_with_ppo_background(self, target_actions: np.ndarray, env_enabled: np.ndarray) -> dict:
        """Write frozen 2B-PPO actions to background slots and target_actions (size, 2) to target slots."""
        env_enabled = np.ascontiguousarray(env_enabled, dtype=np.uint8)
        lanes = np.flatnonzero(env_enabled)
        self._fill_ppo_background_actions(lanes)
        for i in lanes:
            self.envs[i].actions[int(self.targets[i])] = target_actions[i]
        return self._finish_step(env_enabled)

    def save(self) -> dict:
        return dict(
            maps=self.maps.copy(),
            ticks=self.ticks.copy(),
            actors=[native_copy(ptr) for ptr in self.ptrs],
            buffers=[{k: getattr(e, k).copy() for k in ARRAYS} for e in self.envs],
            h=self.h.cpu() if self.h is not None else None,
            c=self.c.cpu() if self.c is not None else None,
            obs_all=self.obs_all.copy(),
            ddr_lives=self.ddr_lives.copy(),
            component_sum_target=self.component_sum_target.copy(),
            component_sum_all=self.component_sum_all.copy(),
            measured_world_steps=int(self.measured_world_steps),
            measured_agent_transitions=int(self.measured_agent_transitions),
            rng=self.rng.bit_generator.state,
            libc=rng_copy(),
            counts=(int(self.bg_actions), int(self.bg_resets), int(self.map_switches)),
        )

    def restore(self, state: dict):
        for i, m in enumerate(state["maps"]):
            self.open(i, int(m))
            native_copy(self.ptrs[i], state["actors"][i])
            for k, b in state["buffers"][i].items():
                getattr(self.envs[i], k)[:] = b
            self.envs[i].tick = int(state["ticks"][i])
        self.ticks[:] = state["ticks"]
        self.obs_all[:] = state["obs_all"]
        self.ddr_lives[:] = state["ddr_lives"]
        self.component_sum_target[:] = state["component_sum_target"]
        self.component_sum_all[:] = state["component_sum_all"]
        self.measured_world_steps = int(state["measured_world_steps"])
        self.measured_agent_transitions = int(state["measured_agent_transitions"])
        if self.h is not None and state["h"] is not None:
            self.h.copy_(state["h"])
            self.c.copy_(state["c"])
        self.rng.bit_generator.state = state["rng"]
        rng_copy(state["libc"])
        self.bg_actions, self.bg_resets, self.map_switches = state["counts"]

    def close(self):
        for env in self.envs:
            if env is not None:
                env.close()
        self.envs = [None] * self.size
