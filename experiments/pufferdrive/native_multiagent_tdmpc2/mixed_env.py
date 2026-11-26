"""Two action sources for the same official native Drive scene."""
import ctypes as ct
from contextlib import contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
import torch
from pufferlib.ocean.drive import drive
from pufferlib.ocean.torch import Recurrent

from paths import ROOT, PPO, PUFFER
from build_native import build
import policy as continuous_ppo
from snapshots import native_copy, rng_copy

NATIVE_CONFIG = json.loads((PPO / "logs/resolved-config.json").read_text())
PPO_RECORD = json.loads((PPO / "logs/complete.json").read_text())
PPO_CHECKPOINT = Path(PPO_RECORD["final_checkpoint"])
CAP = drive.binding.MAX_AGENTS
ARRAYS = ("observations", "actions", "rewards", "terminals", "truncations", "masks")
PTR = ct.c_void_p

class Layout(ct.Structure):
    _fields_ = [(k,ct.c_int) for k in "active slot track_id entity_index sdc_index entity_type expert other".split()] + [("initial_distance",ct.c_float)]

class TripStep(ct.Structure):
    _fields_ = [(k,ct.c_int) for k in "event reached time_limit terminal truncated captured".split()] + [
        (k,ct.c_float) for k in "speed distance reward native_log_return".split()]

@lru_cache(maxsize=1)
def library():
    build()
    lib = ct.CDLL(str(ROOT / "build/native_batch.so"))
    lib.controllable_count.argtypes = [ct.c_char_p] + [ct.c_int]*4
    lib.target_layout.argtypes = [PTR, ct.POINTER(Layout)]
    lib.step_scenes.argtypes = [ct.POINTER(PTR), ct.c_int, PTR, PTR, ct.c_int, PTR, ct.POINTER(TripStep), ct.c_int]
    lib.step_scenes.restype = None
    return lib

@contextmanager
def selected_map(map_id, count):
    # Pin only the map allocation. Drive constructs its observations, float action
    # buffers, all active/noncontrolled entities, c_envs and reset exactly as usual.
    shared = drive.binding.shared
    drive.binding.shared = lambda **kwargs: ([0, count], [map_id], 1)
    try:
        yield
    finally:
        drive.binding.shared = shared

@lru_cache(maxsize=21000)
def active_count(map_dir, map_id):
    path = Path(map_dir) / f"map_{map_id:03d}.bin"
    # Native CONTROL_AGENTS=1, INIT_ALL_VALID=0. Confirmed on the resulting Drive below.
    n = library().controllable_count(os.fsencode(path), CAP, 1, 0, NATIVE_CONFIG["env"]["init_steps"])
    if n < 0:
        raise FileNotFoundError(path)
    return n

def frozen_policy(driver):
    if PPO_RECORD["agent_steps"] != 2_000_158_720:
        raise ValueError("The requested final continuous PPO checkpoint is missing")
    with torch.random.fork_rng(devices=[]):
        base = continuous_ppo.TanhDrive(driver, **NATIVE_CONFIG["policy"])
        model = Recurrent(driver, base, **NATIVE_CONFIG["rnn"])
    saved = torch.load(PPO_CHECKPOINT, map_location="cpu", mmap=True, weights_only=False)
    if saved["agent_steps"] != PPO_RECORD["agent_steps"] or "policy.log_std" not in saved["model"]:
        raise ValueError("Expected the final PPO with two state-independent standard deviations")
    model.load_state_dict(saved["model"])
    del saved
    return model.to("cuda:0").eval().requires_grad_(False)


class MixedBatch:
    def __init__(self, map_dir, size, seed, threads, *, map_ids=None, network=None, evaluation=False):
        self.map_dir = str(map_dir)
        self.size, self.seed, self.threads = size, seed, threads
        self.evaluation = evaluation
        self.cfg = dict(NATIVE_CONFIG["env"], map_dir=self.map_dir)
        if self.cfg["control_mode"] != "control_agents" or self.cfg["action_type"] != "continuous" or self.cfg["dynamics_model"] != "classic":
            raise ValueError("Unexpected native environment configuration")
        if evaluation:
            self.cfg["termination_mode"] = 0  # official fixed-length self-play scene
        self.max_steps = self.cfg["episode_length"] - self.cfg["init_steps"] - 1
        self.rng = np.random.default_rng(seed)
        self.envs = [None]*size
        self.layouts = [None]*size
        self.background = [None]*size
        self.maps = np.empty(size, np.int32)
        self.ticks = np.zeros(size, np.int32)
        self.targets = np.zeros(size, np.int32)
        self.ptrs = (PTR*size)()
        self.rows = (TripStep*size)()
        self.stats = np.ctypeslib.as_array(self.rows)
        self.bg_actions = self.bg_resets = self.map_switches = 0
        self.lib = library()
        for i in range(size):
            self.open(i, None if map_ids is None else int(map_ids[i]))
        driver = self.envs[0]
        self.observation_space, self.action_space = driver.single_observation_space, driver.single_action_space
        self.width, = self.observation_space.shape
        self.next_obs = np.zeros((size,self.width), dtype=self.observation_space.dtype)
        self.obs = np.stack([e.observations[k].copy() for e,k in zip(self.envs,self.targets)])
        self.network = frozen_policy(driver) if network is None else network
        self.h = torch.zeros(size*CAP, self.network.hidden_size,device="cuda:0")
        self.c = torch.zeros_like(self.h)
        self.replaced = np.zeros(size, dtype=bool)

    def open(self, i, map_id=None):
        i = int(i)  # NumPy slot indices must not become seeds passed to the native Python binding.
        if self.envs[i] is not None:
            self.envs[i].close()
            self.envs[i] = None
        while True:
            m = int(self.rng.integers(self.cfg["num_maps"])) if map_id is None else map_id
            n = active_count(self.map_dir,m)
            if n:
                with selected_map(m,n):
                    env = drive.Drive(**dict(self.cfg, num_agents=n), seed=self.seed+i)
                env.reset(seed=self.seed+i)
                layout = Layout()
                if self.lib.target_layout(env.env_ids[0],ct.byref(layout)):
                    break
                env.close()
            if map_id is not None:
                raise ValueError(f"No valid officially controllable target on validation map {m}")
        if layout.active != n or env.control_mode!=1 or env.init_mode!=0:
            env.close()
            raise ValueError(f"Native agent allocation mismatch on map {m}")
        self.envs[i], self.maps[i], self.ticks[i] = env, m, 0
        self.ptrs[i], self.targets[i], self.layouts[i] = env.env_ids[0], layout.slot, layout
        self.background[i] = np.delete(np.arange(n,dtype=np.int64),layout.slot)
        if hasattr(self,"h"):
            self.h[i*CAP:(i+1)*CAP].zero_()
            self.c[i*CAP:(i+1)*CAP].zero_()
            self.obs[i] = env.observations[layout.slot]

    def identity(self, i):
        x = self.layouts[i]
        return dict(map_id=int(self.maps[i]), scenario_id=self.envs[i].scenario_ids[0],
                    target_track_id=x.track_id, target_entity_index=x.entity_index, sdc_index=x.sdc_index,
                    target_is_sdc=x.entity_index==x.sdc_index, target_entity_type=x.entity_type,
                    controlled_agents=x.active, ppo_agents=x.active-1, noncontrolled_agents=x.other,
                    native_replay_agents=x.expert)

    @torch.no_grad()
    def background_actions(self, lanes):
        groups = [(i,self.background[i]) for i in lanes if self.background[i].size]
        if not groups:
            return
        flat = np.concatenate([i*CAP+ind for i,ind in groups])
        obs = np.concatenate([self.envs[i].observations[ind] for i,ind in groups])
        ids = torch.as_tensor(flat, device=self.h.device)
        state = dict(lstm_h=self.h.index_select(0,ids), lstm_c=self.c.index_select(0,ids))
        distribution, _ = self.network.forward_eval(torch.as_tensor(obs,device=self.h.device),state)
        result = distribution.mean.tanh().cpu().numpy()
        self.h.index_copy_(0,ids,state["lstm_h"])
        self.c.index_copy_(0,ids,state["lstm_c"])
        pos = 0
        for i, ind in groups:
            self.envs[i].actions[ind] = result[pos:pos+len(ind)]
            pos += len(ind)
        self.bg_actions += pos

    def step(self, target_actions, enabled):
        enabled = np.ascontiguousarray(enabled,dtype=np.uint8)
        lanes = np.flatnonzero(enabled)
        self.background_actions(lanes)
        for i in lanes:
            self.envs[i].actions[self.targets[i]] = target_actions[i]
        self.lib.step_scenes(self.ptrs,self.size,self.targets.ctypes.data,enabled.ctypes.data,
                             self.width,self.next_obs.ctypes.data,self.rows,self.threads)
        self.replaced[:] = False
        reset = []
        for i in lanes:
            env = self.envs[i]
            self.ticks[i] += 1
            env.tick = int(self.ticks[i])
            k = self.targets[i]
            if self.stats["terminal"][i] != self.stats["reached"][i]:
                raise RuntimeError("Native target terminal and goal observer disagree")
            ended = np.flatnonzero(env.terminals | env.truncations)
            if len(ended):
                reset.append(i*CAP+ended)
                self.bg_resets += int(len(ended)-(k in ended))
            self.obs[i] = env.observations[k]
            if self.ticks[i] == self.cfg["resample_frequency"]:
                # Preserve the outgoing transition, then perform the native outer map replacement.
                self.replaced[i] = True
                self.map_switches += 1
                self.open(i)
        if reset:
            idx = torch.as_tensor(np.concatenate(reset),device=self.h.device)
            self.h.index_fill_(0,idx,0)
            self.c.index_fill_(0,idx,0)
        terminated = self.stats["terminal"].astype(bool)
        truncated = self.stats["truncated"].astype(bool) | self.replaced
        return self.next_obs,self.stats["reward"],terminated,truncated

    def save(self):
        return dict(maps=self.maps.copy(), ticks=self.ticks.copy(),
                    actors=[native_copy(ptr) for ptr in self.ptrs],
                    buffers=[{k:getattr(e,k).copy() for k in ARRAYS} for e in self.envs],
                    h=self.h.cpu(), c=self.c.cpu(), obs=self.obs.copy(), rng=self.rng.bit_generator.state,
                    libc=rng_copy(), counts=(self.bg_actions,self.bg_resets,self.map_switches))

    def restore(self, state):
        for i,m in enumerate(state["maps"]):
            self.open(i,int(m))
            native_copy(self.ptrs[i], state["actors"][i])
            for k,b in state["buffers"][i].items():
                getattr(self.envs[i],k)[:] = b
            self.envs[i].tick = int(state["ticks"][i])
        self.ticks[:] = state["ticks"]
        self.obs[:] = state["obs"]
        self.h.copy_(state["h"])
        self.c.copy_(state["c"])
        self.rng.bit_generator.state = state["rng"]
        rng_copy(state["libc"])
        self.bg_actions,self.bg_resets,self.map_switches = state["counts"]

    def close(self):
        for env in self.envs:
            if env is not None:
                env.close()
