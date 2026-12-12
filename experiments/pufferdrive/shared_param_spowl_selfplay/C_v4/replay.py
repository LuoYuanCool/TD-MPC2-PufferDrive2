"""First-life replay with an equal mixture of global and recently written sequence windows."""
from collections import deque
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.data.replay_buffers import LazyTensorStorage

SELFPLAY = Path(__file__).resolve().parents[1]
if str(SELFPLAY) not in sys.path:
    sys.path.insert(0, str(SELFPLAY))
from common_sp import add_readonly_sys_paths
add_readonly_sys_paths()
from spowl_agent import CostReplay
from cost_budget import cost_to_go, event_cost, windows


class GlobalRecentReplay(CostReplay):
    """One physical FIFO. Both strata sample episodes uniformly, then legal window starts uniformly."""

    def __init__(self, cfg, recent_rows=200_000, device=None):
        super().__init__(cfg)
        self.horizon = int(cfg.horizon)
        if cfg.batch_size % 2 or not self.horizon + 1 <= recent_rows <= self.capacity:
            raise ValueError("Expected an even batch and a recent interval between H+1 and capacity")
        self.recent_rows = int(recent_rows)
        self.rng = np.random.default_rng(int(cfg.seed))
        self.device_override = torch.device(device) if device is not None else None
        if self.device_override is not None:
            self._device = self.device_override
        # Sorted by insertion, in a small circular table. Every eligible episode takes >= H+1 rows.
        size = self.capacity // (self.horizon + 1) + 2
        self.starts = np.zeros(size, np.int64)
        self.ends = np.zeros(size, np.int64)
        self.n_eligible_ever = 0
        self.first_global = 0
        self.first_recent = 0
        self.latest_world_step = 0
        self.sampled_windows = 0
        self.recent_global_overlap = 0
        self.recent_fallback_windows = 0
        self.last_ages = None

    def _init(self, td):
        if self.device_override is None:
            return super()._init(td)
        self._storage_device = self.device_override
        return self._reserve_buffer(LazyTensorStorage(self.capacity, device=self._storage_device))

    def _record_span(self, start, length):
        if length >= self.horizon + 1:
            slot = self.n_eligible_ever % len(self.starts)
            self.starts[slot] = start
            self.ends[slot] = start + length
            self.n_eligible_ever += 1

    def _advance(self, idx, lower):
        threshold = lower + self.horizon + 1
        while idx < self.n_eligible_ever and self.ends[idx % len(self.ends)] < threshold:
            idx += 1
        return idx

    def add(self, td):
        pref, step, maps = td["condition"], td["collection_world_step"], td["map_id"]
        if pref.shape != (len(td), 3) or not torch.isfinite(pref[0]).all() or not torch.equal(pref, pref[0].expand_as(pref)):
            raise ValueError("Behavior condition must be finite and fixed throughout one vehicle life")
        if not torch.equal(maps, maps[0].expand_as(maps)) or not (step[1:] > step[:-1]).all():
            raise ValueError("Replay trajectory crosses maps or has invalid collection timestamps")
        if not (td["obs"][:, 6] == 0).all():
            raise ValueError("Respawned observation entered a first-life learning trajectory")
        start = self.total_rows
        super().add(td)
        self.latest_world_step = max(self.latest_world_step, int(step[-1]))
        self._record_span(start, len(td))
        self.first_global = self._advance(self.first_global, max(0, self.total_rows - self.capacity))
        self.first_recent = self._advance(self.first_recent, max(0, self.total_rows - self.recent_rows))

    def _sample_starts(self, first, lower, shape):
        slots = self.rng.integers(first, self.n_eligible_ever, size=shape) % len(self.starts)
        left = np.maximum(self.starts[slots], lower)
        choices = self.ends[slots] - left - self.horizon
        return left + self.rng.integers(0, choices)

    def sample_updates(self, count, world_step=None):
        if count <= 0 or self.first_global >= self.n_eligible_ever:
            raise RuntimeError("No complete first-life windows available")
        global_floor = max(0, self.total_rows - self.capacity)
        recent_floor = max(0, self.total_rows - self.recent_rows)
        shape = (count, self.cfg.batch_size // 2)
        global_starts = self._sample_starts(self.first_global, global_floor, shape)
        if self.first_recent < self.n_eligible_ever:
            recent_starts = self._sample_starts(self.first_recent, recent_floor, shape)
        else:
            # Only possible when the entire recent interval is a run of short (< H) lives.
            # Use the most recent still-valid window and count these exceptions explicitly.
            last = (self.n_eligible_ever - 1) % len(self.ends)
            recent_starts = np.full(shape, self.ends[last] - self.horizon - 1, dtype=np.int64)
            self.recent_fallback_windows += recent_starts.size
        starts = np.concatenate((global_starts, recent_starts), axis=-1)
        absolute = starts[:, None, :] + np.arange(self.horizon + 1)[None, :, None]
        ix = torch.as_tensor(absolute % self.capacity, device=self._storage_device)
        data = self._buffer._storage.get(ix)
        now = self.latest_world_step if world_step is None else int(world_step)
        if now < self.latest_world_step:
            raise ValueError("Sampling clock precedes the latest committed transition")
        self.last_ages = now - data["collection_world_step"][:, 0]
        self.sampled_windows += starts.size
        self.recent_global_overlap += int(np.count_nonzero(global_starts >= recent_floor))
        return data

    def sample(self):
        return self._prepare_batch(self.sample_updates(1)[0])

    def _prepare_batch(self, td):
        obs, action, reward, labels, task = super()._prepare_batch(td)
        condition = td["condition"].to(obs.device, non_blocking=True)
        return torch.cat((obs, condition), dim=-1), action, reward, labels, task

    def age_statistics(self):
        stats = dict(sampled_windows=self.sampled_windows, recent_source_fraction=0.5 if self.sampled_windows else None,
                     global_sampled_in_recent=self.recent_global_overlap, recent_fallback_windows=self.recent_fallback_windows,
                     units="world steps since the window's first real observation", age_population="latest prefetch")
        if self.last_ages is None:
            return stats
        ages = self.last_ages.detach().cpu().numpy()
        for name, values in zip(("global", "recent"), np.split(ages, 2, axis=-1)):
            q = np.percentile(values, [5, 50, 95, 99])
            stats[name] = dict(n=values.size, mean=float(values.mean()), min=int(values.min()), max=int(values.max()),
                               p05=q[0], p50=q[1], p95=q[2], p99=q[3])
        return stats

    def recent_cost_budget(self, gamma=0.997):
        cutoff = max(0, self.total_rows - self.recent_rows)
        spans = [(s, n) for s, n in self.episodes if s >= cutoff and n > self.horizon]
        if not spans:
            raise RuntimeError("No complete first-life H=3 episode to calibrate the recent cost budget")
        events = self._buffer._storage._storage["event"].detach().cpu().numpy()
        episode_means = []
        count = 0
        for start, length in spans:
            # Row 0 is the initial state; outgoing cost for state j lives on row j+1.
            ev = events[np.arange(start+1, start+length) % self.capacity]
            remaining = cost_to_go(event_cost(ev), gamma=gamma)
            w = windows(remaining, horizon=self.horizon)
            episode_means.append(float(w.mean()))
            count += len(w)
        empirical = float(np.mean(episode_means))
        return dict(c_emp=empirical, d_start=empirical, d_end=0.5*empirical, gamma_cost=gamma,
                    horizon=self.horizon, eligible_episodes=len(spans), legal_windows=count,
                    window_state_occurrences=count*(self.horizon+1), recent_rows=self.recent_rows,
                    first_absolute_row=cutoff, next_absolute_row=self.total_rows,
                    weighting="complete recent first lives equally; legal starts equally; H+1 positions equally")

    def save_state(self):
        occupied = min(self.total_rows, self.capacity)
        state = dict(version=1, capacity=self.capacity, recent_rows=self.recent_rows, total_rows=self.total_rows,
                     episodes=self.num_eps, spans=list(self.episodes), rng=deepcopy(self.rng.bit_generator.state),
                     latest_world_step=self.latest_world_step, sampled_windows=self.sampled_windows,
                     recent_global_overlap=self.recent_global_overlap, recent_fallback_windows=self.recent_fallback_windows,
                     last_ages=None if self.last_ages is None else self.last_ages.detach().cpu().clone())
        if occupied:
            storage = self._buffer._storage._storage
            # copy=True detaches a partial CPU view from its unoccupied 1M-row backing storage as well.
            state["fields"] = {k: v[:occupied].detach().to("cpu", copy=True) for k, v in storage.items()}
            state["writer"] = self._buffer._writer.state_dict()
            state["writer_count"] = self._buffer._writer._write_count
        return state

    def restore(self, state):
        if self.num_eps or (state["version"], state["capacity"], state["recent_rows"]) != (1, self.capacity, self.recent_rows):
            raise ValueError("Incompatible or nonempty C_v4 replay")
        self.total_rows = int(state["total_rows"])
        occupied = min(self.total_rows, self.capacity)
        if occupied:
            td = TensorDict(state["fields"], batch_size=(occupied,))
            self._buffer = self._init(td[:1])
            for start in range(0, occupied, 8192):
                end = min(start + 8192, occupied)
                self._buffer._storage.set(slice(start, end), td[start:end].to(self._storage_device))
            self._buffer._writer.load_state_dict(state["writer"])
            self._buffer._writer._write_count = state["writer_count"]
            if self._buffer._writer._cursor != self.total_rows % self.capacity:
                raise ValueError("Restored FIFO writer does not match saved row count")
        self._num_eps = int(state["episodes"])
        self.episodes = deque(state["spans"])
        for start, length in self.episodes:
            self._record_span(start, length)
        self.first_global = self._advance(0, max(0, self.total_rows - self.capacity))
        self.first_recent = self._advance(0, max(0, self.total_rows - self.recent_rows))
        self.rng.bit_generator.state = state["rng"]
        self.latest_world_step = state["latest_world_step"]
        self.sampled_windows = state["sampled_windows"]
        self.recent_global_overlap = state["recent_global_overlap"]
        self.recent_fallback_windows = state["recent_fallback_windows"]
        self.last_ages = state["last_ages"]
