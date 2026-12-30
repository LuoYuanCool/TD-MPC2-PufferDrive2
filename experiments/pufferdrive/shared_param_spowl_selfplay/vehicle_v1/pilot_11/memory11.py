"""Four causal frames per state, oldest first. Each frame ends in (previous action, valid)."""
import numpy as np
import torch

import cv12_model

K = 4
OBS = 1126


class History:
    """Recompute the short GRU window on each decision, independent of parameter updates."""
    def __init__(self, env):
        self.frames = np.zeros((env.size, env.cap, K, OBS + 3), np.float32)

    def pack(self, env):
        self.frames[..., -1, :OBS] = env.actor_observations()
        self.frames[..., -1, -1] = env.active_mask
        return self.frames.reshape(env.size, env.cap, -1)

    def advance(self, actions, step):
        moved = step["step_mask"]
        self.frames[moved, :-1] = self.frames[moved, 1:]
        self.frames[moved, -1, OBS:OBS + 2] = actions[moved]
        self.frames[moved & (step["terminated"] | step["truncated"])] = 0


def windows(obs, actions):
    """One life. actions[i] is executed after observing obs[i]."""
    prev = actions.roll(1, 0)
    prev[0] = 0
    frames = torch.cat((obs, prev, obs.new_ones((len(obs), 1))), -1)
    padded = torch.cat((frames.new_zeros((K - 1, frames.size(-1))), frames))
    return padded.unfold(0, K, 1).transpose(-1, -2).flatten(1)


class Replay(cv12_model.Replay):
    def add(self, td):
        td["row11"] = torch.arange(self.total_rows, self.total_rows + len(td))
        queued = len(self.queue)
        super().add(td)
        if len(self.queue) > queued:
            # The task queue ends at the first event. Safety follows the same life through its end.
            task, full = self.queue[-1], self.full[-1]
            x = windows(full[0], full[1])
            self.queue[-1] = (x[:len(task[0])], *task[1:])
            self.full[-1] = (x, *full[1:])

    def _sample_starts(self, first, lower, shape):
        # Only a partially overwritten oldest life can have lost its burn-in frames.
        if lower == self.total_rows - self.capacity and self.starts[first % len(self.starts)] < lower:
            lower += K - 1
            first = self._advance(first, lower)
        return super()._sample_starts(first, lower, shape)

    def warm_obs(self, f, b):
        """Read a causal window for each absolute row in b, including the row itself."""
        rows = b[..., None] + torch.arange(1 - K, 1, device=b.device)
        ix = rows.clamp_min(0) % self.capacity
        episode = f["episode"][ix]
        valid = ((rows >= 0) & (episode == episode[..., -1:])).unsqueeze(-1)
        # FIFO stores incoming actions, with a placeholder only at the initial clock tick.
        clock = f["task_clock"][ix]
        prev = torch.where(clock[..., :1] == 1, 0., f["action"][ix])
        frames = torch.cat((f["obs"][ix], f["condition"][ix], clock, prev, valid.float()), -1)
        return torch.where(valid, frames, 0.).flatten(-2)

    def _prepare_batch(self, td):
        obs, *rest = super()._prepare_batch(td)
        x = self.warm_obs(self._buffer._storage._storage, td["row11"])
        return (x.to(obs.device, non_blocking=True), *rest)
