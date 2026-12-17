"""Read-only V12 actor and learner, with a vehicle-only runtime and optional D+ context."""
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SELFPLAY = ROOT.parents[1]
sys.path.insert(0, str(SELFPLAY))
from vehicle_v1.env import VehicleEnv, install
# Historical loaders set module-level build paths at import. Restore the two
# vehicle paths immediately, before constructing any environment.
sys.path.insert(0, str(SELFPLAY/'C_v12'))
import cv12_model as old
from cv12_model import B_P, cv4, policy_actions, Collector, vec, task_scores, safety_members
from C_v12.learner import Learner, integrate
from C_v12.readout import fit
install()
sys.path.insert(0, str(ROOT))


def create_agent(layout, route, seed=1, compile_flag=True):
    assert route in ('B','D') and seed == 1
    ag, cfg, safety = old.create_agent(layout, route, seed, compile_flag)
    ag.cfg = cfg = replace(cfg, work_dir=str(ROOT), drive_output=str(ROOT))
    assert ag.branch == 'I' and ag.factor and ag.constrain_p
    return ag, cfg, safety


class Replay(old.Replay):
    """Keep the original global/recent draws, attach at most two predecessor rows.

    A trajectory is contiguous in the ring until its oldest rows are evicted.
    The same episode, consecutive tick and unbroken lifecycle are all required.
    The row at s contains the action that took the vehicle from s-1 to s.
    """
    _tapped = None

    def _sample_starts(self, first, lower, shape):
        starts = super()._sample_starts(first, lower, shape)
        if self._tapped is not None:
            self._tapped.append(starts)
        return starts

    def sample_with_history(self, count, world_step):
        self._tapped = []
        try:
            td = super().sample_updates(count, world_step=world_step)
            chunks = self._tapped
        finally:
            self._tapped = None
        if len(chunks) == 1:   # Native recent fallback: last complete legal window.
            assert self.first_recent >= self.n_eligible_ever
            last = self.ends[(self.n_eligible_ever-1) % len(self.ends)] - self.horizon - 1
            chunks.append(np.full_like(chunks[0], last))
        assert len(chunks) == 2
        starts = np.concatenate(chunks, axis=-1)
        lower = max(0, self.total_rows - self.capacity)
        raw = starts[:,None,:] + np.array([-2,-1])[None,:,None]
        ix = torch.as_tensor(np.maximum(raw, lower) % self.capacity, device=self._storage_device)
        f = self._buffer._storage._storage
        tick = self.cfg.drive_envs
        delta = tick * torch.tensor([2,1],device=ix.device)[None,:,None]
        prev = (torch.as_tensor(raw >= lower, device=ix.device)
                & (f['episode'][ix] == td['episode'][:,:1])
                & (f['collection_world_step'][ix] + delta == td['collection_world_step'][:,:1])
                & ~(f['terminated'][ix] == 1) & ~f['truncated'][ix].bool() & ~f['time_limit'][ix].bool())
        prev[:,0] &= prev[:,1]
        before = torch.cat([f[k][ix] for k in ('obs','condition','task_clock')], -1)
        actions = torch.stack([f['action'][ix[:,1]], td['action'][:,0]], 1)
        continuity = ((td['episode'][:,1:] == td['episode'][:,:-1])
                      & (td['collection_world_step'].diff(dim=1) == tick))
        # Invalid initial placeholder actions (including NaN) never enter a rollout.
        hist = (torch.where(prev[..., None], before, 0.), torch.where(prev[..., None], actions, 0.),
                prev, continuity)
        return td, tuple(x.to(self._device, non_blocking=True) for x in hist)
