"""Use the native episode-uniform, window-uniform sampler for two independent storages."""
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.data.replay_buffers import TensorStorage
from trainer.pufferdrive import BatchedReplay

class FrozenReplay(BatchedReplay):
    def __init__(self, cfg, manifest, device):
        super().__init__(cfg)
        meta = json.loads(manifest.read_text())
        if meta["transitions"] != 500_000 or meta["overlap_with_validation"] != 0:
            raise ValueError("Expected the sealed training-only 500k PPO pool")
        self._capacity = meta["transitions"] + meta["complete_episodes"]
        self._storage_device = device
        folder = manifest.parent
        fields, lengths = {}, []
        offset = 0
        for mode in meta["modes"]:
            episode_offset = len(lengths)
            with (folder / mode["mode"] / "episodes.jsonl").open() as log:
                lengths.extend(json.loads(line)["episode_length"] + 1 for line in log)
            for shard in mode["shards"]:
                path = folder / shard["file"]
                if path.stat().st_mode & 0o222: raise ValueError(f"Writable PPO shard {path}")
                block = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
                count = shard["rows"]
                if not fields:
                    fields = {key: torch.empty((self.capacity, *value.shape[1:]), dtype=value.dtype, device=device)
                              for key,value in block.items()}
                for key,value in block.items():
                    dest = fields[key][offset:offset+count]
                    dest.copy_(value)
                    if key == "episode" and episode_offset: dest.add_(episode_offset)
                offset += count
        lengths = np.asarray(lengths, dtype=np.int64)
        if lengths.sum() != offset or offset != self.capacity: raise ValueError("Incomplete offline trajectories")
        starts = np.cumsum(lengths) - lengths
        begins = torch.as_tensor(starts,device=device)
        ends = torch.as_tensor(starts+lengths-1,device=device)
        ids = torch.arange(len(lengths), device=device)
        if not (torch.equal(fields["episode"][begins], ids) and torch.equal(fields["episode"][ends], ids)
                and fields["reward"][begins].isnan().all() and
                ((fields["terminated"][ends] > 0) | fields["truncated"][ends]).all()):
            raise ValueError("Offline TD-MPC2 start/end row alignment failed")
        mask = lengths > cfg.horizon
        self.windows = (torch.as_tensor(starts[mask],device=device), torch.as_tensor(lengths[mask]-cfg.horizon,device=device))
        self._num_eps = len(lengths)
        self.total_rows = offset
        data = TensorDict(fields,batch_size=[self.capacity],device=device).lock_()
        self._buffer = SimpleNamespace(_storage=TensorStorage(data,device=device))

    def add(self,td):
        raise TypeError("PPO Replay is immutable")

def window_counts(batch):
    # Row zero carries the source observation. Only rows 1..H are actions/rewards for this window.
    goal = batch["terminated"][:,1:] > 0
    long_clean = goal & (batch["initial_goal_distance"][:,1:] >= 15) & batch["clean_goal"][:,1:]
    return torch.stack([mask.any(dim=1).sum(dim=-1) for mask in (batch["reward"][:,1:] > 0, goal, long_clean)],dim=-1)

class UpdateBatches:
    def __init__(self, batches, online):
        self.batches = iter(batches.unbind(0))
        self.online = online

    def sample(self):
        return self.online._prepare_batch(next(self.batches))

class ReplaySource:
    def __init__(self, cfg, offline_manifest=None):
        self.half_cfg = dataclasses.replace(cfg,batch_size=cfg.batch_size//2) if offline_manifest else cfg
        self.online = BatchedReplay(self.half_cfg)
        self.manifest = offline_manifest
        self.offline = None

    def updates(self,count):
        online = self.online.sample_updates(count)
        if self.manifest is None:
            return UpdateBatches(online,self.online), None
        if self.offline is None:
            self.offline = FrozenReplay(self.half_cfg,self.manifest,self.online._storage_device)
        ppo = self.offline.sample_updates(count)
        if ppo.batch_size != online.batch_size or ppo.batch_size[-1] != 128: raise ValueError("Half-batch size mismatch")
        combined = torch.cat((ppo,online), dim=2)
        counts = torch.stack((window_counts(ppo),window_counts(online)),dim=1)
        return UpdateBatches(combined,self.online),counts
