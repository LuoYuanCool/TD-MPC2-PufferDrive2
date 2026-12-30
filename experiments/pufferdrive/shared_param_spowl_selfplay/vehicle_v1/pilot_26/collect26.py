"""Side tables for selected episodes, executed actions and actual H3 samples."""
import hashlib
from time import perf_counter

import numpy as np
import torch

from pilot_model import Collector
import torch
@torch.no_grad()
def policy_actions(agent,packed_obs,deterministic=False):
    x=torch.as_tensor(packed_obs,dtype=torch.float32,device=agent.device)
    c=agent.ec['state'](x)
    a,info=agent.model.pi(c,None)
    return (info['mean'] if deterministic else a).clamp(-1,1).cpu().numpy()

OLD_WORLD = 310000   # 10K exploration + D's 300K updates
NEW, SELECTED, CLEAN, CALLED, VALID, CHANGED, NONZERO = (1, 2, 4, 8, 16, 32, 64)
BITS = dict(new=NEW, selected=SELECTED, clean=CLEAN, called=CALLED, valid=VALID,
            changed=CHANGED, nonzero=NONZERO)
EPS = 1e-5


def draw(slot, occurrence):
    # No training RNG, no map ID or future scene information.
    key = f'vehicle_v1:1:{slot}:{occurrence}'.encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'big') < 2**62


def tally(m):
    return dict(n=int(m.size), **{k: int(np.count_nonzero(m & b)) for k, b in BITS.items()})


def moments(a):
    a = np.asarray(a, dtype=np.float64)
    return dict(n=int(len(a)), sum=a.sum(0).tolist(), square=(a*a).sum(0).tolist(),
                sat=(np.abs(a) > .95).sum(0).tolist())


class StampRing:
    """Use absolute FIFO rows, distinguishing action rows from initial placeholders."""
    def __init__(self, capacity, total):
        self.capacity = capacity
        self.mark = np.zeros(capacity, np.uint8)
        self.row = self.layout(total)

    def layout(self, total):
        return total-1-(total-1-np.arange(self.capacity, dtype=np.int64)) % self.capacity

    def write(self, start, flags):
        assert flags[0] == 0
        rows = start + np.arange(len(flags))
        ix = rows % self.capacity
        assert np.array_equal(self.row[ix], rows-self.capacity)
        self.row[ix], self.mark[ix] = rows, flags

    def lookup(self, starts):
        rows = starts[:, None, :] + np.arange(1, 4)[None, :, None]
        ix = rows % self.capacity
        if not np.array_equal(self.row[ix], rows):
            raise RuntimeError('Stale or misaligned Replay marker')
        return self.mark[ix]


class MarkedCollector(Collector):
    def __init__(self, env, capacity, total):
        self.ring = StampRing(capacity, total)
        self.flags = np.zeros((env.size, env.cap, env.max_steps+1), np.uint8)
        self.occurrence = np.zeros(env.size, np.int64)
        self.selected = np.zeros(env.size, bool)
        self.committed = []
        super().__init__(env)

    def _begin_slot(self, env, i, s, **kw):
        super()._begin_slot(env, i, s, **kw)
        self.flags[i, s].fill(0)

    def assignment_state(self):
        return dict(flags=self.flags.copy(), occurrence=self.occurrence.copy(), selected=self.selected.copy(),
                    stamp=self.ring.mark.copy(), rows=self.ring.row.copy())

    def restore_assignment(self, saved):
        for k in ('flags', 'occurrence', 'selected'):
            getattr(self, k)[:] = saved[k]
        assert np.array_equal(self.ring.row, saved['rows'])
        self.ring.mark[:] = saved['stamp']
        assert not self.flags[:, :, 0].any()
        assert all(bool(t) == bool(n and draw(i, n)) for i, (n,t) in
                   enumerate(zip(self.occurrence, self.selected)))

    def _commit_slot(self, i, s, replay, ep_log, world_steps, **kwargs):
        start = replay.total_rows
        replay.flags19=self.flags[i,s]
        wrote = super()._commit_slot(i, s, replay, ep_log, world_steps, **kwargs)
        if not wrote:
            assert start == replay.total_rows
            return False
        n = int(self.length[i, s])
        assert self.scene_life[i, s] == 1 and replay.total_rows == start+n+1
        flags = self.flags[i, s, :n+1]
        assert np.array_equal((flags[1:] & NEW) != 0, self.tick_tape[i, s, 1:n+1] > OLD_WORLD)
        self.ring.write(start, flags)
        # Confirm the baseline was really replaced in both stores and the FIFO.
        uid = replay.num_eps - 1
        stored = replay._buffer._storage._storage['action']
        a = stored[(start+np.arange(n+1)) % replay.capacity].detach().cpu().numpy()
        assert np.isnan(a[0]).all() and np.array_equal(a[1:], self.actions[i,s,1:n+1])
        assert replay.queue[-1][-1] == replay.full[-1][-1] == uid
        task_n = len(replay.queue[-1][1])
        assert np.array_equal(replay.queue[-1][1].numpy(), a[1:task_n+1])
        assert np.array_equal(replay.full[-1][1].numpy(), a[1:])
        assert not (flags[task_n+1:] & CALLED).any()
        assert bool(replay.pending[-1] > 0) == bool(self.collisions[i,s] or self.offroad[i,s])
        self.committed.append(dict(uid=uid, start_row=start, env=int(i), map=int(self.map_id[i,s]),
            track=int(self.track_id[i,s]), occurrence=int(self.occurrence[i]), selected=bool(self.selected[i]),
            flags=flags[1:].tolist(), task=tally(flags[1:task_n+1]), safety=tally(flags[1:]),
            cost=replay.pending[-1], incident=bool(replay.pending[-1] > 0)))
        return True

    def sample(self, replay, count, world):
        replay._tapped = []
        try:
            data = replay.sample_updates(count, world_step=world)
            chunks = replay._tapped
        finally:
            replay._tapped = None
        if len(chunks) == 1:
            assert replay.first_recent >= replay.n_eligible_ever
            last = replay.ends[(replay.n_eligible_ever - 1) % len(replay.ends)] - replay.horizon - 1
            chunks.append(np.full_like(chunks[0], last))
        assert len(chunks) == 2
        starts = np.concatenate(chunks, -1)
        assert starts.shape == (count, 256)
        marks = self.ring.lookup(starts)
        old = data['collection_world_step'][:,1:].cpu().numpy() <= OLD_WORLD
        assert np.array_equal(marks & NEW == 0, old)
        assert np.isfinite(data['action'][:,1:].cpu().numpy()).all()
        # Per update count both 128-window strata, allowing overlap.
        detail = {}
        for k, x in zip(('global', 'recent'), np.split(marks, 2, -1)):
            hist = np.count_nonzero(x & CHANGED, axis=1)
            counts = {name: np.count_nonzero(x & bit, axis=(1,2)).tolist() for name, bit in BITS.items()}
            detail[k] = dict(**counts, hist=np.stack([(hist==j).sum(1) for j in range(4)], 1).tolist())
        return data, starts, detail

    def step(self, env, agent, planner, replay, ep_log, world, *, discard=False):
        """First draw all original random actions, then overwrite only new clean first lives."""
        active = env.active_mask.astype(bool)
        first = active & (self.scene_life == 1)
        clean = first & (self.collisions == 0) & (self.offroad == 0)
        chosen = clean & self.selected[:,None]
        assert np.all(self.length[first] == np.broadcast_to(env.ticks[:,None], first.shape)[first])
        assert np.array_equal(self.track_id[first], env.track_ids[first])
        obs = env.actor_observations()
        originally = np.zeros((*active.shape, 2), np.float32)
        originally[active] = policy_actions(agent, obs[active], deterministic=False)
        actions = originally.copy()
        fi, fs = np.nonzero(first)
        t = self.length[fi, fs]+1
        stamp = np.full(active.shape, NEW, np.uint8)
        stamp[self.selected] |= SELECTED
        stamp[clean] |= CLEAN
        plans, seconds = None, 0.
        if planner is not None and chosen.any():
            idx = np.nonzero(chosen)
            keys = [('train', str(env.slot_identity(int(i),int(s))['scenario_id']), int(self.track_id[i,s]),
                     int(self.occurrence[i])*env.size+int(i), int(self.length[i,s])) for i,s in zip(*idx)]
            actor = originally[chosen]
            before = perf_counter()
            with torch.no_grad():
                proposed, stats = planner.plan(obs[chosen], actor.copy(), self.m_i[chosen], keys, mode='S')
            seconds = perf_counter() - before
            assert proposed.shape == actor.shape and not agent.model.training
            assert np.isfinite(proposed).all() and (np.abs(proposed) <= 1).all()
            if not discard:
                actions[chosen] = proposed
            d = np.abs(actions[chosen]-actor).max(-1)
            stamp[chosen] |= CALLED
            stamp[chosen] |= np.asarray(stats['valid'], np.uint8).reshape(-1)*VALID
            stamp[chosen] |= (d>EPS).astype(np.uint8)*CHANGED
            stamp[chosen] |= (d>0).astype(np.uint8)*NONZERO
            plans = dict(keys=keys,timing=getattr(planner,'last_timing',{}), delta=d.tolist(), actor=actor.tolist(), executed=actions[chosen].tolist(),
                         accept=np.asarray(stats['accept']).astype(bool).reshape(-1).tolist(),
                         valid=np.asarray(stats['valid']).astype(bool).reshape(-1).tolist())
        assert np.array_equal(actions[~chosen], originally[~chosen])
        if not (np.isfinite(actions).all() and (np.abs(actions) <= 1).all()):
            raise FloatingPointError('Invalid normalized action')
        self.flags[fi,fs,t] = stamp[first]
        result = dict(all=moments(actions[active]), actor=moments(originally[active]),
            first=moments(actions[first]), assigned_actor=moments(originally[chosen]),
            assigned_executed=moments(actions[chosen]), eligible=int(chosen.sum()), calls=plans,
            planning_seconds=seconds, primary=tally(stamp[first]), resets=[])
        self.committed = []
        step = env.step_all_agents(actions, np.ones(env.size, bool))
        assert np.array_equal(active, step['step_mask']) and np.array_equal(step['scene_reset'], step['replaced'])
        for i in np.flatnonzero(~step['scene_reset']):
            n = int(env.active_counts[i])
            assert np.array_equal(env.envs[i].actions[:n], actions[i,:n])
        info = self.observe_and_commit(env, actions, step, replay, ep_log, world)
        assert info['committed_trajectories'] == len(self.committed) == len(replay.pending)
        assert info['agent_transitions'] == int(active.sum())
        # Selection changes only after all old slots (including their last step) were committed.
        for i in np.flatnonzero(step['scene_reset']):
            self.occurrence[i] += 1
            self.selected[i] = draw(i, self.occurrence[i])
            result['resets'].append(dict(env=int(i), map=int(env.maps[i]), occurrence=int(self.occurrence[i]),
                                         selected=bool(self.selected[i])))
        return actions, result
