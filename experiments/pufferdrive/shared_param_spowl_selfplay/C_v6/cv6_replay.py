"""First-life collection with native-clock labels and the original 50/50 FIFO sampler."""
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
from C_v4.environment import (CV4Collector, FirstLifeCollector, TERM_NAMES,
                             _TrajectorySink, write_jsonl)
from C_v5.cv5_replay import BranchReplay
from cost_budget import cost_to_go, windows


class TaskSink(_TrajectorySink):
    def __init__(self, replay, condition, ticks, map_id, clock, limit):
        super().__init__(replay, condition, ticks, map_id)
        self.clock = clock
        self.limit = limit

    def add(self, td):
        td["task_clock"] = torch.from_numpy(self.clock.copy())
        td["time_limit"] = torch.from_numpy(self.limit.copy())
        super().add(td)


class CV6Collector(CV4Collector):
    """Keep outgoing task conditions on the same side of map resets as next_obs."""
    def __init__(self, env):
        shape = (env.size, env.cap, env.max_steps + 1)
        self.task_clock = np.zeros((*shape, 2), dtype=np.float32)
        self.time_limit = np.zeros(shape, dtype=bool)
        super().__init__(env)

    def observe_and_commit(self, env, actions_all, step_out, replay, ep_log, world_steps):
        i, s = np.nonzero(step_out["step_mask"])
        t = self.length[i,s]
        pre = step_out["task_conditions"][i,s,3:]
        post = step_out["next_task_conditions"][i,s,3:]
        continuing = t != 0
        if not np.array_equal(self.task_clock[i,s,t][continuing], pre[continuing]):
            raise RuntimeError("Native task clock discontinuity within a lifecycle")
        self.task_clock[i,s,t] = pre
        self.task_clock[i,s,t+1] = post
        self.time_limit[i,s,t+1] = step_out["time_limit"][i,s]
        return super().observe_and_commit(env, actions_all, step_out, replay, ep_log, world_steps)

    def _commit_slot(self, i, s, replay, ep_log, world_steps, *, end_stats=None, replaced=False):
        length = int(self.length[i,s])
        if self.scene_life[i,s] != 1 or not length:
            return FirstLifeCollector._commit_slot(self, i,s,replay,None,world_steps,
                                                   end_stats=end_stats,replaced=replaced)
        span = slice(0,length+1)
        sink = TaskSink(replay, self.pref[i,s], self.tick_tape[i,s,span], self.map_id[i,s],
                        self.task_clock[i,s,span], self.time_limit[i,s,span])
        wrote = FirstLifeCollector._commit_slot(self, i,s,sink,None,world_steps,
                                                end_stats=end_stats,replaced=replaced)
        terms = self.ep_terms[i,s]
        if not wrote or not np.isclose(terms.sum(),self.returns_ddr[i,s],atol=2e-5,rtol=1e-5):
            raise RuntimeError("First-life DDR-v4 return mismatch")
        self.term_sums += terms
        if ep_log is not None:
            write_jsonl(ep_log,dict(world_steps=int(world_steps),env_id=int(i),agent_slot=int(s),
                map_id=int(self.map_id[i,s]),track_id=int(self.track_id[i,s]),life_id=int(self.life_id[i,s]),
                condition=self.pref[i,s].tolist(),b=float(self.task_clock[i,s,0,1]),
                episode_length=length,replay_episode=sink.num_eps-1,terminated=bool(self.term[i,s,length]),
                truncated=bool(self.trunc[i,s,length]),time_limit=bool(self.time_limit[i,s,length]),
                scene_replaced=bool(replaced),success=bool(self.term[i,s,length]),
                collision_steps=int(self.collisions[i,s]),offroad_steps=int(self.offroad[i,s]),
                episode_cost=int(self.collisions[i,s]+self.offroad[i,s]),
                ddr_v4_return=float(self.returns_ddr[i,s]),native_return=float(self.returns_native[i,s]),
                ddr_v4_terms=dict(zip(TERM_NAMES,terms.tolist()))))
        return True

    def lifecycle_summary(self, updates=0):
        stats = FirstLifeCollector.lifecycle_summary(self, updates)
        n = stats["replay_transitions"]
        stats.update(ddr_v4_term_sums=dict(zip(TERM_NAMES,self.term_sums.tolist())),
                     ddr_v4_term_means={k:float(v/n) if n else None for k,v in zip(TERM_NAMES,self.term_sums)},
                     ddr_v4_reward_sum=float(self.term_sums.sum()))
        return stats

    def save(self):
        return dict(**super().save(), task_clock=self.task_clock.copy(), time_limit=self.time_limit.copy())

    def restore(self, state):
        super().restore(state)
        self.task_clock[:] = state["task_clock"]
        self.time_limit[:] = state["time_limit"]


class TaskReplay(BranchReplay):
    def __init__(self,cfg,recent_rows,total_steps,*,device=None):
        super().__init__(cfg,recent_rows,"frame",device=device)
        self.clock = np.arange(total_steps,-1,-1,dtype=np.float32)/total_steps

    def add(self, td):
        tau, b = td["task_clock"].numpy().T
        at_limit = td["time_limit"].numpy()
        if (not np.allclose(tau,self.clock[:len(td)],atol=1e-6,rtol=0)
            or not (b == b[0]).all() or not (1/3 - 1e-6 <= b[0] <= 1.)
            or not np.array_equal(at_limit,tau <= 0.5/(len(self.clock)-1))
            or not (td["terminated"][-1].item() or at_limit[-1])):
            raise ValueError(f"Inconsistent first-life clock, b or time limit: n={len(td)} "
                             f"tau={tau[0],tau[-1]}, b={b[0],b[-1]}, time_limit={at_limit[-1]}")
        super().add(td)

    def _prepare_batch(self, td):
        obs, action, reward, packed, task = super()._prepare_batch(td)
        clock = td["task_clock"].to(obs.device,non_blocking=True)
        limit = td["time_limit"][1:].to(obs.device,non_blocking=True).unsqueeze(-1)
        return torch.cat((obs,clock),-1),action,reward,torch.cat((packed,limit.float()),-1),task

    def recent_cost_budget(self, gamma=.997):
        # Match the Actor's ratio of sums, not an average of H+1 terms with a
        # zero padded terminal. Episodes and their legal starts are uniform.
        cutoff = max(0,self.total_rows-self.recent_rows)
        spans = [(s,n) for s,n in self.episodes if s >= cutoff and n > self.horizon]
        if not spans:
            raise RuntimeError("No complete recent first-life windows")
        storage = self._buffer._storage._storage
        cost, reached, limit = (storage[k].detach().cpu().numpy() for k in ("cost","terminated","time_limit"))
        numer = denom = 0.
        count = valid = 0
        for s,n in spans:
            ix = np.arange(s+1,s+n) % self.capacity
            done = reached[ix].astype(bool) | limit[ix]
            if done[:-1].any() or not done[-1]:
                raise ValueError("Invalid finite-horizon episode")
            val = windows(cost_to_go(cost[ix],gamma=gamma),self.horizon)
            keep = windows(np.r_[True,~done],self.horizon)
            numer += (val*keep).sum()/len(val)
            denom += keep.sum()/len(val)
            count += len(val)
            valid += int(keep.sum())
        empirical = float(numer / denom)
        return dict(c_emp=empirical,d_start=empirical,d_end=.5*empirical,gamma_cost=gamma,
                    horizon=self.horizon,eligible_episodes=len(spans),legal_windows=count,
                    window_state_occurrences=count*(self.horizon+1),valid_state_occurrences=valid,
                    recent_rows=self.recent_rows,first_absolute_row=cutoff,next_absolute_row=self.total_rows,
                    weighting="uniform complete recent first lives, uniform starts, ratio of valid sums/counts")
