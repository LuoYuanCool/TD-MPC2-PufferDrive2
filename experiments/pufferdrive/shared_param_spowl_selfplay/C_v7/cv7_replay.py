"""C_v6 first-life Replay plus the C_v7 task labels and single-use outcomes."""
from collections import Counter, deque
import json

import numpy as np
import torch

from cv6_replay import CV6Collector, TaskReplay
from all_agents_env import DDR_PARAMS_PATH
from common_sp import WARMUP_WORLD_STEPS


class _GoalSink:
    """Add outgoing native goal rewards to the complete trajectory before FIFO insertion."""
    def __init__(self, replay, rewards, amplitude):
        self.replay = replay
        self.rewards = rewards
        self.amplitude = float(amplitude)

    @property
    def num_eps(self):
        return self.replay.num_eps

    def add(self, td):
        td["r_goal"] = torch.from_numpy(self.rewards[:len(td)].copy())
        td["m_i"] = torch.full((len(td),), self.amplitude, dtype=torch.float32)
        self.replay.add(td)


class Collector(CV6Collector):
    def __init__(self, env):
        self.r_goal = np.zeros((env.size, env.cap, env.max_steps+1), dtype=np.float32)
        self.m_i = np.zeros((env.size, env.cap), dtype=np.float32)
        ddr = json.loads(DDR_PARAMS_PATH.read_text())
        self.goal_weight = ddr["goal_weight"]
        self.goal_ramp = ddr["goal_ramp_m"]
        super().__init__(env)

    def _begin_slot(self, env, i, s, *, bump_life=True):
        super()._begin_slot(env, i, s, bump_life=bump_life)
        delta = float(self.start_dist[i,s]) - env.cfg["goal_radius"]
        self.m_i[i,s] = self.goal_weight * min(1., max(0., delta / self.goal_ramp))

    def observe_and_commit(self, env, actions_all, step_out, replay, ep_log, world_steps):
        i, s = np.nonzero(step_out["step_mask"])
        self.r_goal[i,s,self.length[i,s]+1] = step_out["reward_terms"]["goal"][i,s]
        return super().observe_and_commit(env, actions_all, step_out, replay, ep_log, world_steps)

    def _commit_slot(self, i, s, replay, ep_log, world_steps, **kwargs):
        sink = _GoalSink(replay, self.r_goal[i,s], self.m_i[i,s])
        return super()._commit_slot(i, s, sink, ep_log, world_steps, **kwargs)

    def save(self):
        return dict(**super().save(), r_goal=self.r_goal.copy(), m_i=self.m_i.copy())

    def restore(self, state):
        super().restore(state)
        self.r_goal[:] = state["r_goal"]
        self.m_i[:] = state["m_i"]


def _outcome(td):
    # State row j owns action/event row j+1. Include the first accident action,
    # even if the native vehicle reached the goal in that same frame.
    failures = td["event"].nonzero()
    if failures.numel():
        n = int(failures[0,0])
        label = torch.full((n,), 89 + int(td["event"][n]), dtype=torch.long)
    else:
        n = len(td)-1
        label = (torch.arange(n-1, -1, -1) if td["terminated"][-1]
                 else torch.full((n,), 92, dtype=torch.long))
    obs = torch.cat((td["obs"][:n], td["condition"][:n], td["task_clock"][:n]), -1)
    ticks = td["collection_world_step"]
    return obs, td["action"][1:n+1].clone(), label, int(ticks[-1]), int(ticks[1:n+1].sum())


class Replay(TaskReplay):
    def __init__(self, cfg, recent_rows, total_steps, group, *, device=None):
        super().__init__(cfg, recent_rows, total_steps, device=device)
        self.group = group
        self.queue = deque()
        self.counts = Counter()

    def add(self, td):
        # clean[j] is the accident history through transition j, before action j+1.
        td["clean"] = td["event"].cumsum(0) == 0
        super().add(td)
        ticks = td["collection_world_step"]
        if int(ticks[0]) < WARMUP_WORLD_STEPS:
            self.counts["crossing" if int(ticks[-1]) > WARMUP_WORLD_STEPS else "warmup"] += 1
            return
        self.counts["formal"] += 1
        if self.group in ("C", "D"):
            self.queue.append(_outcome(td))

    def _prepare_batch(self, td):
        obs, action, reward, packed, task = super()._prepare_batch(td)
        task_labels = torch.stack((td["r_goal"][1:], td["clean"][:-1], td["m_i"][:-1],
                                   td["native_event"][1:], td["clean"][1:]), -1)
        packed = torch.cat((packed, task_labels.to(obs.device, non_blocking=True)), -1)
        return obs, action, reward, packed, task

    def pop_outcome(self, world_steps, remaining_updates):
        """Spread a vector tick's completed lives across its existing update slots."""
        self.counts["updates"] += 1
        if not self.queue:
            return None
        count = (len(self.queue) + remaining_updates - 1) // remaining_updates
        obs, actions, labels, completed, action_times = zip(*(self.queue.popleft() for _ in range(count)))
        weights = torch.cat([torch.full((len(y),), 1. / (count*len(y)), dtype=torch.float32)
                             for y in labels])
        self.counts.update(vehicles=count, actions=len(weights), supervised_updates=1,
                           completion_delay=count*world_steps-sum(completed),
                           action_delay=len(weights)*world_steps-sum(action_times),
                           update_delay=count*(self.cfg.drive_envs-remaining_updates))
        return torch.cat(obs), torch.cat(actions), torch.cat(labels), weights

    def supervision_summary(self):
        c = self.counts
        u, v, n = c["supervised_updates"], c["vehicles"], c["actions"]
        return dict(formal_completed_vehicles=c["formal"], excluded_warmup=c["warmup"],
                    excluded_crossing=c["crossing"], supervised_vehicles=v, supervised_actions=n,
                    updates=c["updates"], supervised_updates=u,
                    supervised_update_fraction=u/c["updates"] if c["updates"] else 0.,
                    mean_vehicles_per_supervised_update=v/u if u else None,
                    mean_actions_per_supervised_update=n/u if u else None,
                    pending_vehicles=len(self.queue),
                    mean_completion_delay_world_steps=c["completion_delay"]/v if v else None,
                    mean_completion_delay_updates=c["update_delay"]/v if v else None,
                    mean_action_delay_world_steps=c["action_delay"]/n if n else None)

    def save_state(self):
        return dict(**super().save_state(), cv7_group=self.group,
                    outcome_queue=list(self.queue), outcome_counts=dict(self.counts))

    def restore(self, state):
        if self.group != state["cv7_group"]:
            raise ValueError("C_v7 outcome group mismatch")
        super().restore(state)
        self.queue = deque(state["outcome_queue"])
        self.counts = Counter(state["outcome_counts"])
