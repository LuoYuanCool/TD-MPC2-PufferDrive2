"""Keep the native self-play stream intact, but only write each slot's first life to Replay."""
from copy import deepcopy

import numpy as np

from collector import MultiAgentCollector
from cost_budget import GAMMA, HORIZON, cost_to_go, event_cost, windows


class FirstLifeCollector(MultiAgentCollector):
    groups = ("first", "second", "third_plus")

    def __init__(self, env, *, collect_mode="all"):
        if collect_mode != "all":
            raise ValueError("C_v3-A requires all controlled vehicles")
        shape = (env.size, env.cap)
        self.scene_life = np.zeros(shape, dtype=np.int32)
        self.previous_missed = np.zeros(shape, dtype=bool)
        self.missed_this_life = np.zeros(shape, dtype=bool)
        self.observed_steps = np.zeros(3, dtype=np.int64)
        self.episodes_by_life = np.zeros(3, dtype=np.int64)
        self.completed_steps = np.zeros(3, dtype=np.int64)
        self.eligible_by_life = np.zeros(3, dtype=np.int64)
        self.missed_goal = dict(entries=0, steps=0, speed_eligible_steps=0, affected_lifecycles=0)
        self.warmup_active = True
        self.warmup_sums = np.zeros(3, dtype=np.float64)
        self.warmup_eligible = np.zeros(3, dtype=np.int64)
        super().__init__(env, collect_mode=collect_mode)

    def _begin_slot(self, env, i, s, *, bump_life=True):
        super()._begin_slot(env, i, s, bump_life=bump_life)
        self.previous_missed[i, s] = False
        self.missed_this_life[i, s] = False
        if not env.active_mask[i, s]:
            self.scene_life[i, s] = 0
            return
        tag = self.obs[i, s, 0, 6]
        if tag == 0:
            self.scene_life[i, s] = 1
        elif tag == 1 and self.scene_life[i, s] >= 1:
            self.scene_life[i, s] += 1
        else:
            raise RuntimeError(f"Inconsistent classic respawn flag {tag}, slot {(i,s)}, previous life {self.scene_life[i,s]}")

    def observe_and_commit(self, env, actions_all, step_out, replay, ep_log, world_steps):
        mask = step_out["step_mask"]
        ordinal = np.minimum(self.scene_life[mask], 3)
        if np.any(ordinal < 1):
            raise RuntimeError("Active native slot has no lifecycle")
        self.observed_steps += np.bincount(ordinal, minlength=4)[1:]
        # Native bridge captures the outgoing observation before respawn or global reset.
        if not np.array_equal(step_out["next_obs_all"][:, :, 6][mask], ordinal > 1):
            raise RuntimeError("Outgoing native observation crosses a lifecycle boundary")
        missed = (mask & (self.scene_life >= 3) & (env.stats_all["distance"] < env.cfg["goal_radius"])
                  & ~step_out["reached"].astype(bool))
        self.missed_goal["entries"] += int(np.count_nonzero(missed & ~self.previous_missed))
        self.missed_goal["steps"] += int(missed.sum())
        self.missed_goal["speed_eligible_steps"] += int(np.count_nonzero(missed & (env.stats_all["speed"] <= env.cfg["goal_speed"])))
        self.missed_goal["affected_lifecycles"] += int(np.count_nonzero(missed & ~self.missed_this_life))
        self.previous_missed[mask] = missed[mask]
        self.missed_this_life |= missed
        return super().observe_and_commit(env, actions_all, step_out, replay, ep_log, world_steps)

    def _commit_slot(self, i, s, replay, ep_log, world_steps, *, end_stats=None, replaced=False):
        length = int(self.length[i, s])
        if not length:
            return False
        group = min(int(self.scene_life[i, s]), 3) - 1
        if group < 0:
            raise RuntimeError("Missing lifecycle for completed trajectory")
        self.episodes_by_life[group] += 1
        self.completed_steps[group] += length
        if length >= HORIZON:
            self.eligible_by_life[group] += 1
            if self.warmup_active:
                # Row zero is an initial observation. Event rows 1..length belong to outgoing steps.
                g = cost_to_go(event_cost(self.event[i, s, 1:length + 1]), gamma=GAMMA)
                self.warmup_sums[group] += float(windows(g, horizon=HORIZON).mean())
                self.warmup_eligible[group] += 1
        if group:
            return False
        return super()._commit_slot(i, s, replay, ep_log, world_steps, end_stats=end_stats, replaced=replaced)

    def warmup_costs(self):
        groups = {}
        for name, index in [("first", [0]), ("second", [1]), ("third_plus", [2]),
                            ("respawn", [1, 2]), ("all", [0, 1, 2])]:
            n = int(self.warmup_eligible[index].sum())
            groups[name] = dict(eligible_episodes=n, c_emp=float(self.warmup_sums[index].sum() / n) if n else None)
        return dict(lifecycle_costs=groups, **{f"c_emp_{key}": groups[key]["c_emp"] for key in ("first", "respawn", "all")})

    def warmup_budget(self, replay):
        from C_v2_pid_curriculum.train_cv2 import compute_replay_c_emp
        actual = compute_replay_c_emp(replay)
        estimates = self.warmup_costs()
        first = estimates["lifecycle_costs"]["first"]
        if first["eligible_episodes"] != actual["eligible_episodes"] or not np.isclose(
            first["c_emp"], actual["c_emp_adopted"], rtol=1e-10, atol=1e-12
        ):
            raise RuntimeError(f"First-life budget does not match actual Replay: {first} vs {actual}")
        self.warmup_active = False
        return {**actual, **estimates}

    def lifecycle_summary(self, updates=0):
        stats = {}
        for name, indexes in [("first", [0]), ("second", [1]), ("third_plus", [2]), ("respawn", [1, 2])]:
            n = int(self.episodes_by_life[indexes].sum())
            n_steps = int(self.completed_steps[indexes].sum())
            stats[name] = dict(completed_trajectories=n, completed_transitions=n_steps,
                               observed_transitions=int(self.observed_steps[indexes].sum()),
                               eligible_trajectories=int(self.eligible_by_life[indexes].sum()),
                               mean_completed_length=n_steps / n if n else None)
        wrote = self.total_committed_transitions
        if wrote != stats["first"]["completed_transitions"]:
            raise RuntimeError("First-life Replay accounting mismatch")
        return dict(by_life=stats, replay_transitions=wrote, replay_trajectories=self.total_committed_trajectories,
                    gradient_updates_per_replay_transition=updates / wrote if wrote else None,
                    third_plus_inside_goal_without_reach=self.missed_goal.copy())

    def save(self):
        state = super().save()
        state["first_life"] = {k: deepcopy(getattr(self, k)) for k in (
            "scene_life", "previous_missed", "missed_this_life", "observed_steps", "episodes_by_life",
            "completed_steps", "eligible_by_life", "missed_goal", "warmup_active", "warmup_sums", "warmup_eligible")}
        return state

    def restore(self, state):
        super().restore(state)
        for k, value in state["first_life"].items():
            setattr(self, k, deepcopy(value))
