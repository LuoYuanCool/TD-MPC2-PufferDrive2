"""Independent per-agent lifecycle trajectory collector keyed by (env_id, agent_slot, life_id)."""
import numpy as np
import torch
from tensordict import TensorDict

from common_sp import add_readonly_sys_paths

add_readonly_sys_paths()
from trainer.pufferdrive import write_jsonl


class MultiAgentCollector:
    """Tracks independent single-vehicle trajectories across all active slots without cross-car mixing.

    - Sequence alignment strictly matches CostReplay / BatchedReplay:
        obs[0] = initial observation
        action[1..end-1], reward[1..end-1], terminated[1..end-1], truncated[1..end-1], event[1..end-1]
        action[0] = NaN, reward[0] = NaN, terminated[0] = NaN, truncated[0] = False, event[0] = 0
    - Per-vehicle independent cost is computed inside CostReplay.add from `event in {1, 2}` (never summed across cars).
    - `collect_mode='all'` writes every active vehicle's completed lifecycle to `replay`;
      `collect_mode='target_only'` writes only the target vehicle's completed lifecycle to `replay`.
    """

    def __init__(self, env, *, collect_mode: str = "all"):
        assert collect_mode in ("all", "target_only")
        self.collect_mode = collect_mode
        self.size = env.size
        self.cap = env.cap
        self.max_len = env.max_steps + 1
        self.width = env.width

        shape = (self.size, self.cap, self.max_len)
        self.obs = np.zeros((*shape, self.width), dtype=np.float32)
        self.actions = np.full((*shape, 2), np.nan, dtype=np.float32)
        self.rewards = np.full(shape, np.nan, dtype=np.float32)
        self.term = np.full(shape, np.nan, dtype=np.float32)
        self.trunc = np.zeros(shape, dtype=np.bool_)
        self.event = np.zeros(shape, dtype=np.uint8)

        self.length = np.zeros((self.size, self.cap), dtype=np.int32)
        self.life_id = np.zeros((self.size, self.cap), dtype=np.int64)
        self.collisions = np.zeros((self.size, self.cap), dtype=np.int32)
        self.offroad = np.zeros((self.size, self.cap), dtype=np.int32)
        self.returns_ddr = np.zeros((self.size, self.cap), dtype=np.float64)
        self.returns_native = np.zeros((self.size, self.cap), dtype=np.float64)
        self.speeds = np.zeros((self.size, self.cap), dtype=np.float64)
        self.start_dist = np.zeros((self.size, self.cap), dtype=np.float32)
        self.track_id = np.zeros((self.size, self.cap), dtype=np.int32)
        self.map_id = np.zeros((self.size, self.cap), dtype=np.int32)
        self.is_target_life = np.zeros((self.size, self.cap), dtype=np.bool_)

        self.total_committed_trajectories = 0
        self.total_committed_transitions = 0
        self.total_target_trajectories = 0
        self.total_target_cost_steps = 0
        self.total_all_cost_steps = 0

        for i in range(self.size):
            self._init_env_slots(env, i, bump_life=False)

    def _begin_slot(self, env, i: int, s: int, *, bump_life: bool = True):
        if bump_life:
            self.life_id[i, s] += 1
        self.length[i, s] = 0
        self.collisions[i, s] = 0
        self.offroad[i, s] = 0
        self.returns_ddr[i, s] = 0.0
        self.returns_native[i, s] = 0.0
        self.speeds[i, s] = 0.0
        # Reset index 0 placeholders cleanly
        self.actions[i, s, 0] = np.nan
        self.rewards[i, s, 0] = np.nan
        self.term[i, s, 0] = np.nan
        self.trunc[i, s, 0] = False
        self.event[i, s, 0] = 0
        if env.active_mask[i, s]:
            self.obs[i, s, 0] = env.obs_all[i, s]
            self.start_dist[i, s] = float(env.init_distances[i, s])
            self.track_id[i, s] = int(env.track_ids[i, s])
            self.map_id[i, s] = int(env.maps[i])
            self.is_target_life[i, s] = (s == int(env.targets[i]))
        else:
            self.obs[i, s, 0] = 0.0
            self.start_dist[i, s] = 0.0
            self.track_id[i, s] = 0
            self.map_id[i, s] = int(env.maps[i])
            self.is_target_life[i, s] = False

    def _init_env_slots(self, env, i: int, *, bump_life: bool = True):
        for s in range(self.cap):
            self._begin_slot(env, i, s, bump_life=bump_life)

    def _commit_slot(self, i: int, s: int, replay, ep_log, world_steps: int, *, end_stats=None, replaced: bool = False):
        cur_len = int(self.length[i, s])
        end = cur_len + 1
        if end < 2:
            return False
        hit = int(self.collisions[i, s])
        off = int(self.offroad[i, s])
        clean = (hit == 0) and (off == 0)

        traj = {
            "obs": torch.from_numpy(self.obs[i, s, :end].copy()),
            "action": torch.from_numpy(self.actions[i, s, :end].copy()),
            "reward": torch.from_numpy(self.rewards[i, s, :end].copy()),
            "terminated": torch.from_numpy(self.term[i, s, :end].copy()),
            "truncated": torch.from_numpy(self.trunc[i, s, :end].copy()),
            "event": torch.from_numpy(self.event[i, s, :end].copy()),
            "initial_goal_distance": torch.full((end,), float(self.start_dist[i, s]), dtype=torch.float32),
            "clean_goal": torch.full((end,), bool(clean), dtype=torch.bool),
        }
        td = TensorDict(traj, batch_size=(end,))
        is_tgt = bool(self.is_target_life[i, s])
        should_write = (self.collect_mode == "all") or is_tgt
        ep_idx = None
        if should_write:
            ep_idx = replay.num_eps
            replay.add(td)
            self.total_committed_trajectories += 1
            self.total_committed_transitions += cur_len
        if is_tgt:
            self.total_target_trajectories += 1

        if ep_log is not None and (is_tgt or self.collect_mode == "all"):
            term_flag = bool(self.term[i, s, cur_len] > 0.5)
            trunc_flag = bool(self.trunc[i, s, cur_len])
            dist_end = float(end_stats["distance"]) if end_stats is not None else 0.0
            reached_flag = bool(end_stats["reached"]) if end_stats is not None else term_flag
            sd = float(self.start_dist[i, s])
            route = 1.0 if reached_flag else float(np.clip(1.0 - dist_end / max(sd, 1e-6), 0.0, 1.0))
            if is_tgt:
                write_jsonl(
                    ep_log,
                    dict(
                        world_steps=int(world_steps),
                        env_id=int(i),
                        agent_slot=int(s),
                        life_id=int(self.life_id[i, s]),
                        map_id=int(self.map_id[i, s]),
                        track_id=int(self.track_id[i, s]),
                        is_target=is_tgt,
                        replay_episode=ep_idx,
                        episode_length=cur_len,
                        success=reached_flag,
                        safe_success=bool(reached_flag and clean),
                        collision_rate=bool(hit > 0),
                        offroad_rate=bool(off > 0),
                        collision_steps=hit,
                        offroad_steps=off,
                        episode_cost=hit + off,
                        route_completion=route,
                        average_speed=float(self.speeds[i, s] / max(cur_len, 1)),
                        ddr_episode_return=float(self.returns_ddr[i, s]),
                        native_episode_return=float(self.returns_native[i, s]),
                        terminated=term_flag,
                        truncated=trunc_flag,
                        outer_map_replacement=bool(replaced),
                    ),
                )
        return should_write

    def observe_and_commit(
        self,
        env,
        actions_all: np.ndarray,
        step_out: dict,
        replay,
        ep_log,
        world_steps: int,
    ) -> dict:
        """Record one vector step across all active slots and commit any completed independent lifecycles."""
        step_mask = step_out["step_mask"]
        next_obs_all = step_out["next_obs_all"]
        rewards_ddr = step_out["rewards_ddr"]
        native_rew = step_out["native_reward"]
        terminated = step_out["terminated"]
        truncated = step_out["truncated"]
        events = step_out["events"]
        replaced = step_out["replaced"]

        committed_now = 0
        agent_steps_now = 0
        for i in range(self.size):
            active_slots = np.flatnonzero(step_mask[i])
            if not active_slots.size:
                continue
            for s in active_slots:
                s = int(s)
                pos = int(self.length[i, s]) + 1
                if pos >= self.max_len:
                    raise RuntimeError(f"Trajectory overflow on env={i}, slot={s}, pos={pos}, max_len={self.max_len}")
                self.length[i, s] = pos
                self.obs[i, s, pos] = next_obs_all[i, s]
                self.actions[i, s, pos] = actions_all[i, s]
                self.rewards[i, s, pos] = rewards_ddr[i, s]
                self.term[i, s, pos] = 1.0 if terminated[i, s] else 0.0
                self.trunc[i, s, pos] = bool(truncated[i, s])
                ev = int(events[i, s])
                self.event[i, s, pos] = ev
                self.returns_ddr[i, s] += float(rewards_ddr[i, s])
                self.returns_native[i, s] += float(native_rew[i, s])
                self.speeds[i, s] += float(env.stats_all["speed"][i, s])
                if ev == 1:
                    self.collisions[i, s] += 1
                    self.total_all_cost_steps += 1
                    if self.is_target_life[i, s]:
                        self.total_target_cost_steps += 1
                elif ev == 2:
                    self.offroad[i, s] += 1
                    self.total_all_cost_steps += 1
                    if self.is_target_life[i, s]:
                        self.total_target_cost_steps += 1
                agent_steps_now += 1

                if terminated[i, s] or truncated[i, s]:
                    st = env.stats_all[i, s]
                    if self._commit_slot(i, s, replay, ep_log, world_steps, end_stats=st, replaced=bool(replaced[i])):
                        committed_now += 1
                    if not replaced[i]:
                        # Only reset THIS slot's trajectory; other vehicles in env i keep running undisturbed!
                        self._begin_slot(env, i, s, bump_life=True)

            if replaced[i]:
                # Map switched on env i: all old slots were already ended & committed above;
                # now reinitialize ALL slots from the newly opened map!
                self._init_env_slots(env, i, bump_life=True)

        return {"agent_transitions": agent_steps_now, "committed_trajectories": committed_now}

    def flush_truncated_for_smoke(self, replay) -> int:
        """Smoke-test helper (Section VI.2): mark in-flight active trajectories truncated=True and flush to temp Replay."""
        flushed = 0
        for i in range(self.size):
            for s in range(self.cap):
                cur_len = int(self.length[i, s])
                if cur_len >= 1:
                    self.trunc[i, s, cur_len] = True
                    if self._commit_slot(i, s, replay, None, 0, end_stats=None, replaced=False):
                        flushed += 1
                    self.length[i, s] = 0
                    self.life_id[i, s] += 1
        return flushed

    def save(self) -> dict:
        return dict(
            collect_mode=self.collect_mode,
            obs=self.obs.copy(),
            actions=self.actions.copy(),
            rewards=self.rewards.copy(),
            term=self.term.copy(),
            trunc=self.trunc.copy(),
            event=self.event.copy(),
            length=self.length.copy(),
            life_id=self.life_id.copy(),
            collisions=self.collisions.copy(),
            offroad=self.offroad.copy(),
            returns_ddr=self.returns_ddr.copy(),
            returns_native=self.returns_native.copy(),
            speeds=self.speeds.copy(),
            start_dist=self.start_dist.copy(),
            track_id=self.track_id.copy(),
            map_id=self.map_id.copy(),
            is_target_life=self.is_target_life.copy(),
            counters=(
                int(self.total_committed_trajectories),
                int(self.total_committed_transitions),
                int(self.total_target_trajectories),
                int(self.total_target_cost_steps),
                int(self.total_all_cost_steps),
            ),
        )

    def restore(self, state: dict):
        assert state["collect_mode"] == self.collect_mode
        for k in (
            "obs", "actions", "rewards", "term", "trunc", "event",
            "length", "life_id", "collisions", "offroad",
            "returns_ddr", "returns_native", "speeds", "start_dist",
            "track_id", "map_id", "is_target_life",
        ):
            getattr(self, k)[:] = state[k]
        (
            self.total_committed_trajectories,
            self.total_committed_transitions,
            self.total_target_trajectories,
            self.total_target_cost_steps,
            self.total_all_cost_steps,
        ) = state["counters"]
