"""First-life training reward with one penalty per contiguous native accident event."""
import json
from pathlib import Path
import sys

import numpy as np

SELFPLAY = Path(__file__).resolve().parents[1]
for path in (SELFPLAY, SELFPLAY / "C_v3_a_first_life"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from common_sp import PROJECT_ROOT
from first_life import FirstLifeCollector
from trainer.pufferdrive import write_jsonl


with (PROJECT_ROOT / "tdmpc2/envs/ddr_v1.json").open() as _config:
    _ddr = json.load(_config)
COLLISION_WEIGHT = float(_ddr["collision_weight"])
OFFROAD_WEIGHT = float(_ddr["offroad_weight"])


def event_based_ddr(reward, event):
    """Work on the complete private trajectory, not Replay windows. Row zero stays untouched."""
    if len(reward.shape) != 1 or reward.shape != event.shape or event[0] != 0:
        raise ValueError("Expected aligned (T+1,) reward and event rows with a zero event placeholder")
    cur, prev = event[1:], event[:-1]
    out = reward.copy() if isinstance(reward, np.ndarray) else reward.clone()
    out[1:] += COLLISION_WEIGHT * ((cur == 1) & (prev == 1))
    out[1:] += OFFROAD_WEIGHT * ((cur == 2) & (prev == 2))
    return out


class _ReplayWithEventReward:
    """Intercept only the private TensorDict constructed by the standard collector."""
    def __init__(self, replay):
        self.replay = replay

    @property
    def num_eps(self):
        return self.replay.num_eps

    def add(self, trajectory):
        trajectory["reward"] = event_based_ddr(trajectory["reward"], trajectory["event"])
        self.return_v2 = float(trajectory["reward"][1:].double().sum())
        self.replay.add(trajectory)


class EventRewardCollector(FirstLifeCollector):
    def __init__(self, env, *, collect_mode="all"):
        super().__init__(env, collect_mode=collect_mode)
        self.reward_totals = dict(episodes=0, ddr_v1=0., ddr_v2=0., collision_frames=0,
                                  offroad_frames=0, collision_events=0, offroad_events=0)

    def _commit_slot(self, i, s, replay, ep_log, world_steps, *, end_stats=None, replaced=False):
        length = int(self.length[i, s])
        if self.scene_life[i, s] != 1 or not length:
            return super()._commit_slot(i, s, replay, None, world_steps, end_stats=end_stats, replaced=replaced)
        episode_index = replay.num_eps
        sink = _ReplayWithEventReward(replay)
        wrote = super()._commit_slot(i, s, sink, None, world_steps, end_stats=end_stats, replaced=replaced)
        if not wrote:
            raise RuntimeError("A complete first-life trajectory did not reach Replay")
        ev = self.event[i, s, :length + 1]
        collisions = int(self.collisions[i, s])
        offroads = int(self.offroad[i, s])
        starts = ev[1:] != ev[:-1]
        collision_events = int(np.count_nonzero(starts & (ev[1:] == 1)))
        offroad_events = int(np.count_nonzero(starts & (ev[1:] == 2)))
        original = float(self.returns_ddr[i, s])
        sums = dict(episodes=1, ddr_v1=original, ddr_v2=sink.return_v2, collision_frames=collisions,
                    offroad_frames=offroads, collision_events=collision_events, offroad_events=offroad_events)
        for key, value in sums.items():
            self.reward_totals[key] += value
        if ep_log is not None:
            terminated = bool(self.term[i, s, length])
            reached = bool(end_stats["reached"]) if end_stats is not None else terminated
            start_distance = float(self.start_dist[i, s])
            distance = float(end_stats["distance"]) if end_stats is not None else None
            route = 1.0 if reached else (float(np.clip(1 - distance/max(start_distance, 1e-6), 0, 1)) if distance is not None else None)
            write_jsonl(ep_log, dict(
                world_steps=int(world_steps), env_id=int(i), agent_slot=int(s), life_id=int(self.life_id[i, s]),
                map_id=int(self.map_id[i, s]), track_id=int(self.track_id[i, s]), is_target=bool(self.is_target_life[i, s]),
                replay_episode=episode_index, episode_length=length, success=reached,
                safe_success=bool(reached and not (collisions or offroads)), collision_rate=bool(collisions),
                offroad_rate=bool(offroads), collision_steps=collisions, offroad_steps=offroads,
                collision_events=collision_events, offroad_events=offroad_events, episode_cost=collisions+offroads,
                route_completion=route, average_speed=float(self.speeds[i, s] / length),
                initial_goal_distance=start_distance, end_goal_distance=distance,
                ddr_episode_return=original, ddr_v1_episode_return=original, ddr_v2_episode_return=sink.return_v2,
                native_episode_return=float(self.returns_native[i, s]),
                terminated=terminated, truncated=bool(self.trunc[i, s, length]), outer_map_replacement=bool(replaced)))
        return True

    def lifecycle_summary(self, updates=0):
        summary = super().lifecycle_summary(updates)
        sums = self.reward_totals.copy()
        n = sums["episodes"]
        sums["ddr_v1_episode_return_mean"] = sums["ddr_v1"]/n if n else None
        sums["ddr_v2_episode_return_mean"] = sums["ddr_v2"]/n if n else None
        summary["first_life_reward_totals"] = sums
        return summary

    def save(self):
        state = super().save()
        state["first_life_reward_totals"] = self.reward_totals.copy()
        return state

    def restore(self, state):
        super().restore(state)
        self.reward_totals = state["first_life_reward_totals"].copy()


def verify_event_reward():
    """Synthetic full-lifecycle sequences and pre-existing C_v3-A first-life evaluation records."""
    import csv
    import torch
    from common_sp import atomic_write_json
    base = Path(__file__).resolve().parent
    reports = []
    sequences = [([0,1,1,1,0,1,2,2,0], [0,1,0,0,0,1,1,0,0]),
                 ([0,2,2,1,2,0,2], [0,2,0,1,2,0,2]),
                 ([0,0,0], [0,0,0]), ([0,1], [0,1])]
    for events, beginnings in sequences:
        ev = np.array(events, dtype=np.uint8)
        begin = np.array(beginnings, dtype=np.uint8)
        reward = np.linspace(0, 1, len(ev), dtype=np.float32)
        reward[0] = np.nan
        original = reward - np.float32(COLLISION_WEIGHT)*(ev == 1) - np.float32(OFFROAD_WEIGHT)*(ev == 2)
        expected = reward - np.float32(COLLISION_WEIGHT)*(begin == 1) - np.float32(OFFROAD_WEIGHT)*(begin == 2)
        original_copy = original.copy()
        a = event_based_ddr(original, ev)
        b = event_based_ddr(torch.from_numpy(original), torch.from_numpy(ev)).numpy()
        np.testing.assert_allclose(a, expected, atol=1e-7, rtol=0, equal_nan=True)
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=0, equal_nan=True)
        np.testing.assert_array_equal(original, original_copy)
        np.testing.assert_array_equal(ev, events)
        reports.append(dict(events=events, independent_event_types=beginnings,
                            cost_per_transition=(ev[1:] != 0).astype(int).tolist(),
                            direct_reward_penalties=(-COLLISION_WEIGHT*(begin[1:] == 1)-OFFROAD_WEIGHT*(begin[1:] == 2)).tolist()))
    historical = []
    for step, expected in [(50000,.2171),(100000,.2903),(150000,.2301),(200000,.2228)]:
        file = base.parent / "C_v3_a_first_life/evaluations" / f"C_v3_{step}" / "homo_actor_all_vehicles.csv"
        with file.open() as f:
            rows = list(csv.DictReader(f))
        n=len(rows)
        assert n==1802
        sumed = {key:sum(int(r[key]) for r in rows) for key in ("collision_steps","offroad_steps","collision_events","offroad_events")}
        original = np.mean([float(r["ddr_episode_return"]) for r in rows])
        revised = original + (COLLISION_WEIGHT*(sumed["collision_steps"]-sumed["collision_events"])
                              +OFFROAD_WEIGHT*(sumed["offroad_steps"]-sumed["offroad_events"]))/n
        if abs(revised-expected) > 0.000050001:
            raise AssertionError((step,revised,expected))
        historical.append(dict(step=step,n=n,ddr_v1=original,ddr_v2=revised,reference_4dp=expected,**sumed))
    atomic_write_json(base / "checks/event_reward.json",
                      dict(collision_weight=COLLISION_WEIGHT,offroad_weight=OFFROAD_WEIGHT,
                           synthetic=reports, first_life_historical=historical))
    return historical


if __name__ == "__main__":
    print(verify_event_reward())
