"""Fixed-scene evaluation with per-vehicle, pre-respawn first-life measurements."""
import argparse
import csv
from functools import partial
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))

import evaluate_tracks as original
import all_agents_env as bridge
from common_sp import atomic_write_json, read_json

LOW_SPEED_MPS = 1.0
GOAL_RADIUS_M = 2.0


def measure_bridge(tmp):
    """Use an observation-only hook in a private native build, without changing simulation code."""
    for name in ('ddr_bridge_all.c', 'native_hooks_all.h'):
        shutil.copyfile(bridge.BRIDGE_DIR / name, tmp / name)
    source = (bridge.BRIDGE_DIR / "ddr_hook_all.h").read_text()
    anchor = "    check[1] = distance;"
    if source.count(anchor) != 1:
        raise RuntimeError("Per-slot pre-respawn DDR hook could not be located")
    # checks[2] is otherwise a life-start diagnostic unused by the evaluator.
    hook = anchor + "\n    check[2] = hypotf(ego->x - w->befores[slot].x, ego->y - w->befores[slot].y);"
    (tmp / "ddr_hook_all.h").write_text(source.replace(anchor, hook))


class MeasuredBatch(bridge.AllAgentsDenseBatch):
    def __init__(self, *args, histories, **kwargs):
        super().__init__(*args, **kwargs)
        self.measure_open = self.active_mask.astype(bool).copy()
        self.records = {}
        for i, slot in zip(*np.nonzero(self.measure_open)):
            key = int(self.maps[i]), int(slot)
            if key in histories:
                raise ValueError(f"Repeated first-life map and slot {key}")
            ident = self.slot_identity(i, slot)
            record = (ident, float(self.cfg['dt']), [])
            histories[key] = self.records[i, slot] = record

    def _finish_step(self, env_enabled):
        out = super()._finish_step(env_enabled)
        active = self.measure_open & out["step_mask"]
        for i, slot in zip(*np.nonzero(active)):
            st = self.stats_all[i, slot]
            distance = float(self.checks[i, slot, 1])
            displacement = float(self.checks[i, slot, 2])
            self.records[i, slot][2].append((distance, displacement, float(st["speed"]), int(out["events"][i, slot])))
        self.measure_open &= ~(active & (out["terminated"] | out["truncated"]))
        return out


def augment_row(row, record):
    ident, dt, frames = record
    if (ident['scenario_id'], ident['track_id']) != (row['scenario_id'], row['track_id']):
        raise ValueError(f"Initial vehicle identity changed on {ident}")
    length = row['episode_length']
    if len(frames) < length or (len(frames) != length and not row["numeric_failure"]):
        raise ValueError(f"First-life length disagreement for {ident}")
    frames = np.asarray(frames[:length], dtype=np.float64).reshape((-1, 4))
    if not np.isfinite(frames).all():
        raise ValueError(f"Nonfinite native measurements for {ident}")
    d, travel, speed, event = frames.T
    if np.any(travel < 0.0):
        raise ValueError("Negative measured displacement")
    if int((event == 1).sum()) != row["collision_steps"] or int((event == 2).sum()) != row["offroad_steps"]:
        raise ValueError("Cumulative events disagree with historical evaluator")
    start = row["start_goal_distance"]
    distances = np.r_[start, d]
    closest = float(distances.min())
    previous = np.r_[0, event][:-1]
    ring = (d >= GOAL_RADIUS_M) & (d < 3.0)
    near = d < 3.0
    if length and not row["numeric_failure"]:
        if abs(row["end_goal_distance"] - d[-1]) > 1.e-4:
            raise ValueError(f"Goal distance changed between native observers for {ident}")
    return dict(row, distance_m=float(travel.sum()), collision_events=int(((event == 1) & (previous != 1)).sum()),
                offroad_events=int(((event == 2) & (previous != 2)).sum()), min_goal_distance=closest,
                entered_5m=bool(closest < 5.0), entered_3m=bool(closest < 3.0),
                first_within_5m_tick=int(np.argmax(distances < 5.0)) if closest < 5.0 else None,
                first_within_3m_tick=int(np.argmax(distances < 3.0)) if closest < 3.0 else None,
                timeout_2_3m=bool(row["timeout_rate"] and GOAL_RADIUS_M <= row['end_goal_distance'] < 3.0),
                frames_2_3m=int(ring.sum()), speed_sum_2_3m=float(speed[ring].sum()),
                mean_speed_2_3m=float(speed[ring].mean()) if ring.any() else None,
                near_low_speed_seconds=float(dt * ((speed < LOW_SPEED_MPS) & near).sum()))


def summarize_first_lives(rows):
    def total(k):
        return sum(r[k] for r in rows)
    n = len(rows)
    n3 = total("entered_3m")
    n3goal = sum(r["entered_3m"] and r["success"] for r in rows)
    km = total("distance_m") / 1000.
    coll = total("collision_events")
    off = total("offroad_events")
    frames = total("frames_2_3m")
    dwell = total("near_low_speed_seconds")
    final_dist = np.asarray([r["end_goal_distance"] for r in rows])
    min_dist = np.asarray([r["min_goal_distance"] for r in rows])
    return dict(n_vehicles=n, n_reached=total("success"), n_safe_success=total("safe_success"),
                n_dnf=total("dnf_rate"), dnf_rate=total("dnf_rate") / n, distance_km=km,
                n_collision=total("collision_rate"), n_offroad=total("offroad_rate"), n_timeout=total("timeout_rate"),
                collision_events=coll, offroad_events=off, collisions_per_km=coll / km if km else None,
                offroads_per_km=off / km if km else None, n_entered_5m=total("entered_5m"),
                n_entered_3m=n3, n_entered_3m_and_reached=n3goal,
                near_goal_completion_rate=n3goal / n3 if n3 else None,
                n_timeout_2_3m=total("timeout_2_3m"), frames_2_3m=frames,
                mean_speed_2_3m=total("speed_sum_2_3m") / frames if frames else None,
                near_low_speed_seconds_total=dwell, near_low_speed_seconds_mean=dwell / n,
                near_low_speed_seconds_mean_per_entrant=dwell / n3 if n3 else None,
                mean_end_goal_distance=float(final_dist.mean()), median_end_goal_distance=float(np.median(final_dist)),
                mean_min_goal_distance=float(min_dist.mean()), median_min_goal_distance=float(np.median(min_dist)))


def run(group, step, track):
    label = f"C_v{3 if group == 'cv3' else 2}_{step}"
    out_dir = HERE / "evaluations" / label
    out_dir.mkdir(parents=True, exist_ok=True)
    result = out_dir / f"{track}.json"
    target_csv = out_dir / f"{track}_per_scene.csv"
    all_csv = out_dir / f"{track}_all_vehicles.csv"
    if result.exists():
        if "first_life_behavior" not in read_json(result) or not (target_csv.exists() and all_csv.exists()):
            raise RuntimeError(f"Incomplete previously published metrics at {result}")
        return
    checkpoint_root = HERE if group == "cv3" else PARENT / "C_v2_pid_curriculum"
    ckpt = checkpoint_root / "checkpoints" / f"step-{step:08d}.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    behavior = {}
    rows = []
    histories = {}
    base_aggregate = original.aggregate_all_agents

    def aggregate(vehicles):
        base = base_aggregate(vehicles)
        rows.extend(augment_row(r, histories[(r["map_id"], r["agent_slot"])]) for r in vehicles)
        if len(rows) != 1802 or len(histories) != len(rows):
            raise ValueError(f"Unexpected first-life controlled vehicle denominator: {len(rows)}, {len(histories)}")
        behavior['all'] = summarize_first_lives(rows)
        behavior['outside'] = summarize_first_lives([r for r in rows if not r["starts_inside_goal_radius"]])
        behavior['inside'] = summarize_first_lives([r for r in rows if r["starts_inside_goal_radius"]])
        behavior["definitions"] = {
            "lifecycle": "Initial valid controlled vehicles until first reached or native horizon, including last move.",
            "distance": "Sum of native Euclidean xy displacement between pre-motion and post-motion before respawn.",
            "event": "Rising edges of vehicle collision or offroad state separately; contiguous frames count once.",
            "goal_regions": "Initial and observed pre-respawn distances. Within 3m and 5m use strict <; ring [2,3).",
            "speed": "Mean of post-motion native speeds over all frames in [2,3) m, weighted per frame.",
            "near_low_speed_seconds": "Sum native dt with post-motion distance <3 m and speed <1 m/s; per-entrant mean includes initial occupants.",
            "dnf": "Neither arrival nor collision nor offroad in first life.",
        }
        return {**base, **behavior["all"]}

    with TemporaryDirectory(prefix="cv3_path_bridge_") as native_tmp, TemporaryDirectory(dir=out_dir) as staged:
        temp_result = Path(staged) / result.name
        measure_bridge(Path(native_tmp))
        # Production CLI isolates each eval invocation; remove any earlier cached bridge in this process.
        bridge.bridge_all.cache_clear()
        with patch.object(bridge, "BRIDGE_DIR", Path(native_tmp)), \
             patch.object(original, "AllAgentsDenseBatch", partial(MeasuredBatch, histories=histories)), \
             patch.object(original, "aggregate_all_agents", aggregate):
            original.evaluate_track(label, ckpt, track, temp_result)
        data = read_json(temp_result)
        data["first_life_behavior"] = behavior
        if group == "cv2":
            historical = read_json(checkpoint_root / "evaluations" / label / result.name)
            count_keys = ("n_vehicles", "n_reached", "n_safe_success", "n_collision", "n_offroad", "n_timeout")
            data["cv2_reproduction"] = {k: [historical['all_agents'][k], data['all_agents'][k]] for k in count_keys}
            data["cv2_scene_counts_identical"] = historical["scene_all_agents"] == data["scene_all_agents"]
        all_tmp = Path(staged) / all_csv.name
        with all_tmp.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        all_tmp.replace(all_csv)
        temp_result.with_suffix(".csv").replace(target_csv)
        atomic_write_json(result, data)
        print(f"[CV3 eval] {label} {track}: {result}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=("cv3", "cv2"), default="cv3")
    p.add_argument("--step", type=int, required=True, choices=(50000, 100000, 150000, 200000))
    p.add_argument("--track", choices=original.ALL_TRACKS, default="homo_actor")
    args = p.parse_args()
    run(args.group, args.step, args.track)
