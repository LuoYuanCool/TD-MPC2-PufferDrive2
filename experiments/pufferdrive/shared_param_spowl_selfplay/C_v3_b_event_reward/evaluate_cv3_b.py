"""Isolated native 256-scene evaluation with shared Actor backgrounds and first-life reward accounting."""
import argparse
import csv
from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
SELFPLAY = HERE.parent
sys.path.insert(0, str(SELFPLAY / "C_v3_a_first_life"))
import evaluate_cv3 as first
import evaluate_tracks as original
import all_agents_env as bridge
from common_sp import atomic_write_json, read_json

GROUPS = {"B1": "B1_event_pid", "B2": "B2_event_no_actor_cost"}
STEPS = (4000, 10000, 20000, 50000, 100000, 150000, 200000)
REWARD_TRACK = "target_reward_mppi_bg_same_actor"
TRACKS = (*original.ALL_TRACKS, REWARD_TRACK)


def first_life_reward(row, params):
    collision_weight = params["collision_weight"]
    offroad_weight = params["offroad_weight"]
    frame_penalty = -(collision_weight * row["collision_steps"] + offroad_weight * row["offroad_steps"])
    event_penalty = -(collision_weight * row["collision_events"] + offroad_weight * row["offroad_events"])
    other = row["ddr_episode_return"] - frame_penalty
    return dict(row, ddr_v1_return=row["ddr_episode_return"], ddr_v2_return=other + event_penalty,
                non_accident_reward=other, frame_accident_penalty=frame_penalty, event_accident_penalty=event_penalty)


def reward_summary(rows):
    def total(key):
        return sum(r[key] for r in rows)
    cc, oc = total("collision_events"), total("offroad_events")
    cf, of = total("collision_steps"), total("offroad_steps")
    return dict(collision_events=cc, offroad_events=oc, collision_frames=cf, offroad_frames=of,
                accident_events=cc+oc, accident_frames=cf+of, frames_per_collision=cf/cc if cc else None,
                frames_per_offroad=of/oc if oc else None, frames_per_event=(cf+of)/(cc+oc) if cc+oc else None,
                **{k: total(k)/len(rows) for k in ("ddr_v1_return", "ddr_v2_return", "non_accident_reward",
                                                    "frame_accident_penalty", "event_accident_penalty")})


def partition(rows):
    return dict(all=rows, outside=[r for r in rows if not r["starts_inside_goal_radius"]],
                inside=[r for r in rows if r["starts_inside_goal_radius"]])


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


REFERENCES = {"A10M":"A_10M","B200K":"B_200000","C1_200K":"C_200000"}


def run(group, step, track, reference=None):
    if reference:
        if track != "homo_actor":
            raise ValueError("Historical supplemental evaluations use homo_actor only")
        historical = read_json(SELFPLAY / "evaluations" / REFERENCES[reference] / "homo_actor.json")
        checkpoint = Path(historical["checkpoint"])
        out_dir = HERE / "reference_evaluations" / reference
    else:
        checkpoint = HERE / GROUPS[group] / "checkpoints" / f"step-{step:08d}.pt"
        out_dir = HERE / GROUPS[group] / "evaluations" / str(step)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = out_dir / f"{track}.json"
    per_scene = out_dir / f"{track}_per_scene.csv"
    per_vehicle = out_dir / f"{track}_all_vehicles.csv"
    if result.exists():
        if per_scene.is_file() and per_vehicle.is_file() and (reference or track != "homo_actor" or (out_dir / "actor_drift.json").exists()):
            return
        raise RuntimeError(f"Published result missing companion output in {out_dir}")
    histories, rows, retained = {}, [], {}
    params = read_json(bridge.DDR_PARAMS_PATH)
    original_aggregate = original.aggregate_all_agents
    original_load = original.create_warmstart_spowl_agent

    def loader(layout, **kwargs):
        agent, cfg, safety, meta = original_load(layout, **kwargs)
        if kwargs["checkpoint_path"] == checkpoint:
            if track == REWARD_TRACK:
                native = agent.step_actions

                def reward_planner(obs, first, *, mode, evaluation):
                    if mode != "full_spowl" or not evaluation:
                        raise RuntimeError("Unexpected target planner invocation")
                    return native(obs, first, mode="reward_mppi", evaluation=True)

                agent.step_actions = reward_planner
            if track == "homo_actor":
                retained["actor"] = agent
        return agent, cfg, safety, meta

    def aggregate(vehicles):
        base = original_aggregate(vehicles)
        rows.extend(first_life_reward(first.augment_row(r, histories[r["map_id"], r["agent_slot"]]), params)
                    for r in vehicles)
        if len(rows) != 1802 or len(histories) != len(rows):
            raise ValueError("Incomplete first-life vehicle set")
        return {**base, **first.summarize_first_lives(rows), **reward_summary(rows)}

    tag = REFERENCES[reference] if reference else f"C_v3_{group}_{step}"
    # Reward MPPI uses the exact same slots, backgrounds, and RNG seeds as target_spowl_bg_same_actor.
    loop_track = "target_spowl_bg_same_actor" if track == REWARD_TRACK else track
    with TemporaryDirectory(prefix="cv3b_observer_") as source, TemporaryDirectory(dir=out_dir) as staged:
        tmp = Path(staged)
        first.measure_bridge(Path(source))
        bridge.bridge_all.cache_clear()
        with patch.object(bridge, "BRIDGE_DIR", Path(source)), \
             patch.object(original, "AllAgentsDenseBatch", partial(first.MeasuredBatch, histories=histories)), \
             patch.object(original, "aggregate_all_agents", aggregate), patch.object(original, "create_warmstart_spowl_agent", loader):
            original.evaluate_track(tag, checkpoint, loop_track, tmp / result.name)
        data = read_json(tmp / result.name)
        data["track"] = track
        if track == REWARD_TRACK:
            choices = data["planning"]["choices"]
            data["planning"] = dict(mode="reward_mppi", choices=choices,
                                    note="Native reward-only batch_plan has no SPOWL AP/ADM gate or confidence intervals.")
        data["first_life_behavior"] = {k: {**first.summarize_first_lives(v), **reward_summary(v)}
                                       for k, v in partition(rows).items()}
        targets = [r for r in rows if r["is_target"]]
        targets_outside = partition(targets)["outside"]
        if (len(targets), len(targets_outside)) != (256, 224):
            raise ValueError("Target split differs from the fixed validation cohort")
        for k, subset in (("target_all", targets), ("target_outside", targets_outside)):
            data[k].update(first.summarize_first_lives(subset), **reward_summary(subset))
        target_keys = {(r["scenario_id"], r["track_id"]): r for r in targets}
        for row in data["scenarios"]:
            measurement = target_keys[row["scenario_id"], row["target_track_id"]]
            row.update({k: v for k, v in measurement.items() if k not in row})
        if reference:
            keys = ("n_vehicles", "n_reached", "n_safe_success", "n_collision", "n_offroad", "n_timeout")
            data["reference_reproduction"] = {k: [historical["all_agents"][k], data["all_agents"][k]] for k in keys}
            data["reference_scene_counts_identical"] = historical["scene_all_agents"] == data["scene_all_agents"]
        if track == "homo_actor" and not reference:
            # Execute only after closed-loop sim has completed to isolate its random states.
            from actor_drift import probe
            probe(retained.pop("actor"), out_dir)
        write_rows(tmp / per_scene.name, data["scenarios"])
        write_rows(tmp / per_vehicle.name, rows)
        (tmp / per_scene.name).replace(per_scene)
        (tmp / per_vehicle.name).replace(per_vehicle)
        atomic_write_json(result, data)
        print(f"[{tag}/{track}] published {result}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--group", choices=GROUPS)
    selection.add_argument("--reference", choices=REFERENCES)
    p.add_argument("--step", type=int, choices=STEPS)
    p.add_argument("--track", choices=TRACKS, default="homo_actor")
    args = p.parse_args()
    if args.group and args.step is None:
        p.error("--step is required with --group")
    run(args.group, args.step, args.track, args.reference)
