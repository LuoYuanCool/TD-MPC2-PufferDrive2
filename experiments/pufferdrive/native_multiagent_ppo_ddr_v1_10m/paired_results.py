"""Paired scene analysis from native evaluation CSVs. No simulator is opened here."""
import csv
import json
import shutil
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
NATIVE_PPO = ROOT.parent / "native_multiagent_ppo_10m"
DDR_TD = ROOT.parent / "native_multiagent_ddr_v1"
MILESTONES = (1_000_000, 2_000_000, 5_000_000, 8_000_000, 10_000_000)
REPLICATES = 20_000
BOOTSTRAP_SEED = 20261125
SOURCES = {
    "ppo_native": NATIVE_PPO / "per_scene_10m.csv",
    "ppo_ddr": ROOT / "per_scene_10m.csv",
    "td_mppi": DDR_TD / "per_scene_10m_mppi.csv",
    "td_actor": DDR_TD / "per_scene_10m_actor.csv",
}
CONTRASTS = (
    ("td_mppi_minus_td_actor", "td_mppi", "td_actor"),
    ("ppo_ddr_minus_ppo_native", "ppo_ddr", "ppo_native"),
    ("ppo_ddr_minus_td_mppi", "ppo_ddr", "td_mppi"),
)
OUTCOMES = ("clean_arrival", "incident_arrival", "pure_timeout", "incident_without_arrival")
DIAGNOSTICS = ("lr", "approx_kl", "action_std_long", "action_std_steer", "executed_std_long", "executed_std_steer")


def read(path):
    return json.loads(path.read_text())


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def load_csv(path, reference=None):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {(r["scenario_id"], int(r["target_track_id"])): r for r in rows}
    if len(keyed) != 256 or len(rows) != len(keyed):
        raise ValueError(f"Expected one target from each of 256 distinct scenarios in {path}")
    if reference is not None:
        order = [(scenario, track) for scenario, track, *_ in reference]
        if set(keyed) != set(order):
            raise ValueError(f"Different scenario/target population in {path}")
        rows = [keyed[k] for k in order]
    identity = [(r["scenario_id"], int(r["target_track_id"]), int(r["map_id"]),
                 int(r["target_entity_index"]), float(r["start_goal_distance"])) for r in rows]
    if reference is not None and identity != reference:
        raise ValueError(f"Different target or starting condition in {path}")

    def flags(name):
        return np.array([{"True": True, "False": False}[r[name]] for r in rows])

    def numbers(name):
        a = np.array([float(r[name]) for r in rows])
        if not np.isfinite(a).all():
            raise ValueError(f"Invalid native {name} in {path}")
        return a

    success = flags("success")
    collision = flags("collision_rate")
    offroad = flags("offroad_rate")
    incident = collision | offroad
    distance = numbers("start_goal_distance")
    outside = distance >= 2.
    if outside.sum() != 224 or not np.array_equal(outside, ~flags("starts_inside_goal_radius")):
        raise ValueError(f"Changed outside-goal definition in {path}")
    native_return = numbers("native_episode_return")
    if not np.array_equal(native_return, numbers("episode_reward")):
        raise ValueError(f"Expected the target's native episode reward in {path}")
    return identity, dict(success=success, collision=collision, offroad=offroad, native_return=native_return,
                          outside=outside, distance=distance, timeout=flags("timeout_rate"),
                          completion=numbers("route_completion"), speed=numbers("average_speed"),
                          clean_arrival=success & ~incident, incident_arrival=success & incident,
                          pure_timeout=~success & ~incident, incident_without_arrival=~success & incident)


def performance(data):
    outside = data["outside"]
    return dict(scenarios=len(outside), outside_scenarios=int(outside.sum()),
                successes=int(data["success"].sum()), success=float(data["success"].mean()),
                outside_successes=int(data["success"][outside].sum()),
                outside_success_rate=float(data["success"][outside].mean()),
                collision_rate=float(data["collision"].mean()), offroad_rate=float(data["offroad"].mean()),
                episode_reward=float(data["native_return"].mean()), timeout_rate=float(data["timeout"].mean()),
                route_completion=float(data["completion"].mean()), average_speed=float(data["speed"].mean()),
                clean_successes=int(data["clean_arrival"].sum()),
                outside_clean_successes=int(data["clean_arrival"][outside].sum()))


def paired_bootstrap(tables, outside):
    # Differences are formed before drawing; one draw always selects the same
    # scenario and target for both models, and for all metrics in that population.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    results = {name: dict(first=a, second=b, estimates={}) for name, a, b in CONTRASTS}
    populations = [
        (np.ones(len(outside), dtype=bool), (
            ("success_256", "success", 100), ("collision_256", "collision", 100),
            ("offroad_256", "offroad", 100), ("native_return_256", "native_return", 1))),
        (outside, (("success_224", "success", 100), ("clean_arrival_224", "clean_arrival", 100))),
    ]
    for selected, metrics in populations:
        columns, labels = [], []
        for name, a, b in CONTRASTS:
            for label, key, scale in metrics:
                first = tables[a][key][selected].astype(np.float64)
                second = tables[b][key][selected].astype(np.float64)
                columns.append((first - second) * scale)
                labels.append((name, label, scale))
        delta = np.column_stack(columns)
        n = len(delta)
        draws = np.empty((REPLICATES, len(columns)))
        for offset in range(0, REPLICATES, 500):
            count = min(500, REPLICATES-offset)
            indices = rng.integers(0, n, size=(count, n))
            draws[offset:offset+count] = delta[indices].mean(axis=1)
        point = delta.mean(axis=0)
        lower, upper = np.quantile(draws, [.025, .975], axis=0)
        for i, (name, label, scale) in enumerate(labels):
            results[name]["estimates"][label] = dict(n=n, difference=float(point[i]),
                ci95=[float(lower[i]), float(upper[i])], unit="percentage_points" if scale==100 else "native_episode_return")
    return results


def count_and_rate(values, mask):
    n = int(mask.sum())
    count = int(values[mask].sum())
    return dict(count=count, n=n, percent=100.*count/n if n else None)


def outcome_breakdown(data, mask):
    categories = {k: count_and_rate(data[k], mask) for k in OUTCOMES}
    if sum(item["count"] for item in categories.values()) != int(mask.sum()):
        raise ValueError("Outcome categories did not partition the population")
    return categories


def head_to_head(first, second, mask):
    a, b = first[mask], second[mask]
    counts = dict(only_mppi=int((a & ~b).sum()), only_actor=int((b & ~a).sum()),
                  both=int((a & b).sum()), neither=int((~a & ~b).sum()))
    if sum(counts.values()) != len(a):
        raise ValueError("Head-to-head totals disagree")
    return dict(n=len(a), counts=counts)


def analyze(tables):
    outside = tables["ppo_native"]["outside"]
    dist = tables["ppo_native"]["distance"]
    bins = (("2_to_under_25", outside & (dist < 25)),
            ("25_to_50_inclusive", outside & (dist >= 25) & (dist <= 50)),
            ("over_50", outside & (dist > 50)))
    distance = {name: dict(n=int(mask.sum()), models={k:
        dict(arrival=count_and_rate(data["success"], mask), pure_timeout=count_and_rate(data["pure_timeout"], mask))
        for k, data in tables.items()}) for name, mask in bins}
    subset = outside & tables["ppo_native"]["clean_arrival"]
    if subset.sum() != 97 or sum(row["n"] for row in distance.values()) != 224:
        raise ValueError("Different prespecified attribution or distance population")
    return dict(
        source_csv={k: str(p) for k, p in SOURCES.items()},
        pairing_keys=["scenario_id", "target_track_id"], checked_start_conditions=["map_id","target_entity_index","start_goal_distance"],
        full_scenarios=256, outside_scenarios=224, outside_definition="initial goal distance >= 2 m",
        bootstrap=dict(replicates=REPLICATES, seed=BOOTSTRAP_SEED, method="paired percentile; resample scenes within 256 and 224 separately",
                       estimand="first model minus second; pp for rates, raw units for return", confidence=.95,
                       contrasts=paired_bootstrap(tables, outside)),
        outcome_definition=dict(clean_arrival="success and no collision or offroad", incident_arrival="success with collision or offroad",
              pure_timeout="no success and no collision or offroad",incident_without_arrival="no success with collision or offroad"),
        outside_outcomes={k: outcome_breakdown(v, outside) for k, v in tables.items()},
        distance_bands=distance,
        mppi_vs_actor_outside={k: head_to_head(tables["td_mppi"][k], tables["td_actor"][k], outside)
                               for k in ("success","clean_arrival")},
        ppo_native_clean_outside_97=dict(n=int(subset.sum()), models={k:outcome_breakdown(tables[k],subset) for k in ("td_mppi","ppo_ddr")})
    )


def main():
    done = read(ROOT/"logs/complete.json")
    spec = read(ROOT/"configs/resolved.json")
    if done["measured_target_steps"] != 10_000_000 or done["ego_steps"] != 10_000_000:
        raise ValueError("Training is incomplete")
    destination = SOURCES["ppo_ddr"]
    tmp = destination.with_suffix(".tmp")
    shutil.copyfile(ROOT/"evaluations/step-10000000.csv", tmp)
    tmp.replace(destination)
    reference, native = load_csv(SOURCES["ppo_native"])
    if [row[2] for row in reference] != read(ROOT/"configs/validation-map-ids.json"):
        raise ValueError("Reference CSV does not match the fixed validation maps")
    tables = {"ppo_native":native}
    for k, path in SOURCES.items():
        if k != "ppo_native":
            tables[k] = load_csv(path, reference)[1]
    diagnostics = {}
    last_interval_sum = {k:0. for k in spec["ddr_columns"]}
    previous = final_interval_steps = 0
    with (ROOT/"logs/rollouts.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            step = row["ego_steps"]
            if step-previous != spec["batch"]:
                raise ValueError("Gap in measured PPO rollouts")
            if step > MILESTONES[-2]:
                for k in last_interval_sum:
                    last_interval_sum[k] += (step-previous)*row["component_means"][k]
                final_interval_steps += step-previous
            if step in MILESTONES:
                diagnostics[step] = {k:row[k] for k in DIAGNOSTICS}
            previous=step
    if previous != MILESTONES[-1] or final_interval_steps != 2_000_000:
        raise ValueError("Incomplete rollout diagnostics")
    curve = []
    for s in MILESTONES:
        csv_path=ROOT/"evaluations"/f"step-{s:08d}.csv"
        metrics = performance(load_csv(csv_path, reference)[1])
        record=read(csv_path.with_suffix(".json"))
        if record["evaluation_seed"]!=20261119 or record["metrics"]["successes"]!=metrics["successes"]:
            raise ValueError("Inconsistent fixed evaluation")
        curve.append(dict(ego_steps=s, **metrics, **diagnostics[s]))
    save_csv(ROOT/"learning_curve.csv", curve)
    paired = analyze(tables)
    save_json(ROOT/"paired_analysis.json", paired)
    comparison = {name:dict(ego_steps=10_000_000, **performance(data)) for name,data in tables.items()}
    old_refs=read(NATIVE_PPO/"summary.json")["comparison"]
    sparse=next(r for r in old_refs if r["run"]=="native_multiagent_tdmpc2" and r["training_ego_steps"]==8_700_960)
    comparison["td_native_mppi_reference"]=dict(ego_steps=sparse["training_ego_steps"], per_scene_csv=sparse["per_scene_csv"],
        **performance(load_csv(Path(sparse["per_scene_csv"]),reference)[1]))
    result=dict(training=done, config=spec, learning_curve=curve, comparison=comparison,
        ddr_means_0_to_10m=done["component_means"], ddr_means_8m_to_10m={k:v/final_interval_steps for k,v in last_interval_sum.items()},
        paired_analysis=str(ROOT/"paired_analysis.json"), per_scene_10m=str(destination),
        action_std="pre-tanh Gaussian sigma at the saved checkpoint; longitudinal then steering",
        executed_std="sampled post-tanh standard deviation during the last rollout",
        approx_kl="weighted by target transitions across all four PPO epochs of the milestone rollout")
    save_json(ROOT/"summary.json", result)
    print("PPO DDR-v1 10M complete",curve[-1],flush=True)
    print("Paired analysis complete",paired["mppi_vs_actor_outside"],flush=True)


if __name__ == "__main__":
    main()

