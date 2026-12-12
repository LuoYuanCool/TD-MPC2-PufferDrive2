"""Paired 20,000-draw scene-cluster intervals for policy, reward and planning comparisons."""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GROUPS = ("B1_event_pid", "B2_event_no_actor_cost")
STEPS = (4000, 10000, 20000, 50000, 100000, 150000, 200000)
ACTOR = "homo_actor"
REWARD = "target_reward_mppi_bg_same_actor"
SAFE = "target_spowl_bg_same_actor"
DRAWS = 20000
SEED = 20261119
# Columns: vehicle count, safe, goal, DNF, route sum, km, collision/offroad onsets, outside 3m
# entrants/arrivals, collided/went offroad, speed sum, collision/offroad frames, v1/v2 DDR, timeouts.
METRICS = {
    "safe_success_rate": (1, 0, 100., "pp"), "reached_rate": (2, 0, 100., "pp"),
    "dnf_rate": (3, 0, 100., "pp"), "route_completion": (4, 0, 100., "pp"),
    "collisions_per_km": (6, 5, 1., "events/km"), "offroads_per_km": (7, 5, 1., "events/km"),
    "near_goal_completion_rate": (9, 8, 100., "pp"), "collision_rate": (10, 0, 100., "pp"),
    "offroad_rate": (11, 0, 100., "pp"), "average_speed": (12, 0, 1., "m/s"),
    "frames_per_collision": (13, 6, 1., "frames/event"), "frames_per_offroad": (14, 7, 1., "frames/event"),
    "ddr_v1_return": (15, 0, 1., "reward"), "ddr_v2_return": (16, 0, 1., "reward"),
    "timeout_rate": (17, 0, 100., "pp"), "episode_cost": (18, 0, 1., "incident frames/vehicle"),
    "frames_per_event": (18, 19, 1., "frames/event"),
}


def flag(row, key):
    return {"True": True, "False": False}[row[key]]


def contributions(row, weights):
    start_outside = not flag(row, "starts_inside_goal_radius")
    near = start_outside and flag(row, "entered_3m")
    c, o = int(row["collision_events"]), int(row["offroad_events"])
    cf, of = int(row["collision_steps"]), int(row["offroad_steps"])
    ddr = float(row["ddr_episode_return"])
    ddr2 = ddr + (cf - c) * weights[0] + (of - o) * weights[1]
    if "ddr_v2_return" in row and abs(float(row["ddr_v2_return"]) - ddr2) > 1.e-6:
        raise ValueError("Inconsistent event reward on saved vehicle")
    return (1, flag(row, "safe_success"), flag(row, "success"), flag(row, "dnf_rate"),
            float(row["route_completion"]), float(row["distance_m"]) / 1000., c, o, near,
            near and flag(row, "success"), flag(row, "collision_rate"), flag(row, "offroad_rate"),
            float(row["average_speed"]), cf, of, ddr, ddr2, flag(row, "timeout_rate"), cf+of, c+o)


@lru_cache(maxsize=1)
def _weights():
    import json
    d = json.loads((ROOT.parents[2] / "tdmpc2/envs/ddr_v1.json").read_text())
    return d["collision_weight"], d["offroad_weight"]


@lru_cache(maxsize=1)
def _draw_counts():
    p = np.full(256, 1./256)
    return np.random.default_rng(SEED).multinomial(256, p, size=DRAWS).astype(np.float64)


@lru_cache(maxsize=64)
def _table(path, cohort):
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["scenario_id"], int(row["track_id"])
            if key in rows:
                raise ValueError(f"Duplicate (scenario, vehicle) {key} in {path}")
            rows[key] = row
    order = sorted({k[0] for k in rows})
    if (len(order), len(rows)) != (256, 1802):
        raise ValueError(f"Not the full fixed 256 scenes and 1802 first-life vehicles at {path}")
    scene_index = {s: i for i, s in enumerate(order)}
    table = np.zeros((256, 20), np.float64)
    identities = []
    eligible_scenes = set()
    for key, row in sorted(rows.items()):
        if cohort.startswith("target") and not flag(row, "is_target"):
            continue
        if cohort == "target_outside" and flag(row, "starts_inside_goal_radius"):
            continue
        identities.append((key, int(row["map_id"]), int(row["entity_index"]), float(row["start_goal_distance"])))
        eligible_scenes.add(key[0])
        table[scene_index[key[0]]] += contributions(row, _weights())
    expected = {"all_agents": 1802, "target_all": 256, "target_outside": 224}[cohort]
    if len(identities) != expected:
        raise ValueError(f"Wrong paired denominator at {path} {cohort}: {len(identities)}")
    restricted = np.array([s in eligible_scenes for s in order])
    if not restricted.all():
        # 224 target-outside scenes get their own paired draws from their own cohort.
        n = restricted.sum()
        draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS).astype(np.float64)
        table = table[restricted]
    else:
        draws = _draw_counts()
    summed = np.vstack((table.sum(axis=0), draws @ table))
    ratios = {}
    for name, (num, den, scale, _) in METRICS.items():
        output = np.full(DRAWS+1, np.nan)
        np.divide(scale * summed[:,num], summed[:,den], out=output, where=summed[:,den] > 0)
        ratios[name] = output
    return identities, ratios, table.sum(axis=0)


def compare_files(candidate, baseline, cohort):
    ids, v, vt = _table(candidate, cohort)
    old_ids, b, bt = _table(baseline, cohort)
    if ids != old_ids:
        raise ValueError(f"Unmatched scene, vehicle or initial condition: {candidate} vs {baseline}")
    metrics = {}
    for name, (num, den, _, unit) in METRICS.items():
        diff = v[name] - b[name]
        valid = diff[1:][np.isfinite(diff[1:])]
        metrics[name] = dict(candidate=float(v[name][0]) if np.isfinite(v[name][0]) else None,
                             baseline=float(b[name][0]) if np.isfinite(b[name][0]) else None,
                             difference=float(diff[0]) if np.isfinite(diff[0]) else None, unit=unit,
                             ci95=np.percentile(valid, [2.5,97.5]).tolist() if len(valid) else None,
                             valid_draws=len(valid), candidate_numerator=float(vt[num]), candidate_denominator=float(vt[den]),
                             baseline_numerator=float(bt[num]), baseline_denominator=float(bt[den]))
    return dict(n_scenes=len({key[0] for key, *_ in ids}), n_vehicles=len(ids), metrics=metrics)


def _file(group, step, track=ACTOR):
    if group == "A":
        directory = ROOT / "C_v3_a_first_life" / "evaluations" / f"C_v3_{step}"
    else:
        directory = HERE / GROUPS[int(group[-1])-1] / "evaluations" / str(step)
    return directory / f"{track}_all_vehicles.csv"


def paired():
    out = dict(draws=DRAWS, seed=SEED, contrasts={}, pending=[],
               method="Percentile CI on paired draws of scenes. All first lives of a sampled scene travel together. "
                      "Each draw recalculates each policy's exposure and eligible near-goal entrants. "
                      "Percentage point differences use rates in percent, not fractions. One training seed.")
    def add(label, c, b, cohorts):
        if not all(p.exists() and p.with_name(p.name.replace("_all_vehicles.csv", ".json")).exists() for p in (c,b)):
            out["pending"].append(label)
            return
        out["contrasts"][label] = {cohort: compare_files(c,b,cohort) for cohort in cohorts}
    for step in STEPS:
        if step >= 50000:
            add(f"B1_minus_A_{step}", _file("B1",step), _file("A",step), ("all_agents", "target_outside"))
        add(f"B2_minus_B1_{step}", _file("B2",step), _file("B1",step), ("all_agents","target_outside"))
    for group in ("B1","B2"):
        for short,c,b in (("Reward_minus_Actor",REWARD,ACTOR), ("Safe_minus_Reward",SAFE,REWARD), ("Safe_minus_Actor",SAFE,ACTOR)):
            add(f"{group}_{short}_200000", _file(group,200000,c), _file(group,200000,b),
                ("all_agents", "target_outside", "target_all"))
    return out
