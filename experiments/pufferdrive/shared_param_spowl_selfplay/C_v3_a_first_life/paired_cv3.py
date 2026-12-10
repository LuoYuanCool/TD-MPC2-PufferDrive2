"""Vehicle-matched, scene-clustered comparison of shared Actor driving at fixed budgets."""
import csv
from pathlib import Path

import numpy as np


EVAL_DIR = Path(__file__).resolve().parent / "evaluations"
DRAWS = 20_000
BOOTSTRAP_SEED = 20261119

# Each row defines (numerator column, denominator column, display scaling, unit).
METRICS = {
    "safe_success_rate": (1, 0, 100., "percentage_points"),
    "dnf_rate": (2, 0, 100., "percentage_points"),
    "collisions_per_km": (4, 3, 1., "events/km"),
    "offroads_per_km": (5, 3, 1., "events/km"),
    "near_goal_completion_rate": (7, 6, 100., "percentage_points"),
}


def _load(path):
    index = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["scenario_id"], int(row["track_id"])
            if key in index:
                raise ValueError(f"Duplicate vehicle {key} in {path}")
            index[key] = row
    return index


def _flag(row, name):
    return {"True": True, "False": False}[row[name]]


def _values(row):
    outside = not _flag(row, "starts_inside_goal_radius")
    eligible_near = outside and _flag(row, "entered_3m")
    return (1, _flag(row, "safe_success"), _flag(row, "dnf_rate"), float(row["distance_m"]) / 1000.,
            int(row["collision_events"]), int(row["offroad_events"]), eligible_near,
            eligible_near and _flag(row, "success"))


def compare_files(candidate_file, baseline_file):
    cv3, cv2 = _load(candidate_file), _load(baseline_file)
    if cv3.keys() != cv2.keys():
        raise ValueError(f"Vehicle pairing mismatch: only in candidate={sorted(cv3.keys() - cv2.keys())}, "
                         f"only in baseline={sorted(cv2.keys() - cv3.keys())}")
    scenes = sorted({scene for scene, _ in cv2})
    if (len(scenes), len(cv2)) != (256, 1802):
        raise ValueError(f"Expected 256 scenes and 1802 first lives, found {len(scenes)}, {len(cv2)}")
    scene_index = {scene: idx for idx, scene in enumerate(scenes)}
    # Each scene carries its own vehicle count, exposure (km) and near-goal entrants for each policy.
    contributions = np.zeros((len(scenes), 16), np.float64)
    for key in sorted(cv3):
        candidate, base = cv3[key], cv2[key]
        for field in ("map_id", "start_goal_distance", "starts_inside_goal_radius", "entity_index"):
            if candidate[field] != base[field]:
                raise ValueError(f"Initial condition mismatch for {key}, {field}: {candidate[field]} vs {base[field]}")
        contributions[scene_index[key[0]]] += np.asarray((*_values(candidate), *_values(base)))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    totals = contributions.sum(0)
    boot = np.empty((DRAWS, 16), np.float64)
    for block in range(0, DRAWS, 500):
        count = min(500, DRAWS - block)
        weights = rng.multinomial(len(scenes), np.full(len(scenes), 1. / len(scenes)), size=count)
        boot[block:block + count] = np.einsum("bs,si->bi", weights, contributions)
    metrics = {}
    for name, (num, den, scale, unit) in METRICS.items():
        a_num, a_den, b_num, b_den = map(float, totals[[num, den, 8 + num, 8 + den]])
        valid = (boot[:, den] > 0) & (boot[:, 8 + den] > 0)
        ix = boot[valid]
        sample = scale * (ix[:, num] / ix[:, den] - ix[:, 8 + num] / ix[:, 8 + den])
        a = a_num / a_den if a_den else None
        b = b_num / b_den if b_den else None
        metrics[name] = dict(cv3=scale * a if a is not None else None, cv2=scale * b if b is not None else None,
                             difference=scale * (a - b) if a is not None and b is not None else None,
                             ci95=np.quantile(sample, [0.025, 0.975]).tolist() if len(sample) else None,
                             unit=unit, cv3_numerator=a_num, cv3_denominator=a_den,
                             cv2_numerator=b_num, cv2_denominator=b_den, valid_draws=int(valid.sum()))
    return dict(n_scenes=len(scenes), n_vehicles=len(cv2), metrics=metrics)


def paired():
    result = dict(draws=DRAWS, seed=BOOTSTRAP_SEED, contrast="C_v3-A minus C_v2",
                  procedure="Percentile CI. Resample scenes in pairs and aggregate all first lives in each drawn scene. "
                            "Recompute each method's exposure and count denominators for every draw. "
                            "Absolute rates are percent and rate contrasts are percentage points; "
                            "near-goal completion conditions on each policy's own outside-start 3m entrants. "
                            "Intervals describe the fixed evaluation scene set with one training seed.",
                  milestones={}, pending=[])
    for step in (100000, 200000):
        files = [EVAL_DIR / f"C_v{version}_{step}" / "homo_actor_all_vehicles.csv" for version in (3, 2)]
        if all(f.exists() and (f.parent / "homo_actor.json").exists() for f in files):
            result["milestones"][str(step)] = compare_files(*files)
        else:
            result["pending"].append(step)
    return result
