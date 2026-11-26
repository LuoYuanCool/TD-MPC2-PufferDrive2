"""Structured TD-MPC2 evaluations and paired estimates at fixed scenario/target identities."""
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
sys.path.insert(0, str(BASE/"native_multiagent_ppo_ddr_v1_10m"))
import paired_results as paired

P1 = BASE / "native_multiagent_ppo_ddr_v1_nolstm_10m"
FLAT = BASE / "native_multiagent_ddr_v1"
SOURCES = dict(P1=P1/"per_scene_10m.csv", flat_mppi=FLAT/"per_scene_10m_mppi.csv",
               flat_actor=FLAT/"per_scene_10m_actor.csv", struct_mppi=ROOT/"per_scene_10m_mppi.csv",
               struct_actor=ROOT/"per_scene_10m_actor.csv")
CONTRASTS = (
    ("struct_mppi_minus_flat_mppi", "struct_mppi", "flat_mppi"),
    ("struct_actor_minus_flat_actor", "struct_actor", "flat_actor"),
    ("struct_mppi_minus_p1", "struct_mppi", "P1"),
    ("struct_actor_minus_p1", "struct_actor", "P1"),
    ("struct_mppi_minus_struct_actor", "struct_mppi", "struct_actor"),
)
STEPS = (500_000, 1_000_000, 2_000_000, 5_000_000, 8_000_000, 10_000_000)


def pairing_issues(reference_path, candidate_path):
    def identities(path):
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        keys = [(r["scenario_id"], int(r["target_track_id"])) for r in rows]
        conditions = {k: (int(r["map_id"]), int(r["target_entity_index"]), float(r["start_goal_distance"]))
                      for k, r in zip(keys, rows)}
        return Counter(keys), conditions

    ref_n, ref_conditions = identities(reference_path)
    n, conditions = identities(candidate_path)
    issues = {}
    for label, keys in (("missing", ref_n.keys()-n.keys()), ("unexpected", n.keys()-ref_n.keys()),
                        ("duplicates", [k for k, count in n.items() if count!=1])):
        if keys:
            issues[label] = [dict(scenario_id=s, target_track_id=t) for s,t in sorted(keys)]
    changed = [dict(scenario_id=k[0], target_track_id=k[1], reference=ref_conditions[k], observed=conditions[k])
               for k in sorted(n.keys() & ref_n.keys()) if conditions[k]!=ref_conditions[k]]
    if changed:
        issues["changed_start_conditions"] = changed
    if sum(n.values()) != 256 or len({s for s,t in n}) != 256:
        issues["population"] = dict(rows=sum(n.values()), unique_scenarios=len({s for s,t in n}))
    return issues


def aligned(path, reference):
    issues = pairing_issues(SOURCES["P1"], path)
    if issues:
        paired.save_json(ROOT/"pairing_mismatch.json", dict(reference=str(SOURCES["P1"]), file=str(path), **issues))
        raise ValueError(f"Incomplete scene/target pairing {path}: {issues}")
    return paired.load_csv(path, reference)[1]


def save_curve():
    ref, _ = paired.load_csv(SOURCES["P1"])
    curve = []
    for step, policy in [*((s,"mppi") for s in STEPS), (STEPS[-1],"actor")]:
        metadata = ROOT/"evaluations"/f"{policy}-{step:08d}.json"
        if not metadata.exists():
            continue
        record = paired.read(metadata)
        if record["evaluation_seed"] != 20261119:
            raise ValueError(f"Different evaluation seed in {metadata}")
        table = aligned(metadata.with_suffix(".csv"), ref)
        perf = paired.performance(table)
        if (record["metrics"]["successes"], record["metrics"]["outside_scenarios"]) != (perf["successes"],224):
            raise ValueError("CSV and validation counts differ")
        curve.append(dict(ego_steps=step, policy=policy, **perf,
                          outside_clean_success_rate=perf["outside_clean_successes"]/224))
    if curve:
        paired.save_csv(ROOT/"learning_curve.csv", curve)
    return curve


def main():
    done = paired.read(ROOT/"logs/complete.json")
    if (done["ego_steps"], done["updates"], done["measured_steps"]) != (10_000_000,)*3:
        raise ValueError("Incomplete target-step or update count")
    curve = save_curve()
    if len(curve) != 7:
        raise ValueError("Missing milestone or final Actor-only evaluation")
    for mode in ("mppi", "actor"):
        target = SOURCES["struct_"+mode]
        tmp = target.with_suffix(".tmp")
        shutil.copyfile(ROOT/"evaluations"/f"{mode}-10000000.csv", tmp)
        tmp.replace(target)
    ref,_ = paired.load_csv(SOURCES["P1"])
    tables = {name:aligned(path,ref) for name,path in SOURCES.items()}
    outside = tables["P1"]["outside"]
    with patch.object(paired, "CONTRASTS", CONTRASTS):
        estimates = paired.paired_bootstrap(tables, outside)
    performance = {k:paired.performance(d) for k,d in tables.items()}
    outcomes = {k:paired.outcome_breakdown(d,outside) for k,d in tables.items()}
    stats = dict(sources={k:str(v) for k,v in SOURCES.items()}, pairing_keys=["scenario_id","target_track_id"],
                 checked_start=["map_id","target_entity_index","start_goal_distance"],
                 population=256, outside=224, missing_or_extra_pairs=[],
                 outside_definition="start_goal_distance >= 2 m", replicates=paired.REPLICATES,
                 bootstrap_seed=paired.BOOTSTRAP_SEED, method="paired percentile, independently within the 256 and 224 populations",
                 performance=performance, outside_outcomes=outcomes, contrasts=estimates)
    paired.save_json(ROOT/"paired_struct_comparison.json", stats)
    previous = 0
    means = {k:0.0 for k in done["component_means"]}
    with (ROOT/"logs/training.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            step = row["ego_steps"]
            if step <= previous or (previous<8_000_000<step):
                raise ValueError("Missing or unordered reward interval")
            if step>8_000_000:
                for k in means:
                    means[k] += row["ddr_components"][k] * (step-previous)
            previous = step
    if previous != 10_000_000 or not np.isfinite(list(means.values())).all():
        raise ValueError("Missing final measured DDR components")
    attempts = [paired.read(p) for p in sorted((ROOT/"logs").glob("interrupted-*/attempt.json"))]
    paired.save_json(ROOT/"summary.json", dict(training=done, earlier_interrupted_attempts=attempts,
                    configuration=paired.read(ROOT/"configs/resolved.json"),
                    encoder=paired.read(ROOT/"logs/encoder-startup.json"), learning_curve=curve,
                    ddr_means_full=done["component_means"], ddr_means_8m_to_10m={k:v/2_000_000 for k,v in means.items()},
                    comparison=performance, outside_outcomes=outcomes, paired=str(ROOT/"paired_struct_comparison.json")))
    print("Completed 10M training, seven native evaluations and five paired comparisons.", flush=True)


if __name__ == "__main__":
    main()
