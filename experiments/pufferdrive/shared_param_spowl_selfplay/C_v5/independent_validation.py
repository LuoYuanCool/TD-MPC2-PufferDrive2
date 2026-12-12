"""Freeze an actor-independent subset before ranking C_v5 checkpoints."""
import csv
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parents[1]
NATIVE = EXPERIMENTS/"native_multiagent_tdmpc2/configs/resolved.json"
PHYS = EXPERIMENTS/"native_multiagent_phys_bptt_spowl"
OFFICIAL = Path("/home/liangshuang/pufferdrive/experiments/ppo_continuous_baseline/evaluations/validation-manifest.json")
SEED = 20261212
N = 256


def read(path):
    return json.loads(path.read_text())


def header(directory, idx):
    with (directory/f"map_{idx:03d}.bin").open("rb") as f:
        return f.read(16).rstrip(b"\0").decode("ascii")


def main():
    dest = ROOT/"configs/independent_validation.json"
    if dest.is_file():
        print(dest)
        return
    cfg = read(NATIVE)["tdmpc2"]
    train, val = map(Path,(cfg["drive_map_dir"], cfg["drive_validation_dir"]))
    fixed = read(EXPERIMENTS/"native_multiagent_spowl_ddr_v1_struct_enc_10m/configs/validation-map-ids.json")
    train_ids = {header(train, i) for i in range(10000)}
    fixed_ids = {header(val, i) for i in fixed}
    prior_confirm = read(PHYS/"stage6_hybrid_phys_mppi/confirm_512_manifest.json")["scenes"]
    confirm_ids = {r["scenario_id"] for r in prior_confirm}
    ppo_ids = set(read(OFFICIAL)["scenarios"].values())
    excluded = train_ids|fixed_ids|confirm_ids|ppo_ids
    source = PHYS/"stage4_5_phys_bptt_mechanism/cache/unused_validation_candidates.csv"
    # Historical native pre-screening verified that each candidate actually has a controllable target.
    with source.open(newline="") as f:
        candidates = list(csv.DictReader(f))
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    selected = []
    seen = set(excluded)
    for row in candidates:
        mid = int(row["map_id"])
        sid = row["scenario_id"]
        if sid in seen:
            continue
        if sid != header(val, mid):
            raise ValueError(f"Frozen metadata disagrees with native header on validation map {mid}")
        selected.append(dict(map_id=mid,scenario_id=sid,target_track_id=int(row["target_track_id"]),
                             source_record=row["source_record"]))
        seen.add(sid)
        if len(selected)==N:
            break
    sids = {row["scenario_id"] for row in selected}
    result = dict(available=len(selected)==N, seed=SEED, map_ids=[r["map_id"] for r in selected], scenes=selected,
                  historical_candidate_source=str(source),count=len(selected),selection="Seeded shuffle before C_v5 checkpoint selection; no outcome or action used",
                  unit="WOMD scenario_id in the native binary header, matched to source validation record",
                  exclusions={k:dict(count=len(v),overlap_with_selected=len(sids&v)) for k,v in
                              (("native_training_maps",train_ids),("fixed_model_selection",fixed_ids),
                               ("previous_confirmation",confirm_ids),("ppo_validation",ppo_ids))},
                  independence_scope="Independent of fitting and checkpoint selection for this comparison. Historical layout screening was used to identify scenes with controllable targets.")
    if not result["available"]:
        result["reason"]="Insufficient distinct training/selection-disjoint validated candidates"
    dest.parent.mkdir(exist_ok=True)
    with dest.open("x") as f:
        json.dump(result,f,indent=2)
    print(dest,len(selected),result["exclusions"])


if __name__=="__main__":
    main()
