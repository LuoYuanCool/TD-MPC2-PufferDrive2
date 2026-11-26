"""Summarize frozen-policy rollouts and resample paired scenario/target differences."""
import csv
import json
from pathlib import Path

import numpy as np

from migration_inputs import ROOT, RUNS, LABELS, STRUCT, FLAT, P1, P0, STEPS, SEED, archived, observation, schedule

REPLICATES = 20_000
BOOTSTRAP_SEED = 20261125
FINAL = STEPS[-1]
KEYS = ("scenario_id", "target_track_id")
FLAGS = ("success", "collision_rate", "offroad_rate", "timeout_rate")
COUNTS = ("episode_length", "collision_steps", "collision_events", "offroad_steps", "offroad_events")
VALUES = ("ddr_episode_return", "native_episode_return", "route_completion", "average_speed")
IDENTITY = ("map_id", "target_entity_index", "start_goal_distance", "controlled_agents", "initial_obs_sha256")
OUTCOMES = ("clean_arrival", "incident_arrival", "pure_timeout", "incident_without_arrival")
PAIRS = (("struct_mppi", "p1"), ("struct_actor", "p1"), ("struct_mppi", "flat_mppi"),
         ("struct_actor", "flat_actor"), ("struct_mppi", "struct_actor"), ("struct_mppi", "p0"))
METRICS = (
    ("goal_success_256", "success", False, 100, 1),
    ("goal_success_224", "success", True, 100, 1),
    ("safe_success_224", "clean_arrival", True, 100, 1),
    ("collision_rate_256", "collision_rate", False, 100, -1),
    ("offroad_rate_256", "offroad_rate", False, 100, -1),
    ("ddr_return_256", "ddr_episode_return", False, 1, 1),
    ("native_return_256", "native_episode_return", False, 1, 1),
    ("route_completion_256", "route_completion", False, 100, 1),
    ("mean_speed_256", "average_speed", False, 1, None),
)


def read(path):
    return json.loads(path.read_text())


def save_json(name, data):
    (ROOT/name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n")


def save_csv(name, rows):
    with (ROOT/name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def keyed(path):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    result = {(r[KEYS[0]], int(r[KEYS[1]])):r for r in rows}
    assert len(result)==len(rows)==256 and len({k[0] for k in result})==256, path
    return result


def aligned(path, ref, fields):
    data = keyed(path)
    missing, extra = sorted(ref.keys()-data.keys()), sorted(data.keys()-ref.keys())
    different = [k for k in ref.keys() & data.keys() if any(ref[k][f]!=data[k][f] for f in fields)]
    if missing or extra or different:
        save_json("pairing_mismatch.json", dict(path=str(path),missing=missing,extra=extra,changed=different))
        raise ValueError(f"Fixed scene or initial state mismatch in {path}")
    return [data[k] for k in ref]


def vectors(rows, outside):
    d = {key:np.asarray([r[key]=="True" for r in rows]) for key in FLAGS}
    d.update({key:np.asarray([int(r[key]) for r in rows]) for key in COUNTS})
    d.update({key:np.asarray([float(r[key]) for r in rows]) for key in VALUES})
    has_incident = d["collision_rate"] | d["offroad_rate"]
    d["clean_arrival"] = d["success"] & ~has_incident
    d["incident_arrival"] = d["success"] & has_incident
    d["pure_timeout"] = ~d["success"] & ~has_incident & d["timeout_rate"]
    d["incident_without_arrival"] = ~d["success"] & has_incident
    for event in ("collision", "offroad"):
        assert np.array_equal(d[event+"_rate"], d[event+"_steps"]>0)
        assert (d[event+"_events"]<=d[event+"_steps"]).all()
        assert np.array_equal(d[event+"_events"]>0, d[event+"_rate"])
    assert sum(int(d[k][outside].sum()) for k in OUTCOMES)==224
    assert all(r["verified_target_steps"]==r["episode_length"] for r in rows)
    return d


def summarize(d, outside, dt):
    reached = d["success"]
    n, n_out = len(reached), int(outside.sum())
    ret = dict(scenarios=n, outside_scenarios=n_out, successes=int(reached.sum()),
               goal_success_rate=float(reached.mean()), outside_successes=int(reached[outside].sum()),
               outside_goal_success_rate=float(reached[outside].mean()), safe_successes=int(d["clean_arrival"].sum()),
               safe_success_rate=float(d["clean_arrival"].mean()),
               outside_safe_successes=int(d["clean_arrival"][outside].sum()),
               outside_safe_success_rate=float(d["clean_arrival"][outside].mean()))
    for key in (*FLAGS[1:], *VALUES):
        ret[key] = float(d[key].mean())
    for k in COUNTS[1:]:
        ret[k] = int(d[k].sum())
    ret["avg_arrival_seconds"] = float(dt*d["episode_length"][reached].mean()) if reached.any() else None
    ret["outside_avg_arrival_seconds"] = float(dt*d["episode_length"][reached & outside].mean()) if (reached & outside).any() else None
    ret["mean_driving_steps"] = float(d["episode_length"].mean())
    ret["total_driving_steps"] = int(d["episode_length"].sum())
    for key in OUTCOMES:
        ret["outside_"+key+"_n"] = int(d[key][outside].sum())
        ret["outside_"+key+"_rate"] = float(d[key][outside].mean())
    return ret


def paired_stats(data, outside):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = {a+"__"+b:dict(first=a, second=b, estimates={}, paired_outcomes={}) for a,b in PAIRS}
    for use_outside in (False, True):
        mask = outside if use_outside else np.ones_like(outside)
        columns, labels = [], []
        for a,b in PAIRS:
            for name, field, subset, factor, direction in METRICS:
                if subset!=use_outside:
                    continue
                columns.append((data[a][field][mask].astype(float)-data[b][field][mask].astype(float))*factor)
                labels.append((a+"__"+b, name, factor, direction))
        delta = np.column_stack(columns)
        count = delta.shape[0]
        draws = np.empty((REPLICATES, delta.shape[1]))
        for start in range(0, REPLICATES, 500):
            size = min(500,REPLICATES-start)
            draws[start:start+size] = delta[rng.integers(0,count,size=(size,count))].mean(axis=1)
        lows, highs = np.quantile(draws,[.025,.975],axis=0)
        for i,(pair, name, factor, direction) in enumerate(labels):
            col = delta[:,i]
            higher, lower = int((col>1e-9).sum()), int((col< -1e-9).sum())
            counts = dict(first_higher=higher, second_higher=lower, tied=count-higher-lower)
            if direction is not None:
                counts.update(first_better=higher if direction==1 else lower,
                              second_better=lower if direction==1 else higher)
            estimates[pair]["estimates"][name] = dict(n=count, difference=float(col.mean()),
                ci95=[float(lows[i]),float(highs[i])],
                unit="percentage points" if factor==100 else ("m/s" if name=="mean_speed_256" else "return"),
                scenario_counts=counts)
    for a,b in PAIRS:
        for name,field,mask in (("goal_all","success",np.ones_like(outside)),
                                ("goal_outside","success",outside),("safe_outside","clean_arrival",outside)):
            x, y = data[a][field][mask], data[b][field][mask]
            estimates[a+"__"+b]["paired_outcomes"][name] = dict(n=len(x), first_only=int((x&~y).sum()),
                second_only=int((~x&y).sum()),both=int((x&y).sum()),neither=int((~x&~y).sum()))
    return estimates


def training_cost(model):
    run = RUNS[model]
    if run in (P1,P0):
        done = read(run/"logs/complete.json")
        background = done["background_actions"]
        seconds = done["elapsed_with_checkpoints_evaluations_seconds"]
        active_seconds = done["training_seconds"]
        steps, updates, rollouts = done["ego_steps"],done["optimizer_steps"],done["rollouts"]
        parallel = read(run/"configs/resolved.json")["training_envs"]
    else:
        structured = run==STRUCT
        log = run/"logs"/("training.jsonl" if structured else "extension/training.jsonl")
        with log.open() as file:
            last = json.loads(list(file)[-1])
        done = read(run/"logs"/("complete.json" if structured else "complete-10000000.json"))
        background = last["ppo_background_actions"]
        seconds = done["elapsed_seconds" if structured else "elapsed_including_actor_eval_seconds"]
        active_seconds = done["training_and_saving_seconds"] if structured else None
        steps, updates, rollouts = last["ego_steps"],last["updates"],None
        parallel = 16
    assert steps==FINAL
    eval_runs = [read(observation(m,s).with_suffix(".json")) for m,s in schedule() if m==model]
    return dict(training_seed=1, train_scene_pool=10000, train_parallel_scenes=parallel,
                target_training_steps=steps, frozen_controlled_steps=background,
                total_controlled_agent_steps=steps+background, learner_updates=updates, ppo_rollouts=rollouts,
                run_wall_hours=seconds/3600, gpu_devices=1, gpu_device_wall_hours=seconds/3600,
                training_excluding_evaluations_hours=active_seconds/3600 if active_seconds is not None else None,
                gpu_evaluation_peak_allocated_mib=max(r["gpu_peak_torch_allocated_bytes"] for r in eval_runs)/2**20,
                gpu_evaluation_peak_reserved_mib=max(r["gpu_peak_torch_reserved_bytes"] for r in eval_runs)/2**20)


def main():
    protocol = read(ROOT/"protocol.json")
    ref = keyed(observation("struct_mppi",FINAL))
    assert [int(r["map_id"]) for r in ref.values()]==protocol["map_ids"]
    outside = np.array([float(r["start_goal_distance"])>=2 for r in ref.values()])
    assert int(outside.sum())==224
    curve, final, all_rows, differences, data = [], {}, {}, [], {}
    for model,step in schedule():
        path = observation(model,step)
        now = aligned(path,ref,IDENTITY)
        arc_path = archived(model,step)
        metadata = read(path.with_suffix(".json"))
        assert metadata["evaluation_seed"]==read(arc_path.with_suffix(".json"))["evaluation_seed"]==SEED
        old = aligned(arc_path,ref,IDENTITY[:-1])
        differing = {k:sum(a[k]!=b[k] for a,b in zip(now,old)) for k in (*FLAGS,"episode_length","collision_steps","offroad_steps")}
        differing["native_return_changed"] = sum(abs(float(a["native_episode_return"])-float(b["native_episode_return"]))>1e-6
                                                for a,b in zip(now,old))
        differences.append(dict(model=model,step=step,archive=str(arc_path),changed_scene_rows_per_metric=differing,
            archived_successes=sum(r["success"]=="True" for r in old),
            archived_outside_safe_successes=sum(r["success"]=="True" and r["collision_rate"]==r["offroad_rate"]=="False"
                                               for r,mask in zip(old,outside) if mask)))
        d = vectors(now,outside)
        metrics = summarize(d,outside,protocol["dt_seconds"])
        curve.append(dict(model=model,label=LABELS[model],target_training_steps=step,**metrics))
        if step==FINAL:
            final[model] = dict(model=model,label=LABELS[model],**metrics,**training_cost(model))
            all_rows[model],data[model] = now,d
    assert set(final)==set(RUNS)
    estimates = paired_stats(data,outside)
    save_csv("main_comparison.csv", list(final.values()))
    save_csv("learning_curves.csv", curve)
    flat_rows = []
    for i,((scene,track),r) in enumerate(ref.items()):
        row = dict(scenario_id=scene,target_track_id=track,**{k:r[k] for k in IDENTITY},outside_goal=bool(outside[i]))
        for name, tab in all_rows.items():
            row.update({name+"_"+k:tab[i][k] for k in (*FLAGS,*COUNTS,*VALUES,"arrival_time_seconds")})
            row[name+"_safe_success"] = bool(data[name]["clean_arrival"][i])
            row[name+"_outcome"] = next((k for k in OUTCOMES if data[name][k][i]), "")
        flat_rows.append(row)
    save_csv("per_scene_comparison.csv",flat_rows)
    save_json("paired_bootstrap.json",dict(training_seed=1, replicates=REPLICATES, bootstrap_seed=BOOTSTRAP_SEED,
        match_fields=list(KEYS), checked_initial_fields=list(IDENTITY), populations=[256,224],
        confidence=.95, missing_or_extra_pairs=[], method="paired scenario percentile bootstrap", comparisons=estimates))
    save_json("historical_crosscheck.json",differences)
    from migration_report import generate
    generate(final,curve,estimates,differences,protocol)
    print("Migration report, paired estimates and three figures generated.",flush=True)


if __name__=="__main__":
    main()
