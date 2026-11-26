"""Publish the native 10M continuation using its recorded per-target evaluations."""
import csv
import os
import shutil
from pathlib import Path

from native_reward_env import B
from offline_common import BASE, IDS, atomic_csv, atomic_json, load, read
from train_dense import MILESTONES


def flag(value):
    return {"True": True, "False": False, "1": True, "0": False}[value]


def measured(label, step, reference):
    path = B / "evaluations" / f"{label}-{step:08d}.json"
    record = read(path)
    with path.with_suffix(".csv").open(newline="") as stream:
        scenes = list(csv.DictReader(stream))
    ids = [(int(r["map_id"]), r["scenario_id"], int(r["target_track_id"]),
            float(r["start_goal_distance"])) for r in scenes]
    if ids != reference or record["evaluation_seed"] != BASE["drive_eval_seed"]:
        raise ValueError(f"Different validation targets or seed in {path}")
    metrics = record["metrics"]
    success = [flag(r["success"]) for r in scenes]
    clean = [s and not flag(r["collision_rate"]) and not flag(r["offroad_rate"])
             for s, r in zip(success, scenes)]
    outside = [d >= 2.0 for _, _, _, d in ids]
    if len(scenes) != 256 or sum(outside) != 224 or sum(success) != metrics["successes"]:
        raise ValueError(f"Inconsistent native denominators in {path}")
    if sum(s and o for s, o in zip(success, outside)) != metrics["outside_successes"]:
        raise ValueError("Outside-start count disagrees with the native evaluator")
    return dict(group="native_ddr_v1", policy="MPPI" if label == "mppi" else "Actor-only",
                online_training_steps=step, **metrics, clean_successes=sum(clean),
                outside_clean_successes=sum(s and o for s, o in zip(clean, outside)))


def publish_final_files():
    ck = B / "checkpoints"
    final_dir = ck / "10m"
    final_dir.mkdir(exist_ok=True)
    for source, name in ((ck / "final-10m.pt", "final.pt"),
                         (ck / "resume-10000000.pt", "resume.pt")):
        dest = final_dir / name
        if not dest.exists():
            os.link(source, dest)
        if not source.samefile(dest):
            raise ValueError(f"Conflicting checkpoint {dest}")
    for label in ("mppi", "actor"):
        src = B / "evaluations" / f"{label}-10000000.csv"
        dst = B / f"per_scene_10m_{label}.csv"
        tmp = dst.with_suffix(".tmp")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
    return {name: str(final_dir / name) for name in ("final.pt", "resume.pt")}


def main():
    ck = B / "checkpoints"
    complete = read(B / "logs/complete-10000000.json")
    if (complete["step"], complete["updates"], complete["measured_steps"]) != (10_000_000,) * 3:
        raise ValueError("The 10M training budget is incomplete")
    receipt = read(B / "logs/extension/resume-2m.json")
    start = load(ck / "resume-2m-backup.pt")
    end = load(ck / "resume-10000000.pt")
    if (start["step"], start["updates"]) != (2_000_000,) * 2 or end["step"] != end["updates"] or end["step"] != 10_000_000:
        raise ValueError("Unexpected checkpoint counters")
    if (end["simulator"]["measured_steps"] - start["simulator"]["measured_steps"]) != 8_000_000:
        raise ValueError("Incomplete interval of measured rewards")
    columns = read(B / "configs/resolved.json")["components"]
    interval_means = dict(zip(columns, (end["simulator"]["component_sum"] -
                                        start["simulator"]["component_sum"]) / 8_000_000))
    del start, end
    original = read(B / "evaluations/mppi-02000000.json")
    reference = [(r["map_id"], r["scenario_id"], r["target_track_id"], r["start_goal_distance"])
                 for r in original["scenarios"]]
    if [r[0] for r in reference] != IDS:
        raise ValueError("Unexpected fixed scene list")
    curve = [measured("mppi", n, reference) for n in MILESTONES]
    curve.append(measured("actor", 10_000_000, reference))
    files = publish_final_files()
    atomic_csv(B / "learning_curve.csv", curve)
    summary = dict(training=complete, continuation=dict(
        initial_ego_steps=receipt["step"], additional_ego_steps=8_000_000,
        additional_updates=8_000_000, boundary_reset=receipt["environment_reset"],
        elapsed_through_mppi_seconds=complete["elapsed_through_mppi_seconds"] - receipt["restored_elapsed"],
        elapsed_including_actor_eval_seconds=complete["elapsed_including_actor_eval_seconds"] - receipt["restored_elapsed"],
        component_means_2m_to_10m=interval_means, restored_state=receipt,
        elapsed_wall_including_recovery_seconds=(B/"logs/complete-10000000.json").stat().st_mtime-(B/"logs/extension/resume-2m.json").stat().st_mtime,
        execution_note="The training planner uses the original compiled MPPI function with its automatic CUDA Graph disabled. After saving the 2.5M validation, training restarted from its full 2.5M checkpoint. Subsequent validation runs use the original planner in a separate process and CUDA context."),
        validation_seed=original["evaluation_seed"], learning_curve=curve, files=files,
        parameters=read(B / "configs/resolved.json")["original_ddr_parameters"],
        two_million_summary=str(B / "summary-2m.json"))
    atomic_json(B / "summary.json",summary)
    print("10M complete",curve[-2],curve[-1],flush=True)


if __name__=="__main__":
    main()
