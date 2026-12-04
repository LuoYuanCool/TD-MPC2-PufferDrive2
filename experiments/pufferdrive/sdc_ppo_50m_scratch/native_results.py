"""Report both experiments on the original fixed native evaluation cohort."""

import os
from pathlib import Path
import sys

A = Path(__file__).resolve().parent
EXPERIMENTS = A.parent
B = EXPERIMENTS / "native_gamma098"
PPO = EXPERIMENTS / "sdc_ppo"
RESTART = EXPERIMENTS / "sdc_ppo_50m"
NATIVE = EXPERIMENTS / "migration_fixed/h3-10000000-steps"
DDR = EXPERIMENTS / "ddr_v1"
sys.path.insert(0, str(PPO))
from protocol import check_matched, ordered, read, summarize, write_csv

KEYS = (
    "success_rate",
    "outside_success_rate",
    "collision_rate",
    "offroad_rate",
    "timeout_rate",
    "route_completion",
    "average_speed_mps",
    "native_episode_return",
)
NAMES = {
    "success_rate": "总到达率",
    "outside_success_rate": "目标外到达率",
    "collision_rate": "碰撞率",
    "offroad_rate": "出界率",
    "timeout_rate": "超时率",
    "route_completion": "路线完成度",
    "average_speed_mps": "车速（m/s）",
    "native_episode_return": "原生平均回报",
}


def cohort():
    ids = read(NATIVE / "configs/validation-map-ids.json")
    archive = read(NATIVE / "evaluations/tdmpc2-seed-1.json")
    assert archive["env_steps"] == 10_000_000 and archive["seed"] == 1
    return ids, ordered(archive["scenarios"], ids)


def measure(path, step, cohort):
    ids, comparison = cohort
    result = read(path)
    if result["env_steps"] != step or result["episodes"] != 256:
        raise ValueError(f"Unexpected step or cohort size at {path}")
    rows = ordered(result["scenarios"], ids)
    check_matched(rows, comparison)
    return rows, summarize(rows)


def record_curve(directory, stages, cohort):
    curve = {}
    csv_rows = []
    per_scene = []
    for step in stages:
        rows, stats = measure(directory / "evaluations" / f"step-{step:08d}.json", step, cohort)
        curve[step] = stats
        csv_rows.append(
            {
                "env_steps": step,
                "scenes": 256,
                "outside_scenes": 224,
                **{k: stats[k]["mean"] for k in KEYS},
                **{k + "_count": stats[k]["count"] for k in KEYS if "count" in stats[k]},
            }
        )
        for row in rows:
            per_scene.append(
                {
                    "env_steps": step,
                    "start_outside_goal": int(row["start_goal_distance"] >= 2),
                    **{
                        k: row[k]
                        for k in (
                            "map_id",
                            "scenario_id",
                            "start_goal_distance",
                            "episode_length",
                            "success",
                            "collision_rate",
                            "offroad_rate",
                            "truncated",
                            "route_completion",
                            "average_speed",
                            "native_episode_return",
                        )
                    },
                }
            )
    write_csv(directory / "learning_curve.csv", csv_rows)
    write_csv(directory / "per_scene.csv", per_scene)
    return curve


def select_best(curve, checkpoint_dir):
    count = max(m["success_rate"]["count"] for m in curve.values())
    tied = [step for step, m in curve.items() if m["success_rate"]["count"] == count]
    chosen = min(tied)
    link_checkpoint(checkpoint_dir, "best.pt", f"step-{chosen:08d}.pt")
    return chosen, tied


def link_checkpoint(directory, alias, target):
    if not (directory / target).is_file():
        raise FileNotFoundError(directory / target)
    tmp = directory / (alias + ".new")
    tmp.unlink(missing_ok=True)
    os.symlink(target, tmp)
    tmp.replace(directory / alias)


def table(rows, label, keys=KEYS):
    headers = [label] + [NAMES[k] for k in keys]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] + ["---:"] * len(keys)) + " |"]
    for name, metrics in rows:
        cells = [str(name)]
        for k in keys:
            v = metrics[k]
            if k in ("average_speed_mps", "native_episode_return"):
                cells.append(f"{v['mean']:.3f}")
            elif k in ("success_rate", "outside_success_rate"):
                cells.append(f"{v['mean']:.2%}（{v['count']}/{v['n']}）")
            else:
                cells.append(f"{v['mean']:.2%}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(path, paragraphs):
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text("\n\n".join(paragraphs) + "\n")
    tmp.replace(path)
