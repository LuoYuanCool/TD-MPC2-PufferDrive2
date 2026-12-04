"""Use the native TD-MPC2 reference run's environment, evaluator and per-map outcomes."""

import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tdmpc2"))
from envs.pufferdrive import ScenarioBatch as ScenarioBatch
from trainer.pufferdrive import evaluate, validation_ids
from trainer.pufferdrive_telemetry import GOAL_RADIUS

METRICS = {
    "success_rate": "success",
    "collision_rate": "collision_rate",
    "offroad_rate": "offroad_rate",
    "native_episode_return": "native_episode_return",
    "timeout_rate": "truncated",
    "route_completion": "route_completion",
    "average_speed_mps": "average_speed",
    "outside_success_rate": "success",
}
LABELS = (
    "总到达率",
    "碰撞率",
    "出界率",
    "原生平均回报",
    "超时率",
    "平均路线完成度",
    "平均车速（m/s）",
    "目标外起点到达率",
)
RATES = {"success_rate", "collision_rate", "offroad_rate", "timeout_rate", "outside_success_rate"}


def read(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def reference(cfg):
    base = ROOT / cfg["baseline"]
    native = read(base / "configs/tdmpc2-seed-1.json")
    if native.get("drive_reward_mode", "native") != cfg["reward_mode"] or cfg["reward_mode"] != "native":
        raise ValueError("The baseline comparison requires the native environment reward")
    ev = SimpleNamespace(
        **{
            k: native[k]
            for k in (
                "drive_validation_dir",
                "drive_num_maps",
                "drive_envs",
                "drive_workers",
                "drive_eval_seed",
                "drive_eval_scenarios",
                "horizon",
            )
        },
        drive_validation_ids=str(ROOT / cfg["validation_ids"]),
        drive_reward_mode="native",
    )
    ids = validation_ids(ev)
    if (
        ids != read(base / "configs/validation-map-ids.json")
        or len(ids) != 256
        or native["seed"] != cfg["seed"]
        or native["steps"] != cfg["steps"]
        or native["drive_num_maps"] != 10000
    ):
        raise ValueError("SDC-PPO and the archived native baseline use different protocols")
    archive = read(base / "evaluations/tdmpc2-seed-1.json")
    if (archive["seed"], archive["env_steps"], archive["drive_adapter_version"]) != (
        cfg["seed"],
        cfg["steps"],
        native["drive_adapter_version"],
    ):
        raise ValueError("Unexpected reference results")
    rows = ordered(archive["scenarios"], ids)
    return native, ev, ids, rows


def ordered(rows, ids):
    by_id = {r["map_id"]: r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != set(ids):
        raise ValueError("Missing or duplicate validation scenarios")
    return [by_id[i] for i in ids]


def check_matched(rows, baseline):
    for new, ref in zip(rows, baseline, strict=True):
        if any(new[k] != ref[k] for k in ("map_id", "scenario_id", "start_goal_distance")):
            raise ValueError(f"Native initial condition differs on map {ref['map_id']}")
    if sum(r["start_goal_distance"] >= GOAL_RADIUS for r in rows) != 224:
        raise ValueError("The validation cohort must have 224 starts outside the goal radius")


@torch.inference_mode()
def validate(model, ev, ids, baseline, step, outdir):
    model.eval()
    device = next(model.parameters()).device

    def deterministic(obs, first):
        return model.deterministic(torch.as_tensor(obs, device=device)).cpu().numpy()

    try:
        rows = ordered(evaluate(deterministic, ev, ids), ids)
    finally:
        model.train()
    check_matched(rows, baseline)
    for row in rows:
        if not np.isclose(row["episode_reward"], row["native_episode_return"], rtol=2e-5, atol=2e-4):
            raise ValueError(f"Native return mismatch in evaluation map {row['map_id']}")
        if bool(row["success"]) != row["terminated"] or row["terminated"] == row["truncated"]:
            raise ValueError("Unexpected terminal flags in the native evaluation")
    result = {
        "env_steps": step,
        "episodes": len(rows),
        "policy": "tanh(mean)",
        "reward": "native",
        "evaluation_seed": ev.drive_eval_seed,
        "scenarios": rows,
    }
    write_json(outdir / "evaluations" / f"step-{step:08d}.json", result)
    print(f"Validation {step:,}: {sum(bool(r['success']) for r in rows)}/256 arrivals", flush=True)
    return rows


def values(rows):
    result = {}
    for name, field in METRICS.items():
        sample = [
            r for r in rows if name != "outside_success_rate" or r["start_goal_distance"] >= GOAL_RADIUS
        ]
        result[name] = np.array([r[field] for r in sample], dtype=np.float64)
    return result


def summarize(rows):
    result = {}
    for key, x in values(rows).items():
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite driving metric {key}")
        result[key] = {"mean": float(x.mean()), "n": len(x)}
        if key in RATES:
            result[key]["count"] = int(x.sum())
    return result


def paired_results(rows, baseline, cfg):
    check_matched(rows, baseline)
    observed, original = values(rows), values(baseline)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    result = {}
    for size in (256, 224):
        selected = [k for k, v in observed.items() if len(v) == size]
        deltas = np.column_stack([observed[k] - original[k] for k in selected])
        means = np.empty((cfg["bootstrap_samples"], len(selected)))
        for start in range(0, len(means), 500):
            block = means[start : start + 500]
            idx = rng.integers(size, size=(len(block), size))
            block[:] = deltas[idx].mean(axis=1)
        for j, key in enumerate(selected):
            result[key] = {
                "n": size,
                "ppo_minus_tdmpc2": float(deltas[:, j].mean()),
                "ci95": np.quantile(means[:, j], [0.025, 0.975]).tolist(),
            }
    return result
