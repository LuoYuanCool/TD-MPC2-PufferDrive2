"""Native driving outcomes and component distributions for the DDR-v1 experiment."""

import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tdmpc2"))
from envs.pufferdrive import ScenarioBatch

METRICS = {
    "arrival": "总到达率",
    "safe_outside": "起点在目标外的无事故到达率",
    "safe_15m": "起点 ≥15 m 的无事故到达率",
    "collision": "碰撞率",
    "offroad": "出界率",
    "timeout": "超时率",
    "completion": "平均路线完成度",
    "speed": "平均车速（m/s）",
    "native_return": "原生平均回报",
}
RATES = {"arrival", "safe_outside", "safe_15m", "collision", "offroad", "timeout"}
ADDITIVE = (
    "drive_reward",
    "risk_reward",
    "speed_reward",
    "comfort_reward",
    "goal_reward",
    "collision_reward",
    "offroad_reward",
)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=lambda n: n.item()) + "\n"
    )
    temporary.replace(path)


def csv_file(path, rows):
    if not rows:
        raise ValueError(f"No measured rows for {path}")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def outcomes(rows):
    rows = sorted(rows, key=lambda r: r["map_id"])
    assert len({r["map_id"] for r in rows}) == len(rows) == 256
    arrival = np.array([bool(r["success"]) for r in rows])
    collision = np.array([bool(r["collision_rate"]) for r in rows])
    offroad = np.array([bool(r["offroad_rate"]) for r in rows])
    timeout = np.array([bool(r["truncated"]) for r in rows])
    distance = np.array([r["start_goal_distance"] for r in rows])
    safe = arrival & ~collision & ~offroad
    if not np.all(arrival != timeout):
        raise ValueError("Unexpected native end condition")
    values = dict(
        arrival=arrival,
        safe_outside=safe[distance >= 2],
        safe_15m=safe[distance >= 15],
        collision=collision,
        offroad=offroad,
        timeout=timeout,
    )
    for key, source in (
        ("completion", "route_completion"),
        ("speed", "average_speed"),
        ("native_return", "native_episode_return"),
    ):
        values[key] = np.array([r[source] for r in rows])
    return values


def summarize(rows):
    result = {}
    for key, values in outcomes(rows).items():
        result[key] = dict(mean=float(np.mean(values)), n=len(values))
        if key in RATES:
            result[key]["count"] = int(values.sum())
    return result


def paired_comparison(baseline, ddr):
    distances = lambda rows: sorted((r["map_id"], r["start_goal_distance"]) for r in rows)
    assert distances(baseline) == distances(ddr)
    original, new = outcomes(baseline), outcomes(ddr)
    rng = np.random.default_rng(20261121)
    result = {}
    for key, a in original.items():
        delta = new[key].astype(float) - a.astype(float)
        boot = rng.choice(delta, (8000, len(delta))).mean(1)
        result[key] = dict(
            mean=delta.mean(),
            ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
            up=int((delta > 0).sum()),
            down=int((delta < 0).sum()),
            equal=int((delta == 0).sum()),
        )
    return result


def training_distributions(steps, stages, columns):
    path = HERE / "logs/reward-steps.f32"
    if path.stat().st_size != steps * len(columns) * 4:
        raise ValueError("The per-transition DDR log does not cover the full budget")
    data = np.memmap(path, mode="r", dtype="<f4", shape=(steps, len(columns)))
    ix = {name: i for i, name in enumerate(columns)}
    intervals = []
    previous = 0
    for step in stages:
        block = data[previous:step]
        means = block.mean(axis=0, dtype=np.float64)
        intervals.append(
            dict(
                after_step=previous,
                through_step=step,
                steps=len(block),
                **{name: float(means[i]) for name, i in ix.items()},
            )
        )
        previous = step
    max_error = 0.0
    additional = dict(stationary=0, unsafe_steps=0, unsafe_positive_drive=0, lead_limited=0, curve_limited=0)
    for pos in range(0, steps, 100000):
        b = data[pos : pos + 100000]
        if not np.isfinite(b).all():
            raise ValueError(f"Nonfinite native telemetry after step {pos}")
        signed = b[:, [ix[k] for k in ADDITIVE]].sum(1, dtype=float)
        max_error = max(max_error, float(np.abs(signed - b[:, ix["training_reward"]]).max()))
        event = (b[:, ix["collision_reward"]] < 0) | (b[:, ix["offroad_reward"]] < 0)
        additional["stationary"] += int((b[:, ix["speed_mps"]] <= 0.5).sum())
        additional["unsafe_steps"] += int(event.sum())
        additional["unsafe_positive_drive"] += int((event & (b[:, ix["drive_reward"]] > 0)).sum())
        additional["lead_limited"] += int(
            (b[:, ix["lead_speed_limit_mps"]] < b[:, ix["curve_speed_mps"]]).sum()
        )
        additional["curve_limited"] += int(
            (b[:, ix["curve_speed_mps"]] < b[:, ix["lead_speed_limit_mps"]]).sum()
        )
    if max_error > 2.0e-6 or additional["unsafe_positive_drive"]:
        raise ValueError("Logged DDR rewards violate the additive or incident gate identity")
    result = {}
    for name, index in ix.items():
        x = np.array(data[:, index], copy=True)
        q = np.quantile(x, [0.05, 0.5, 0.95, 0.99])
        result[name] = dict(
            n=len(x),
            mean=float(x.mean(dtype=np.float64)),
            std=float(x.std(dtype=np.float64)),
            min=float(x.min()),
            p05=q[0],
            p50=q[1],
            p95=q[2],
            p99=q[3],
            max=float(x.max()),
            positive_fraction=float((x > 0).mean()),
            negative_fraction=float((x < 0).mean()),
            nonzero_fraction=float(np.count_nonzero(x) / len(x)),
        )
    return dict(steps=steps, components=result, stages=intervals, max_addition_error=max_error, **additional)


def playback(rows, cfg, parameters, compare_native=False):
    """Execute recorded model actions and read the training terms used by the native binding."""
    directory = cfg["drive_validation_dir"]
    env = ScenarioBatch(directory, cfg["drive_num_maps"], 1, cfg["drive_eval_seed"], ddr_params=parameters)
    original = (
        ScenarioBatch(directory, cfg["drive_num_maps"], 1, cfg["drive_eval_seed"]) if compare_native else None
    )
    columns = env.reward_columns
    idx = {c: i for i, c in enumerate(columns)}
    traces = {}
    try:
        for row in rows:
            mid = row["map_id"]
            env.reset([mid])
            if original:
                assert np.array_equal(original.reset([mid]), env.obs)
            trace = np.empty((len(row["actions"]), len(columns)), np.float32)
            for t, a in enumerate(row["actions"]):
                control = np.array([a], np.float32)
                obs, _, term, trunc = env.step(control)
                trace[t] = env.components[0]
                if original:
                    ob, r, te, tr = original.step(control)
                    if not (
                        np.array_equal(ob, obs)
                        and r[0] == trace[t, idx["native_reward"]]
                        and te[0] == term[0]
                        and tr[0] == trunc[0]
                        and env.event[0] == original.event[0]
                    ):
                        raise AssertionError(f"Native and DDR dynamics diverged at map {mid}, t={t}")
            assert len(trace) == row["episode_length"] and bool(term[0]) == row["terminated"]
            assert bool(trunc[0]) == row["truncated"]
            assert np.isclose(
                trace[:, idx["native_reward"]].sum(dtype=float), row["native_episode_return"], atol=2.0e-4
            )
            assert np.isclose(
                trace[:, idx["training_reward"]].sum(dtype=float), row["ddr_training_reward_sum"], atol=2.0e-4
            )
            traces[mid] = trace
    finally:
        env.close()
        if original:
            original.close()
    return columns, traces


def parked(trace, columns):
    return len(trace) >= 20 and np.max(trace[-20:, columns.index("speed_mps")]) <= 0.5


def choose_cases(rows, traces, columns):
    used = set()

    def select(pool, field):
        if not pool:
            return None
        candidates = [r for r in pool if r["map_id"] not in used] or pool
        mid = np.median([r[field] for r in candidates])
        row = min(candidates, key=lambda r: (abs(r[field] - mid), r["map_id"]))
        used.add(row["map_id"])
        return row

    outside = [r for r in rows if r["start_goal_distance"] >= 2]
    safe = [r for r in outside if r["success"] and not (r["collision_rate"] or r["offroad_rate"])]
    clean_timeout = [r for r in outside if r["truncated"] and not (r["collision_rate"] or r["offroad_rate"])]
    stopped = [r for r in outside if r["truncated"] and parked(traces[r["map_id"]], columns)]
    both = lambda r: not (r["collision_rate"] or r["offroad_rate"])
    return dict(
        safe_goal=select([r for r in safe if r["start_goal_distance"] >= 15] or safe, "start_goal_distance"),
        collision=select(
            [r for r in outside if r["collision_rate"] and not r["offroad_rate"]]
            or [r for r in rows if r["collision_rate"]],
            "collision_steps",
        ),
        offroad=select(
            [r for r in outside if r["offroad_rate"] and not r["collision_rate"]]
            or [r for r in rows if r["offroad_rate"]],
            "offroad_steps",
        ),
        stopped=select([r for r in stopped if both(r)] or stopped, "average_speed"),
        timeout=select(
            [r for r in clean_timeout if not parked(traces[r["map_id"]], columns)]
            or clean_timeout
            or [r for r in rows if r["truncated"]],
            "route_completion",
        ),
    )


def case_files(rows, columns, traces):
    ix = {c: i for i, c in enumerate(columns)}
    rows_out = []
    selected = {}
    for label, row in choose_cases(rows, traces, columns).items():
        if row is None:
            selected[label] = None
            continue
        trace = traces[row["map_id"]]
        sums = trace.sum(0, dtype=np.float64)
        selected[label] = dict(
            map_id=row["map_id"],
            scenario_id=row["scenario_id"],
            length=len(trace),
            start_m=row["start_goal_distance"],
            mean_speed=row["average_speed"],
            route_completion=row["route_completion"],
            native_return=row["native_episode_return"],
            training_return=sums[ix["training_reward"]],
            **{k: sums[ix[k]] for k in ADDITIVE},
            collision_steps=row["collision_steps"],
            offroad_steps=row["offroad_steps"],
            mean_progress=sums[ix["progress"]] / len(trace),
            mean_safety=sums[ix["safety"]] / len(trace),
            final_2s_parked=bool(parked(trace, columns)),
        )
        for t, (control, step) in enumerate(zip(row["actions"], trace)):
            rows_out.append(
                dict(
                    case=label,
                    map_id=row["map_id"],
                    t=t,
                    acceleration=control[0],
                    steering=control[1],
                    **dict(zip(columns, step.tolist())),
                )
            )
    csv_file(HERE / "evaluations/typical-traces.csv", rows_out)
    return selected
