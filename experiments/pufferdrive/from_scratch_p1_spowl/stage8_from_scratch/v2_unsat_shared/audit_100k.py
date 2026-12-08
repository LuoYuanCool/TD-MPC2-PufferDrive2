"""Inspect the preserved 100K resume and compute paired results without CUDA."""
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


SHARED = Path(__file__).resolve().parent
ROOT = SHARED.parent
ARM = ROOT / "C_v2_unsat"
FIELDS = ("safe_success", "success", "collision_rate", "offroad_rate", "route_completion", "episode_cost")


def audit_checkpoint():
    folder = ARM / "checkpoints"
    state = torch.load(folder / "resume-00100000.pt", map_location="cpu", mmap=True, weights_only=False)
    weights = torch.load(folder / "step-00100000.pt", map_location="cpu", mmap=True, weights_only=True)
    baseline = torch.load(SHARED / "initial_replay_1000.pt", map_location="cpu", mmap=True, weights_only=False)
    config = json.loads((SHARED / "v2_unsat_config.json").read_text())
    saved_model = state["model"]
    optimizers = {}
    for name in ("optim", "pi"):
        slots = state[name]["state"]
        optimizers[name] = {
            "slots": len(slots),
            "steps": sorted({int(slot["step"]) for slot in slots.values()}),
            "finite_adam": bool(slots) and all(torch.isfinite(slot[f]).all().item()
                                              for slot in slots.values() for f in ("exp_avg", "exp_avg_sq")),
        }

    replay = state["buffer"]
    store = replay["buffer"]["_storage"]
    spans = np.array(replay["episode_boundaries"], dtype=np.int64)
    rows = store["_len"]
    observations = store["_storage"]
    initial = torch.zeros(rows, dtype=torch.bool)
    initial[torch.as_tensor(spans[:, 0])] = True
    nonfinite = {}
    for name, field in observations.items():
        if field.is_floating_point():
            invalid = ~torch.isfinite(field.reshape(rows, -1)).all(dim=1)
            if invalid.any():
                nonfinite[name] = {
                    "initial_rows": int((invalid & initial).sum()),
                    "transition_rows": int((invalid & ~initial).sum()),
                    "only_nan": bool(torch.isnan(field[invalid]).all()),
                }

    logs = {}
    for label, offset in state["log_offsets"].items():
        filename = ARM / "logs" / f"{label}.jsonl"
        length = filename.stat().st_size
        with filename.open("rb") as f:
            if length >= offset and offset:
                f.seek(offset - 1)
                newline = f.read(1) == b"\n"
            else:
                newline = False
        logs[label] = dict(saved_offset=offset, bytes_on_disk=length, at_record_boundary=newline)
    env = state["env"]
    collector = state["collector"]
    rng = state["rng"]
    simulator_fields = {"maps", "ticks", "actors", "buffers", "h", "c", "obs", "rng", "libc", "counts",
                        "ddr_lives", "component_sum", "measured_steps", "first_lifecycle", "map_instance",
                        "next_obs", "native_stats", "replaced"}
    expected_rng = {"torch_rng", "cuda_rng", "numpy_rng", "python_rng", "libc"}
    lengths = collector["trips"]["length"]
    ramp_start, ramp_end = state["protocol"]["terminal_ramp"]
    weight = min(1.0, max(0.0, (state["step"] - ramp_start) / (ramp_end - ramp_start)))
    update = state["updates"]
    checks = {
        "step_100000": state["step"] == weights["step"] == env["measured_steps"] == 100_000,
        "authorized_updates_99000": update == 99_000,
        "actual_updates_consistent": update == weights["updates"] == int(saved_model["actor_update_count"])
        == state["step"] - baseline["step"] and baseline["updates"] == 0
        and all(v["steps"] == [update] for v in optimizers.values()),
        "model_exactly_matches_lite": saved_model.keys() == weights["model"].keys()
        and all(torch.equal(v, weights["model"][k]) if torch.is_tensor(v) else v == weights["model"][k]
                for k, v in saved_model.items()),
        "model_finite": all(torch.isfinite(v).all().item() for v in saved_model.values() if torch.is_tensor(v)),
        "adam_finite": all(v["finite_adam"] for v in optimizers.values()),
        "replay_spans_and_counts": len(spans) == replay["episodes"]
        and np.array_equal(spans[:, 0], np.r_[0, np.cumsum(spans[:-1, 1])])
        and int(spans[:, 1].sum()) == rows == replay["total_replay_rows"] == replay["buffer"]["_writer"]["_cursor"]
        and rows - len(spans) + int(lengths.sum()) == state["step"],
        "replay_valid_transitions_finite": all(
            k in {"action", "reward", "terminated", "cost"} and v["transition_rows"] == 0 and v["only_nan"]
            for k, v in nonfinite.items()
        ),
        "env_collector_payloads_present": simulator_fields <= env.keys()
        and all(len(env[k]) == 16 for k in ("maps", "ticks", "actors", "buffers", "obs", "next_obs"))
        and len(collector["trips"]["origins"]) == len(lengths) == 16
        and all(len(v) == 16 for v in collector["arrays"].values())
        and env["h"].shape == env["c"].shape
        and all(torch.isfinite(env[k]).all().item() for k in ("h", "c"))
        and all(np.isfinite(env[k]).all() for k in ("obs", "next_obs", "component_sum"))
        and all(lane and log for lane, log in zip(env["actors"], env["buffers"], strict=True)),
        "planner_and_rng_payloads_present": expected_rng == rng.keys() and all(len(rng[k]) for k in expected_rng)
        and tuple(state["mean"].shape) == (3, 16, 2) and torch.isfinite(state["mean"]).all().item(),
        "runtime_log_std_bounds_and_lambda": (float(saved_model["log_std_min"]), float(saved_model["log_std_dif"])) == (-5.0, 4.5)
        and state["v2_settings"] == weights["v2_settings"]
        and all(v == config[k] for k, v in state["v2_settings"].items()),
        "w_term_100k_and_frozen_schedule": weight == .5 and (ramp_start, ramp_end) == (50_000, 150_000),
        "log_offsets_at_record_boundaries": all(d["at_record_boundary"] for d in logs.values()),
    }
    telemetry = {}
    for step in (50_000, 100_000):
        phase = state["phase_data"][step]
        a = phase["trajectory_actual_sampling"]
        telemetry[step] = dict(
            batches=phase["batches"], jacobian=a["jacobian"]["all"],
            mu_abs=a["mu_raw_abs"]["all"], u_abs=a["u_raw_abs"]["all"], saturation=a["saturated"],
            **{k: phase["mean"][k] for k in ("rho_presat", "rho_presat_total", "cos_win_local_temporal",
                                             "cos_window_terminal", "G_term_local", "G_term_temporal")},
        )
    return dict(
        checks={k: bool(v) for k, v in checks.items()}, strict_resume_pass=all(checks.values()),
        step=state["step"], updates=update, initial_exploration_steps=baseline["step"],
        actor_update_count=int(saved_model["actor_update_count"]), optimizers=optimizers,
        learning_rates=state["learning_rates"], log_std_min=float(saved_model["log_std_min"]),
        log_std_dif=float(saved_model["log_std_dif"]), lambda_sat=config["lambda_sat"],
        w_term=weight, replay=dict(episodes=len(spans), rows=rows, transitions=rows-len(spans),
                                  in_progress_transitions=int(lengths.sum()), nonfinite=nonfinite),
        logs=logs, telemetry=telemetry,
        restore_checks_pending=["native restoration", "planner/learner shared model identity", "CUDA Graph replay"],
    )


def read_scene_csv(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {(r["scenario_id"], r["target_track_id"]): r for r in rows}
    assert len(rows) == len(keyed) == 256, path
    return keyed


def number(x):
    return float({"true": 1, "false": 0}.get(x.lower(), x))


def paired():
    directory = Path("evaluations/00100000")
    candidate_path = ARM / directory / "p1_safe_mppi/per_scene.csv"
    candidate = read_scene_csv(candidate_path)
    comparisons = {
        "new_C_100K_safe_minus_actor": ARM / directory / "actor_only/per_scene.csv",
        "new_C_100K_safe_minus_old_C_500K_safe": ROOT / "C_p1_bptt/evaluations/00500000/p1_safe_mppi/per_scene.csv",
    }
    results = {}
    for comparison, path in comparisons.items():
        reference = read_scene_csv(path)
        assert candidate.keys() == reference.keys(), path
        assert all(
            candidate[k]["map_id"] == reference[k]["map_id"]
            and number(candidate[k]["start_goal_distance"]) == number(reference[k]["start_goal_distance"])
            and number(candidate[k]["starts_inside_goal_radius"]) == number(reference[k]["starts_inside_goal_radius"])
            for k in candidate
        )
        results[comparison] = dict(candidate=str(candidate_path), reference=str(path), cohorts={})
        for scope in ("all", "outside"):
            keys = [k for k in sorted(candidate) if scope == "all" or not number(candidate[k]["starts_inside_goal_radius"])]
            assert len(keys) == (256 if scope == "all" else 224)
            matrices = [np.array([[number(data[k][metric]) for metric in FIELDS] for k in keys])
                        for data in (candidate, reference)]
            scale = np.array([100.] * (len(FIELDS) - 1) + [1.])
            new, old = [m * scale for m in matrices]
            delta = new - old
            _, group, counts = np.unique([candidate[k]["scenario_id"] for k in keys], return_inverse=True, return_counts=True)
            rng = np.random.default_rng(20261119)
            n = len(counts)
            draws = rng.multinomial(n, np.full(n, 1/n), size=20_000)
            resampled = (draws[:, group] @ delta) / (draws @ counts)[:, None]
            lower, upper = np.percentile(resampled, [2.5, 97.5], axis=0)
            results[comparison]["cohorts"][scope] = dict(
                pairs=len(keys), clusters=n, draws=len(draws),
                metrics={metric: dict(candidate=float(new[:, i].mean()), reference=float(old[:, i].mean()),
                                      difference=float(delta[:, i].mean()), ci95=[float(lower[i]), float(upper[i])],
                                      unit="pp" if metric != "episode_cost" else "events")
                         for i, metric in enumerate(FIELDS)},
            )
    return results


if __name__ == "__main__":
    torch.set_num_threads(2)
    result = audit_checkpoint()
    result["paired"] = paired()
    diagnosis = ROOT / "reports/REPORT_READONLY_500K_CRITIC_AND_TTC.md"
    result["old_500k_critic_ttc"] = dict(
        source=str(diagnosis),
        report_excerpt=[line for line in diagnosis.read_text().splitlines()
                        if "decoded_mean" in line or "| actor |" in line or "1.968226" in line],
    )
    result["crash"] = dict(
        time="2026-12-06T19:17:36+08:00", signal="SIGSEGV", train_exit_code=-11,
        evaluator="Legacy train_v2.evaluate already used a child process via Popen and wait",
        last_evidence="256/256 Safe MPPI results and summary were persisted before the training subprocess exited",
        native_frame=None,
        native_frame_reason="No matching core, kernel entry or Python traceback is present in the accessible logs",
    )
    reproduced = SHARED / "eval_isolation_fault.json"
    if reproduced.exists():
        result["crash"]["reproduction"] = json.loads(reproduced.read_text())
    with NamedTemporaryFile(mode="w", dir=SHARED, prefix=".checkpoint_100k_audit.", delete=False) as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    os.replace(stream.name, SHARED / "checkpoint_100k_audit.json")
    print(json.dumps(result["checks"], indent=2))
    raise SystemExit(0 if result["strict_resume_pass"] else 78)
