"""Phase A Unified Benchmark (strictly excluding compile warmup, >=3 repeats, median & P95).

Measures for Arms A, B, C across:
  - legacy_stage8_fp32: CPU Replay + uncompiled online Planner + Stage 8 v2 update (fused_phys=True on B/C, StrictCapture)
  - fast_fp32_highest:  GPU Replay (1M capacity) + compiled FastOnlinePlanner + compiled+captured update, FP32 ('highest')
  - fast_tf32_high:     GPU Replay (1M capacity) + compiled FastOnlinePlanner + compiled+captured update, TF32 ('high')

All runs are temporary in-memory measurements (ZERO formal training updates/checkpoints written).
"""
import argparse
import gc
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pynvml
import torch

PREP_ROOT = Path(__file__).resolve().parents[1]
if str(PREP_ROOT) not in sys.path:
    sys.path.insert(0, str(PREP_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from common_prep import (
    PHASE_A_DIR,
    atomic_write_json,
    ensure_cache_env,
    gpu_snapshot,
    load_or_init_state,
    read_json,
    update_state,
)

ensure_cache_env()

import gpu_replay
import fast_learner
from common_v2 import INITIAL, Replay, configure_device, make_env
from lifecycle05 import LifecycleCollector
from runtime import PROTOCOL, Rollout, restore_rng
from check03 import Planner


def load_initial_any_device(agent, env, collector, replay, planner, path=INITIAL):
    """Exact equivalent of runtime.load_initial supporting GPU-resident Replay verification."""
    s = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    assert s["protocol"] == PROTOCOL
    assert s["step"] == agent.cfg.seed_steps and s["updates"] == 0
    env.restore(s["env"])
    collector.restore(s["collector"])
    replay.install(s["buffer"])
    restored = replay._buffer._storage._storage
    expected = s["buffer"]["buffer"]["_storage"]["_storage"]
    for name, field in expected.items():
        data = restored[name][: len(field)].detach().cpu()
        if field.is_floating_point():
            torch.testing.assert_close(data, field, rtol=0, atol=0, equal_nan=True)
        elif not torch.equal(data, field):
            raise RuntimeError(f"Initial Replay differs in {name}")
    assert restored.keys() == expected.keys()
    assert replay._buffer._writer.state_dict() == s["buffer"]["buffer"]["_writer"]
    planner.plan_mean.zero_()
    restore_rng(s["rng"])
    return s["step"], s["episodes_jsonl"]


def nvml_gpu_util():
    try:
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
    except Exception:
        return None


def summarize_samples(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "raw": [float(x) for x in arr],
    }


def benchmark_one(arm: str, variant: str, *, repeats: int = 3, ticks_per_repeat: int = 8) -> dict:
    """Measure compile warmup separately, then run `repeats` independent timed blocks of `ticks_per_repeat` ticks (16 env steps/tick = 128 env steps & 128 sequential updates per repeat)."""
    print(f"[Benchmark] arm={arm} variant={variant} repeats={repeats} ticks/rep={ticks_per_repeat}", flush=True)
    if variant == "legacy_stage8_fp32":
        prec = "highest"
        use_gpu_replay = False
        compile_update = False
        compile_planner = False
        fused_phys = (arm in ("B", "C"))
    elif variant == "fast_fp32_highest":
        prec = "highest"
        use_gpu_replay = True
        compile_update = True
        compile_planner = True
        fused_phys = (arm in ("B", "C"))
    elif variant == "fast_tf32_high":
        prec = "high"
        use_gpu_replay = True
        compile_update = True
        compile_planner = True
        fused_phys = (arm in ("B", "C"))
    else:
        raise ValueError(variant)

    fast_learner.set_matmul_precision(prec)
    gpu_before = gpu_snapshot()
    agent, _ = fast_learner.make_stage9_v2(arm, fused_phys=fused_phys, compile_update=compile_update)
    env = make_env(agent.cfg)
    collector = LifecycleCollector(env)
    replay = gpu_replay.GPUReplay(agent.cfg, storage_device="cuda:0") if use_gpu_replay else Replay(agent.cfg)
    planner = (
        fast_learner.FastOnlinePlanner(agent, env.size, compile_planner=compile_planner)
        if compile_planner
        else Planner(agent, env.size)
    )

    roll = None
    try:
        step, _ = load_initial_any_device(agent, env, collector, replay, planner, INITIAL)
        if use_gpu_replay:
            roll = fast_learner.FastRollout(agent, env, collector, replay, planner, capture=True, use_batched_indices=True)
        else:
            roll = fast_learner.FastRollout(agent, env, collector, replay, planner, capture=True, use_batched_indices=False)

        # 1. Separate compile & CUDA Graph capture warmup (excluded from formal benchmark!)
        t_warm0 = perf_counter()
        ep_log = StringIO()
        # Run 2 full ticks (32 env steps + 32 updates) to guarantee full compile + graph capture + steady JIT state
        for _ in range(2):
            roll.run_tick(step, env.size, ep_log)
            step += env.size
        torch.cuda.synchronize()
        compile_warmup_seconds = perf_counter() - t_warm0

        # 2. Micro-benchmarks (standalone online planner call & standalone gradient update) over >= 3 repeats
        planner_ms_runs = []
        update_ms_runs = []
        e2e_sps_runs = []
        grad_sps_runs = []
        gpu_utils = []
        peak_alloc_gbs = []
        peak_res_gbs = []

        # Standalone planner timing (3 repeats, each repeat = 16 calls)
        first_arr = np.zeros(env.size, dtype=bool)
        for _ in range(repeats):
            t0 = perf_counter()
            for _ in range(16):
                planner.step_actions(env.obs, first_arr, mode="full_spowl", evaluation=False)
            torch.cuda.synchronize()
            planner_ms_runs.append(((perf_counter() - t0) * 1000.0) / 16.0)

        # Standalone gradient update timing (3 repeats, each repeat = 64 sequential updates with Replay sampling)
        agent.terminal_weight.fill_(0.5)
        for _ in range(repeats):
            if use_gpu_replay:
                ixs = replay.pregenerate_update_indices(64)
            torch.cuda.synchronize()
            t0 = perf_counter()
            for i in range(64):
                if use_gpu_replay:
                    batch = replay.gather_packed_window(ixs[i])
                else:
                    batch = replay.packed_window(replay.sample_updates(1)[0])
                roll.update(*batch)
            torch.cuda.synchronize()
            dt = perf_counter() - t0
            update_ms_runs.append((dt * 1000.0) / 64.0)
            grad_sps_runs.append(64.0 / dt)

        # End-to-end environment-step SPS timing (3 repeats, each repeat = ticks_per_repeat * 16 env steps & updates)
        tick_plan_ms = []
        tick_env_ms = []
        tick_upd_ms = []
        for _ in range(repeats):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = perf_counter()
            u_samples = []
            for _ in range(ticks_per_repeat):
                roll.run_tick(step, env.size, ep_log)
                step += env.size
                tick_plan_ms.append(roll.last_plan_ms)
                tick_env_ms.append(roll.last_env_ms)
                tick_upd_ms.append(roll.last_update_ms)
                u = nvml_gpu_util()
                if u is not None:
                    u_samples.append(u)
            torch.cuda.synchronize()
            dt = perf_counter() - t0
            env_steps = ticks_per_repeat * env.size
            e2e_sps_runs.append(env_steps / dt)
            if u_samples:
                gpu_utils.append(float(np.mean(u_samples)))
            peak_alloc_gbs.append(torch.cuda.max_memory_allocated() / 1e9)
            peak_res_gbs.append(torch.cuda.max_memory_reserved() / 1e9)

        e2e_stat = summarize_samples(e2e_sps_runs)
        grad_sps_stat = summarize_samples(grad_sps_runs)
        upd_ms_stat = summarize_samples(update_ms_runs)
        plan_ms_stat = summarize_samples(planner_ms_runs)

        # Stage 9 500K hours strictly from measured end-to-end env-step SPS!
        stage9_500k_hours_median = 500_000.0 / e2e_stat["median"] / 3600.0
        stage9_500k_hours_p95_slow = 500_000.0 / e2e_stat["min"] / 3600.0

        res = {
            "arm": arm,
            "variant": variant,
            "precision": prec,
            "gpu_replay": use_gpu_replay,
            "compile_update": compile_update,
            "compile_planner": compile_planner,
            "repeats": repeats,
            "ticks_per_repeat": ticks_per_repeat,
            "env_steps_per_repeat": ticks_per_repeat * env.size,
            "compile_warmup_seconds": float(compile_warmup_seconds),
            "e2e_env_sps": e2e_stat,
            "grad_update_sps": grad_sps_stat,
            "single_update_ms": upd_ms_stat,
            "online_planner_ms": plan_ms_stat,
            "tick_breakdown_ms": {
                "planner": summarize_samples(tick_plan_ms),
                "env_and_replay_write": summarize_samples(tick_env_ms),
                "16_sequential_updates": summarize_samples(tick_upd_ms),
            },
            "gpu_utilization_pct": summarize_samples(gpu_utils) if gpu_utils else None,
            "peak_allocated_gb": float(max(peak_alloc_gbs)),
            "peak_reserved_gb": float(max(peak_res_gbs)),
            "stage9_500k_train_only_hours_from_e2e_sps_median": float(stage9_500k_hours_median),
            "stage9_500k_train_only_hours_from_e2e_sps_worst_repeat": float(stage9_500k_hours_p95_slow),
            "replay_vram_audit": replay.vram_audit if use_gpu_replay else None,
            "gpu_snapshot_before": gpu_before,
            "gpu_snapshot_after": gpu_snapshot(),
        }
        print(
            f"  [{arm}/{variant}] e2e_SPS={e2e_stat['median']:.2f} (p95={e2e_stat['p95']:.2f}) | "
            f"grad_SPS={grad_sps_stat['median']:.1f} ({upd_ms_stat['median']:.2f} ms/upd) | "
            f"plan={plan_ms_stat['median']:.2f} ms | peak={res['peak_allocated_gb']:.2f} GB | "
            f"500K_ETA={stage9_500k_hours_median:.2f}h",
            flush=True,
        )
        return res
    finally:
        env.close()
        del roll, planner, replay, collector, env, agent
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=["A", "B", "C"])
    p.add_argument("--variants", nargs="+", default=["legacy_stage8_fp32", "fast_fp32_highest", "fast_tf32_high"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--ticks", type=int, default=8)
    p.add_argument("--in-process", action="store_true")
    args = p.parse_args()

    ensure_cache_env()
    load_or_init_state()

    out_path = PHASE_A_DIR / "benchmark_results.json"
    data = read_json(out_path) if out_path.exists() else {"results": {}, "gpu_start": gpu_snapshot()}
    pairs = [(arm, var) for arm in args.arms for var in args.variants]

    if not args.in_process and len(pairs) > 1:
        env_vars = {**os.environ, **ensure_cache_env()}
        for arm, var in pairs:
            key = f"{arm}/{var}"
            data = read_json(out_path) if out_path.exists() else data
            if key in data["results"]:
                print(f"[Benchmark] Skipping cached {key}", flush=True)
                continue
            cmd = [
                sys.executable, "-u", "-X", "faulthandler",
                str(Path(__file__).resolve()),
                "--arms", arm, "--variants", var,
                "--repeats", str(args.repeats), "--ticks", str(args.ticks),
                "--in-process",
            ]
            subprocess.run(cmd, env=env_vars, check=True)
        data = read_json(out_path)
    else:
        configure_device()
        for arm, var in pairs:
            key = f"{arm}/{var}"
            if key not in data["results"]:
                data["results"][key] = benchmark_one(arm, var, repeats=args.repeats, ticks_per_repeat=args.ticks)
                atomic_write_json(out_path, data)

    # Mark tf32_benchmark = True once all A/B/C TF32 benchmarks are recorded
    tf32_done = all(f"{a}/fast_tf32_high" in data["results"] for a in ("A", "B", "C"))
    if tf32_done:
        update_state(lambda s: s["phase_a"].update(tf32_benchmark=True))
    data["gpu_end"] = gpu_snapshot()
    atomic_write_json(out_path, data)
    print("Benchmarks complete and saved to", out_path, flush=True)


if __name__ == "__main__":
    main()
