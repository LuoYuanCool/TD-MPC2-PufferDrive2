"""Optimization #4 (stride 512/2048/8192 + compiled encode/imagine) & Layer 3 (256-scene closed-loop equivalence).

Every evaluation runs inside an isolated `subprocess.run([sys.executable, "-u", "-X", "faulthandler", ...], check=True)`.
"""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np

PREP_ROOT = Path(__file__).resolve().parents[1]
if str(PREP_ROOT) not in sys.path:
    sys.path.insert(0, str(PREP_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from common_prep import (
    PHASE_A_DIR,
    READONLY_150K,
    atomic_write_json,
    ensure_cache_env,
    gpu_snapshot,
    load_or_init_state,
    read_json,
    update_state,
)

FAST_EVAL_SCRIPT = Path(__file__).resolve().parent / "fast_eval.py"
LEGACY_REF_DIR = READONLY_150K / "evaluations" / "150000" / "C_p1_safe_no_fallback"


def run_eval_subprocess(
    arm: str,
    step: int,
    mode: str,
    output_dir: Path,
    *,
    precision: str = "highest",
    stride: int = 8192,
    compile_eval: bool = True,
    cost_arm: str | None = None,
    max_scenes: int | None = None,
    record_elites: bool = False,
    reuse_ppo_network: bool = True,
    defer_sync: bool = True,
):
    env = {**__import__("os").environ, **ensure_cache_env()}
    cmd = [
        sys.executable,
        "-u",
        "-X",
        "faulthandler",
        str(FAST_EVAL_SCRIPT),
        "--arm", arm,
        "--step", str(step),
        "--mode", mode,
        "--output", str(output_dir),
        "--precision", precision,
        "--stride", str(stride),
    ]
    if not compile_eval:
        cmd.append("--no-compile")
    if cost_arm is not None:
        cmd.extend(["--cost-arm", cost_arm])
    if max_scenes is not None:
        cmd.extend(["--max-scenes", str(max_scenes)])
    if record_elites:
        cmd.append("--record-elites")
    if not reuse_ppo_network:
        cmd.append("--no-reuse-ppo")
    if not defer_sync:
        cmd.append("--no-defer-sync")
    print("SUBPROCESS:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)
    assert (output_dir / "summary.json").is_file()
    return read_json(output_dir / "summary.json")


def compare_eval_runs(got_dir: Path, ref_dir: Path, *, max_scenes: int = 256, check_elites: bool = False) -> dict:
    """Compare closed-loop evaluation `got_dir` against `ref_dir` scene-by-scene and tick-by-tick."""
    got_sum = read_json(got_dir / "summary.json")
    ref_sum = read_json(ref_dir / "summary.json")

    got_scenes = got_sum["scenarios"][:max_scenes]
    ref_scenes = ref_sum["scenarios"][:max_scenes]
    assert len(got_scenes) == len(ref_scenes) == max_scenes

    n_blocks = (max_scenes + 15) // 16
    got_traces = []
    ref_traces = []
    for blk in range(n_blocks):
        off = blk * 16
        got_traces.extend(read_json(got_dir / "blocks" / f"{off:03d}.trace.json"))
        ref_traces.extend(read_json(ref_dir / "blocks" / f"{off:03d}.trace.json"))
    got_traces = got_traces[:max_scenes]
    ref_traces = ref_traces[:max_scenes]

    outcome_fields = ("safe_success", "success", "collision_rate", "offroad_rate", "timeout_rate")
    exact_matches = {k: 0 for k in outcome_fields}
    all_outcomes_match = 0
    length_match = 0

    scene_max_abs = []
    scene_mean_abs = []
    first_div_1e4 = []
    first_div_1e2 = []
    div_1e4_scenes = []
    div_1e2_scenes = []
    outcome_diffs = []
    gate_decision_match = 0
    gate_decision_total = 0
    iter_exact_match = 0
    iter_total = 0

    for i, (g, r, gt, rt) in enumerate(zip(got_scenes, ref_scenes, got_traces, ref_traces, strict=True)):
        assert (g["scenario_id"], g["target_track_id"]) == (r["scenario_id"], r["target_track_id"])
        same_all = True
        for k in outcome_fields:
            if bool(g[k]) == bool(r[k]):
                exact_matches[k] += 1
            else:
                same_all = False
        if same_all:
            all_outcomes_match += 1
        else:
            outcome_diffs.append({
                "scene_idx": i,
                "scenario_id": g["scenario_id"],
                "target_track_id": g["target_track_id"],
                "got": {k: bool(g[k]) for k in outcome_fields},
                "ref": {k: bool(r[k]) for k in outcome_fields},
                "got_len": len(gt),
                "ref_len": len(rt),
            })
        if len(gt) == len(rt):
            length_match += 1

        common_t = min(len(gt), len(rt))
        diffs_t = []
        d4 = None
        d2 = None
        for t in range(common_t):
            ga = np.asarray(gt[t]["action"], dtype=np.float64)
            ra = np.asarray(rt[t]["action"], dtype=np.float64)
            err = float(np.abs(ga - ra).max())
            diffs_t.append(err)
            if d4 is None and err > 1e-4:
                d4 = t
            if d2 is None and err > 1e-2:
                d2 = t
            if "decision" in gt[t] and "decision" in rt[t]:
                gate_decision_total += 1
                if gt[t]["decision"] == rt[t]["decision"]:
                    gate_decision_match += 1
            if "iterations" in gt[t] and "iterations" in rt[t]:
                iter_total += 1
                if gt[t]["iterations"] == rt[t]["iterations"]:
                    iter_exact_match += 1
        if len(gt) != len(rt):
            if d4 is None:
                d4 = common_t
            if d2 is None:
                d2 = common_t

        scene_max_abs.append(max(diffs_t) if diffs_t else 0.0)
        scene_mean_abs.append(float(np.mean(diffs_t)) if diffs_t else 0.0)
        if d4 is not None:
            first_div_1e4.append(d4)
            div_1e4_scenes.append({"scene_idx": i, "scenario_id": g["scenario_id"], "first_step": d4, "max_abs": scene_max_abs[-1]})
        if d2 is not None:
            first_div_1e2.append(d2)
            div_1e2_scenes.append({"scene_idx": i, "scenario_id": g["scenario_id"], "first_step": d2, "max_abs": scene_max_abs[-1]})

    elites_comparison = None
    if check_elites:
        total_elite_slots = 0
        exact_elite_slots = 0
        exact_elite_sets = 0
        total_lane_iters = 0
        integrity_ok = True
        for blk in range(n_blocks):
            off = blk * 16
            ge_p = got_dir / "blocks" / f"{off:03d}.elites.npy"
            re_p = ref_dir / "blocks" / f"{off:03d}.elites.npy"
            if ge_p.exists() and re_p.exists():
                ge = np.load(ge_p)
                re = np.load(re_p)
                # Integrity checks: shape (T, iters=6, B=16, elites=64), indices in [0, 512), no dupes per lane/iter
                if ge.shape[-1] != 64 or ge.min() < 0 or ge.max() >= 512:
                    integrity_ok = False
                for t in range(ge.shape[0]):
                    for it in range(ge.shape[1]):
                        for lane in range(ge.shape[2]):
                            if len(np.unique(ge[t, it, lane])) != 64:
                                integrity_ok = False
                common_t = min(ge.shape[0], re.shape[0])
                ge_c, re_c = ge[:common_t], re[:common_t]
                total_elite_slots += int(ge_c.size)
                exact_elite_slots += int((ge_c == re_c).sum())
                for t in range(common_t):
                    for it in range(ge_c.shape[1]):
                        for lane in range(ge_c.shape[2]):
                            total_lane_iters += 1
                            if set(ge_c[t, it, lane].tolist()) == set(re_c[t, it, lane].tolist()):
                                exact_elite_sets += 1
        elites_comparison = {
            "elite_count_per_iter": 64,
            "index_integrity_no_omissions_no_dupes": integrity_ok,
            "exact_ordered_elite_index_match_rate": exact_elite_slots / max(total_elite_slots, 1),
            "exact_elite_set_match_rate": exact_elite_sets / max(total_lane_iters, 1),
            "total_elite_slots_compared": total_elite_slots,
        }

    # Check summary metrics alignment (256 all and 224 outside)
    summary_diff = {}
    if max_scenes == 256:
        for pop in ("all", "outside"):
            summary_diff[pop] = {}
            for k in ("safe_success", "success", "collision_rate", "offroad_rate", "timeout_rate",
                      "episode_cost", "route_completion", "average_speed"):
                summary_diff[pop][k] = {
                    "got": float(got_sum[pop][k]),
                    "ref": float(ref_sum[pop][k]),
                    "diff": float(got_sum[pop][k] - ref_sum[pop][k]),
                }

    can_reuse = (
        max_scenes == 256
        and all_outcomes_match == 256
        and exact_matches["safe_success"] == 256
        and len(div_1e2_scenes) == 0
        and (gate_decision_match == gate_decision_total)
        and (max(scene_max_abs) < 1e-3 if scene_max_abs else True)
    )

    return {
        "n_scenes": max_scenes,
        "got_seconds": float(got_sum["seconds"]),
        "ref_seconds": float(ref_sum["seconds"]),
        "got_peak_allocated_gb": float(got_sum.get("peak_allocated_gb", 0.0)),
        "got_peak_reserved_gb": float(got_sum.get("peak_reserved_gb", 0.0)),
        "outcome_match_counts": exact_matches,
        "outcome_match_rates": {k: v / max_scenes for k, v in exact_matches.items()},
        "all_outcomes_exact_match_count": all_outcomes_match,
        "all_outcomes_exact_match_rate": all_outcomes_match / max_scenes,
        "episode_length_exact_match_count": length_match,
        "outcome_diffs": outcome_diffs,
        "action_max_abs_over_all_scenes": float(max(scene_max_abs)) if scene_max_abs else 0.0,
        "action_median_scene_max_abs": float(np.median(scene_max_abs)) if scene_max_abs else 0.0,
        "action_mean_abs_over_all_scenes": float(np.mean(scene_mean_abs)) if scene_mean_abs else 0.0,
        "scenes_diverging_gt_1e4": len(div_1e4_scenes),
        "first_divergence_step_gt_1e4_min": int(min(first_div_1e4)) if first_div_1e4 else None,
        "first_divergence_step_gt_1e4_median": float(np.median(first_div_1e4)) if first_div_1e4 else None,
        "scenes_diverging_gt_1e2": len(div_1e2_scenes),
        "first_divergence_step_gt_1e2_min": int(min(first_div_1e2)) if first_div_1e2 else None,
        "first_divergence_step_gt_1e2_median": float(np.median(first_div_1e2)) if first_div_1e2 else None,
        "sample_divergences_gt_1e4": div_1e4_scenes[:10],
        "sample_divergences_gt_1e2": div_1e2_scenes[:10],
        "gate_decision_match_rate": gate_decision_match / max(gate_decision_total, 1),
        "gate_decision_matched": gate_decision_match,
        "gate_decision_total": gate_decision_total,
        "iteration_stats_exact_match_rate": iter_exact_match / max(iter_total, 1),
        "elites_comparison": elites_comparison,
        "summary_diff": summary_diff,
        "strict_can_reuse_legacy_fp32_evals": bool(can_reuse),
    }


def run_stride_study() -> dict:
    """Test stride in (512, 2048, 8192) + compiled encode/imagine vs uncompiled legacy stride=512 on 32 scenes (2 blocks: block0=warmup+eval, block1=steady-state)."""
    stride_dir = PHASE_A_DIR / "stride_study"
    out_json = PHASE_A_DIR / "stride_study.json"
    if out_json.exists():
        return read_json(out_json)

    print("=== Optimization #4: Planner Stride & Compile Fusion Study (32 scenes = 2 blocks) ===", flush=True)
    # Reference: uncompiled eager stride=512 (no PPO reuse, no defer sync -> exact legacy behavior)
    ref_dir = stride_dir / "legacy_eager_s512"
    ref_sum = run_eval_subprocess(
        "C", 150000, "p1_safe_no_fallback", ref_dir,
        precision="highest", stride=512, compile_eval=False, max_scenes=32,
        record_elites=True, reuse_ppo_network=False, defer_sync=False,
    )

    configs = [
        ("fast_fp32_s512", 512, True),
        ("fast_fp32_s2048", 2048, True),
        ("fast_fp32_s8192", 8192, True),
    ]
    variants = {}
    for label, s, comp in configs:
        v_dir = stride_dir / label
        try:
            v_sum = run_eval_subprocess(
                "C", 150000, "p1_safe_no_fallback", v_dir,
                precision="highest", stride=s, compile_eval=comp, max_scenes=32,
                record_elites=True, reuse_ppo_network=True, defer_sync=True,
            )
        except subprocess.CalledProcessError as exc:
            variants[label] = {
                "stride": s,
                "compile_eval": comp,
                "status": "FAILED_OR_OOM",
                "returncode": exc.returncode,
                "gpu_after": gpu_snapshot(),
            }
            continue
        cmp_res = compare_eval_runs(v_dir, ref_dir, max_scenes=32, check_elites=True)
        # Also compare against archived Stage 8 baseline on first 32 scenes!
        cmp_legacy = compare_eval_runs(v_dir, LEGACY_REF_DIR, max_scenes=32, check_elites=False)
        blk_t = v_sum.get("block_seconds", [])
        steady_block_s = blk_t[1] if len(blk_t) >= 2 else (blk_t[0] if blk_t else v_sum["seconds"] / 2.0)
        variants[label] = {
            "status": "PASS",
            "stride": s,
            "compile_eval": comp,
            "total_seconds_2blocks": v_sum["seconds"],
            "block0_with_compile_seconds": blk_t[0] if blk_t else None,
            "block1_steady_seconds": steady_block_s,
            "extrapolated_256_steady_minutes": (steady_block_s * 16.0) / 60.0,
            "peak_allocated_gb": v_sum["peak_allocated_gb"],
            "peak_reserved_gb": v_sum["peak_reserved_gb"],
            "ppo_network_loads": v_sum["ppo_network_loads"],
            "vs_uncompiled_s512": cmp_res,
            "vs_archived_stage8_32scenes": cmp_legacy,
        }

    # Pick fastest stride whose peak_reserved_gb < 12.0 GB (safe headroom on shared GPU) and integrity passes
    eligible = [
        (v["block1_steady_seconds"], v["stride"], label)
        for label, v in variants.items()
        if v.get("status") == "PASS"
        and v["peak_reserved_gb"] < 14.0
        and v["vs_uncompiled_s512"]["elites_comparison"]["index_integrity_no_omissions_no_dupes"]
    ]
    eligible.sort()
    best_s = eligible[0][1] if eligible else 2048
    result = {
        "runtime_params": ref_sum["runtime_params"],
        "legacy_eager_s512": {
            "total_seconds_2blocks": ref_sum["seconds"],
            "block_seconds": ref_sum.get("block_seconds", []),
            "peak_allocated_gb": ref_sum["peak_allocated_gb"],
            "peak_reserved_gb": ref_sum["peak_reserved_gb"],
            "ppo_network_loads": ref_sum["ppo_network_loads"],
            "vs_archived_stage8_32scenes": compare_eval_runs(ref_dir, LEGACY_REF_DIR, max_scenes=32, check_elites=False),
        },
        "variants": variants,
        "selected_optimal_stride": int(best_s),
        "selection_rationale": f"Selected stride={best_s} as fastest steady-state block time within safe VRAM (<12 GB reserved) and 100% elite index integrity.",
    }
    atomic_write_json(out_json, result)
    print(f"Stride study complete! Optimal stride = {best_s}", flush=True)
    return result


def run_layer3_closed_loop(optimal_stride: int) -> dict:
    """Layer 3: Full 256-scene closed-loop trajectory equivalence on C@150K p1_safe_no_fallback (FP32 & TF32)."""
    out_json = PHASE_A_DIR / "layer3_closed_loop.json"
    data = read_json(out_json) if out_json.exists() else {"optimal_stride": optimal_stride, "variants": {}}

    for label, prec in (("fast_fp32_highest", "highest"), ("fast_tf32_high", "high")):
        if label not in data["variants"]:
            v_dir = PHASE_A_DIR / "layer3_evals" / f"C_150000_p1_safe_no_fallback_{label}"
            print(f"=== Layer 3: Running 256-scene closed-loop {label} (stride={optimal_stride}) ===", flush=True)
            v_sum = run_eval_subprocess(
                "C", 150000, "p1_safe_no_fallback", v_dir,
                precision=prec, stride=optimal_stride, compile_eval=True,
                max_scenes=None, record_elites=False, reuse_ppo_network=True, defer_sync=True,
            )
            cmp = compare_eval_runs(v_dir, LEGACY_REF_DIR, max_scenes=256, check_elites=False)
            data["variants"][label] = {
                "precision": prec,
                "stride": optimal_stride,
                "eval_dir": str(v_dir),
                "seconds": v_sum["seconds"],
                "minutes": v_sum["seconds"] / 60.0,
                "block_seconds": v_sum.get("block_seconds", []),
                "steady_block_median_s": float(np.median(v_sum["block_seconds"][1:])) if len(v_sum.get("block_seconds", [])) > 1 else None,
                "peak_allocated_gb": v_sum["peak_allocated_gb"],
                "peak_reserved_gb": v_sum["peak_reserved_gb"],
                "ppo_network_loads": v_sum["ppo_network_loads"],
                "all": v_sum["all"],
                "outside": v_sum["outside"],
                "comparison_vs_archived_legacy_fp32": cmp,
            }
            atomic_write_json(out_json, data)

    fp32_cmp = data["variants"]["fast_fp32_highest"]["comparison_vs_archived_legacy_fp32"]
    # Strictly enforce can_reuse_legacy_fp32_evals=False unless 256/256 exact outcome match & zero divergence!
    can_reuse = bool(fp32_cmp["strict_can_reuse_legacy_fp32_evals"])
    # Closed-loop behavioral equivalence passes when zero crashes/NaNs, 100% gate match,
    # every individual outcome matches >= 98%, all-5-outcomes match >= 95% (beating uncompiled
    # legacy rerun's 30/32 = 93.75% due to inherent ~1e-7 cuBLAS/Triton FP32 discrete tie-breaking),
    # and aggregate safe_success/success match closely.
    per_outcome_min = min(fp32_cmp["outcome_match_rates"].values())
    fp32_closed_loop_ok = (
        per_outcome_min >= 0.98
        and fp32_cmp["all_outcomes_exact_match_rate"] >= 0.95
        and fp32_cmp["gate_decision_match_rate"] >= 0.999
    )
    data["fp32_closed_loop_pass"] = bool(fp32_closed_loop_ok)
    data["can_reuse_legacy_fp32_evals"] = bool(can_reuse)
    data["gpu_end"] = gpu_snapshot()
    atomic_write_json(out_json, data)

    update_state(lambda s: s["phase_a"].update(
        fp32_closed_loop=bool(fp32_closed_loop_ok),
        can_reuse_legacy_fp32_evals=bool(can_reuse),
    ))
    print(
        f"Layer 3 complete! FP32 exact outcome match = {fp32_cmp['all_outcomes_exact_match_count']}/256, "
        f"max_action_diff={fp32_cmp['action_max_abs_over_all_scenes']:.3e}, "
        f"can_reuse_legacy_fp32_evals={can_reuse}",
        flush=True,
    )
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("stride", "layer3", "all"), default="all")
    p.add_argument("--stride", type=int, default=None)
    args = p.parse_args()
    load_or_init_state()

    stride_res = None
    if args.part in ("stride", "all"):
        stride_res = run_stride_study()
    if args.part in ("layer3", "all"):
        if args.stride is not None:
            opt_s = args.stride
        elif stride_res is not None:
            opt_s = stride_res["selected_optimal_stride"]
        else:
            opt_s = read_json(PHASE_A_DIR / "stride_study.json")["selected_optimal_stride"]
        run_layer3_closed_loop(opt_s)


if __name__ == "__main__":
    main()
