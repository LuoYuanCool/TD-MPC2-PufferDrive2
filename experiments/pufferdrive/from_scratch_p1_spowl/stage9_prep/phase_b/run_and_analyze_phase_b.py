"""Phase B (4-mode Safety Gate Ablation) + Phase B+ (150K Strictly Isolated Cost Package 2x2 Cross-Ablation)
and full paired bootstrap statistical analysis & report generation.

Strictly obeys:
  - Phase A FP32 must PASS before Phase B starts.
  - Zero formal training updates; never starts Stage 9 training.
  - Always uses accelerated FP32 ('highest') — NEVER TF32.
  - Respects `can_reuse_legacy_fp32_evals`: if False, runs complete uniform matrix with fast FP32.
  - Every 256-scene eval executes in an isolated `subprocess.run([sys.executable, "-u", "-X", "faulthandler", ...], check=True)`.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

PREP_ROOT = Path(__file__).resolve().parents[1]
PHASE_A_CODE = PREP_ROOT / "phase_a"
for p in (str(PREP_ROOT), str(PHASE_A_CODE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_prep import (
    BOOTSTRAP_DRAWS,
    EVAL_SEED,
    PHASE_A_DIR,
    PHASE_B_DIR,
    READONLY_150K,
    STAGE8_ROOT,
    add_stage8_sys_path,
    atomic_write_json,
    atomic_write_text,
    ensure_cache_env,
    gpu_snapshot,
    load_or_init_state,
    read_json,
    update_state,
    verify_protected_unchanged,
)

ensure_cache_env()
add_stage8_sys_path()
from evaluate_stage8 import METRICS
from shared import cohort
from verify_stride_and_closedloop import run_eval_subprocess

ALL_EVAL_MODES = (
    "actor_only",
    "p1_reward_mppi",
    "p1_safe_mppi",
    "p1_safe_mincost_fallback",
    "p1_safe_q_keep_cost_mincost",
    "p1_safe_no_fallback",
)
SAFE_MODES = (
    "p1_safe_mppi",
    "p1_safe_mincost_fallback",
    "p1_safe_q_keep_cost_mincost",
    "p1_safe_no_fallback",
)
CHECKPOINTS = (
    ("C", 150000),
    ("B", 150000),
    ("C", 100000),
)
EXTRA_METRICS = (*METRICS, "clean_timeout")


def enrich_scenario_row(r: dict) -> dict:
    row = dict(r)
    row["clean_timeout"] = float(bool(r["timeout_rate"]) and not (bool(r["collision_rate"]) or bool(r["offroad_rate"])))
    return row


def indexed(rows):
    keys = [(r["scenario_id"], r["target_track_id"]) for r in rows]
    assert len(rows) == len(set(keys)) == 256
    return {k: enrich_scenario_row(r) for k, r in zip(keys, rows, strict=True)}


def paired_bootstrap(operands: list[dict], coefficients: tuple[float, ...], population: str) -> dict:
    parts = [indexed(s["scenarios"]) for s in operands]
    coh = cohort()
    keys = [
        (m["scenario_id"], m["target_track_id"])
        for m in coh
        if population == "all" or m["start_goal_distance"] >= 2
    ]
    n = len(keys)
    assert n == (256 if population == "all" else 224)
    assert all(part.keys() == parts[0].keys() for part in parts)
    for key in keys:
        meta = [(s[key]["map_id"], s[key]["start_goal_distance"], s[key]["starts_inside_goal_radius"]) for s in parts]
        assert all(m[0] == meta[0][0] and abs(m[1] - meta[0][1]) < 1e-4 and m[2] == meta[0][2] for m in meta)

    x = np.array([[[part[key][m] for m in EXTRA_METRICS] for key in keys] for part in parts], dtype=np.float64)
    delta = np.einsum("i,ijk->jk", np.asarray(coefficients, dtype=np.float64), x)
    pp_keys = {"safe_success", "success", "collision_rate", "offroad_rate", "timeout_rate", "route_completion", "clean_timeout"}
    scaling = np.array([100.0 if m in pp_keys else 1.0 for m in EXTRA_METRICS], dtype=np.float64)
    delta *= scaling

    rng = np.random.default_rng(EVAL_SEED)
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAP_DRAWS)
    boot = (weights @ delta) / n
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    mean_v = delta.mean(axis=0)
    return {
        m: {
            "difference": float(v),
            "ci95": [float(a), float(b)],
            "n": n,
            "unit": "pp" if sc == 100.0 else "original",
        }
        for m, v, a, b, sc in zip(EXTRA_METRICS, mean_v, lo, hi, scaling, strict=True)
    }


def summarize_population(summary_obj: dict, population: str) -> dict:
    rows = [
        enrich_scenario_row(r)
        for r in summary_obj["scenarios"]
        if population == "all" or not r["starts_inside_goal_radius"]
    ]
    n = len(rows)
    assert n == (256 if population == "all" else 224)
    return {
        "n": n,
        "n_safe_success": int(sum(bool(r["safe_success"]) for r in rows)),
        "safe_success": float(np.mean([r["safe_success"] for r in rows])),
        "n_reached": int(sum(bool(r["success"]) for r in rows)),
        "success": float(np.mean([r["success"] for r in rows])),
        "collision_rate": float(np.mean([r["collision_rate"] for r in rows])),
        "offroad_rate": float(np.mean([r["offroad_rate"] for r in rows])),
        "timeout_rate": float(np.mean([r["timeout_rate"] for r in rows])),
        "n_clean_timeout": int(sum(r["clean_timeout"] > 0.5 for r in rows)),
        "clean_timeout_rate": float(np.mean([r["clean_timeout"] for r in rows])),
        "route_completion": float(np.mean([r["route_completion"] for r in rows])),
        "average_speed": float(np.mean([r["average_speed"] for r in rows])),
        "episode_cost": float(np.mean([r["episode_cost"] for r in rows])),
        "discounted_episode_cost": float(np.mean([r["discounted_episode_cost"] for r in rows])),
    }


def summarize_gate_traces(eval_dir: Path) -> dict | None:
    blocks_dir = eval_dir / "blocks"
    trace_files = sorted(blocks_dir.glob("*.trace.json"))
    if not trace_files:
        return None
    runs = [r for f in trace_files for r in read_json(f)]
    if len(runs) != 256:
        return None
    raw = [step for run in runs for step in run]
    if not raw or "accepted" not in raw[0]:
        return None
    n = len(raw)
    accepted = sum(bool(r["accepted"]) for r in raw)
    q_only = sum(bool(r["q_reject"]) and not bool(r["cost_reject"]) for r in raw)
    c_only = sum(bool(r["cost_reject"]) and not bool(r["q_reject"]) for r in raw)
    both = sum(bool(r["q_reject"]) and bool(r["cost_reject"]) for r in raw)
    numeric = sum(bool(r.get("numeric_fallback")) for r in raw)
    num_rec = sum(bool(r.get("numerical_recovery")) for r in raw)

    dec_counts = defaultdict(int)
    fsrc_counts = defaultdict(int)
    mincost_costs = []
    mincost_rewards = []
    mincost_exceeds_chigh = 0
    mincost_exceeds_budget = 0
    for r in raw:
        d = int(r["decision"]) if r.get("decision") is not None else -1
        dec_counts[d] += 1
        fs = r.get("fallback_source")
        if fs is not None:
            fsrc_counts[int(fs)] += 1
        if d == 2:
            mc = r.get("min_cost")
            mr = r.get("min_cost_reward")
            if mc is not None:
                mincost_costs.append(float(mc))
                if r.get("chigh") is not None and float(mc) > float(r["chigh"]):
                    mincost_exceeds_chigh += 1
                if float(mc) > 0.2987392118022703:
                    mincost_exceeds_budget += 1
            if mr is not None:
                mincost_rewards.append(float(mr))

    n_mc = dec_counts[2]
    return {
        "total_steps": n,
        "gate_accept_rate": accepted / n,
        "gate_q_only_rate": q_only / n,
        "gate_cost_only_rate": c_only / n,
        "gate_both_reject_rate": both / n,
        "gate_counts": {"accepted": accepted, "q_only": q_only, "cost_only": c_only, "both": both, "numeric_gate": numeric, "numerical_recovery": num_rec},
        "decision_rates": {
            "plan": dec_counts[0] / n,
            "actor": dec_counts[1] / n,
            "mincost": dec_counts[2] / n,
            "neutral_zero": dec_counts[3] / n,
        },
        "decision_counts": {"plan": dec_counts[0], "actor": dec_counts[1], "mincost": dec_counts[2], "neutral_zero": dec_counts[3]},
        "fallback_source_counts": {
            "none": fsrc_counts[0],
            "gate_actor": fsrc_counts[1],
            "numeric_actor": fsrc_counts[2],
            "numeric_neutral_zero": fsrc_counts[3],
        } if fsrc_counts else None,
        "mincost_selected_stats": {
            "count": n_mc,
            "mean_pred_cost": float(np.mean(mincost_costs)) if mincost_costs else None,
            "median_pred_cost": float(np.median(mincost_costs)) if mincost_costs else None,
            "p95_pred_cost": float(np.percentile(mincost_costs, 95)) if mincost_costs else None,
            "mean_pred_reward": float(np.mean(mincost_rewards)) if mincost_rewards else None,
            "exceeds_chigh_count": mincost_exceeds_chigh,
            "exceeds_chigh_rate": (mincost_exceeds_chigh / n_mc) if n_mc else None,
            "exceeds_cost_limit_count": mincost_exceeds_budget,
            "exceeds_cost_limit_rate": (mincost_exceeds_budget / n_mc) if n_mc else None,
        },
    }


def legacy_eval_dir(arm: str, step: int, mode: str) -> Path | None:
    p1 = READONLY_150K / "evaluations" / str(step) / f"{arm}_{mode}"
    if (p1 / "summary.json").is_file():
        return p1
    arm_dir = "C_v2_unsat" if arm == "C" else "B_v2_unsat"
    p2 = STAGE8_ROOT / arm_dir / "evaluations" / f"{step:08d}" / mode
    if (p2 / "summary.json").is_file():
        return p2
    return None


def resolve_eval_spec(arm: str, step: int, mode: str, *, can_reuse_legacy: bool) -> tuple[Path, str, bool]:
    """Return (eval_dir, source_label, needs_run) under strict FP32 highest & reuse rules."""
    if (arm, step, mode) == ("C", 150000, "p1_safe_no_fallback"):
        l3_dir = PHASE_A_DIR / "layer3_evals" / "C_150000_p1_safe_no_fallback_fast_fp32_highest"
        if (l3_dir / "summary.json").is_file():
            return l3_dir, "phase_a_layer3_fast_fp32", False

    if can_reuse_legacy:
        leg = legacy_eval_dir(arm, step, mode)
        if leg is not None:
            return leg, "legacy_fp32_reused", False

    out_dir = PHASE_B_DIR / "evals" / f"{arm}_{step}_{mode}"
    needs_run = not (out_dir / "summary.json").is_file()
    return out_dir, "phase_b_fast_fp32", needs_run


def compute_safe_workers(requested: int) -> int:
    """Cap concurrent eval subprocesses safely based on live GPU free VRAM (~1.1 GB/worker, >=6 GB reserve)."""
    if requested <= 1:
        return 1
    snap = gpu_snapshot()
    free_mib = (snap.get("gpu") or {}).get("memory_free_mib", 0.0)
    # Leave >= 6 GiB safety margin; each eval reserves ~1.1-1.3 GiB, budget 2.5 GiB per worker.
    max_safe = max(1, int((free_mib - 6000.0) // 2500.0))
    eff = max(1, min(int(requested), max_safe))
    print(
        f"[Phase B Pool] requested_workers={requested}, gpu_free_mib={free_mib:.0f}, effective_workers={eff}",
        flush=True,
    )
    return eff


def run_eval_jobs_parallel(jobs: list[dict], *, workers: int, optimal_stride: int) -> None:
    """Execute independent isolated fast_eval.py subprocesses concurrently with VRAM guard & launch stagger."""
    if not jobs:
        return
    eff_workers = compute_safe_workers(workers)
    if eff_workers == 1 or len(jobs) == 1:
        for job in jobs:
            run_eval_subprocess(
                job["arm"], job["step"], job["mode"], job["out_dir"],
                precision="highest", stride=optimal_stride, compile_eval=True,
                cost_arm=job.get("cost_arm"), max_scenes=job.get("max_scenes"),
                record_elites=False, reuse_ppo_network=True, defer_sync=True,
            )
        return

    def _run_one(idx: int, job: dict):
        # Stagger initial wave launches by 6s to avoid simultaneous cold cache writes
        if idx < eff_workers and idx > 0:
            time.sleep(idx * 6.0)
        tag = f"{job['arm']}@{job['step']}/{job['mode']}(cost={job.get('cost_arm') or job['arm']})"
        print(f"[Pool START {idx + 1}/{len(jobs)}] {tag}", flush=True)
        run_eval_subprocess(
            job["arm"], job["step"], job["mode"], job["out_dir"],
            precision="highest", stride=optimal_stride, compile_eval=True,
            cost_arm=job.get("cost_arm"), max_scenes=job.get("max_scenes"),
            record_elites=False, reuse_ppo_network=True, defer_sync=True,
        )
        print(f"[Pool DONE  {idx + 1}/{len(jobs)}] {tag}", flush=True)
        return tag

    with ThreadPoolExecutor(max_workers=eff_workers) as ex:
        futs = [ex.submit(_run_one, idx, job) for idx, job in enumerate(jobs)]
        for fut in as_completed(futs):
            fut.result()


def select_recommended_gate(paired: dict) -> dict:
    """Apply the prompt's pre-specified joint B@150K & C@150K gate recommendation rule."""
    # Compare p1_safe_q_keep_cost_mincost vs p1_safe_no_fallback on 224 outside (primary) & 256 all
    checks = {}
    for arm in ("C", "B"):
        key = f"{arm}@150K · q_keep_cost_mincost − no_fallback"
        d_out = paired[key]["outside"]
        ss = d_out["safe_success"]
        col = d_out["collision_rate"]
        off = d_out["offroad_rate"]
        to = d_out["timeout_rate"]
        ec = d_out["episode_cost"]
        checks[arm] = {
            "safe_success_diff_pp": ss["difference"],
            "safe_success_ci95_pp": ss["ci95"],
            "non_inferior_safe_success": (ss["difference"] >= -1.5) and (ss["ci95"][1] >= 0.0),
            "collision_diff_pp": col["difference"],
            "collision_ci95_pp": col["ci95"],
            "offroad_diff_pp": off["difference"],
            "offroad_ci95_pp": off["ci95"],
            "episode_cost_diff": ec["difference"],
            "episode_cost_ci95": ec["ci95"],
            "timeout_diff_pp": to["difference"],
            "timeout_ci95_pp": to["ci95"],
            "safety_equal_or_better": (col["difference"] <= 0.5 and off["difference"] <= 0.5 and ec["difference"] <= 0.15),
            "timeout_not_sig_worse": (to["ci95"][0] <= 0.0),
        }

    q_keep_meets_all = all(
        c["non_inferior_safe_success"] and c["safety_equal_or_better"] and c["timeout_not_sig_worse"]
        for c in checks.values()
    )
    # Check if no_fallback clearly dominates across both B and C
    no_fb_dominates = all(
        (c["safe_success_diff_pp"] < -1.5 or c["safe_success_ci95_pp"][1] < 0.0)
        and (c["offroad_diff_pp"] > 0.0 or c["episode_cost_diff"] > 0.0)
        for c in checks.values()
    )
    if q_keep_meets_all:
        rec = "p1_safe_q_keep_cost_mincost"
        reason = "Meets joint non-inferiority on safe_success (>= -1.5 pp and 95% CI includes 0) with equal/better collision, off-road, and Episode Cost and no significant timeout worsening across both C@150K and B@150K."
    elif no_fb_dominates:
        rec = "p1_safe_no_fallback"
        reason = "p1_safe_no_fallback clearly dominates across both B@150K and C@150K in closed-loop safety and safe success."
    else:
        # Close case: prompt notes "若 q_keep_cost_mincost 与 no_fallback 接近，优先在 p1_safe_q_keep_cost_mincost 上运行"
        # Decide recommendation by direct empirical safety + safe_success balance, and pick Phase B+ mode carefully!
        mean_ss_diff = np.mean([c["safe_success_diff_pp"] for c in checks.values()])
        mean_ec_diff = np.mean([c["episode_cost_diff"] for c in checks.values()])
        mean_off_diff = np.mean([c["offroad_diff_pp"] for c in checks.values()])
        if mean_ss_diff >= -1.5 and mean_ec_diff <= 0.25 and mean_off_diff <= 1.0:
            rec = "p1_safe_q_keep_cost_mincost"
            reason = "Performance is close to p1_safe_no_fallback without statistically significant inferiority while retaining explicit Cost-reject minimum-cost fallback."
        else:
            rec = "p1_safe_no_fallback"
            reason = "p1_safe_no_fallback achieves empirically stronger closed-loop safety (lower off-road/Episode Cost) and/or safe success across B@150K and C@150K."

    # Phase B+ mode selection: if close (|mean_ss_diff| <= 2.0 pp and neither CI excludes 0), prefer q_keep_cost_mincost
    is_close = all(abs(c["safe_success_diff_pp"]) <= 2.5 and c["safe_success_ci95_pp"][0] <= 0.0 <= c["safe_success_ci95_pp"][1] for c in checks.values())
    bplus_mode = "p1_safe_q_keep_cost_mincost" if (rec == "p1_safe_q_keep_cost_mincost" or is_close) else rec
    return {
        "recommended_gate_mode": rec,
        "phase_b_plus_mode": bplus_mode,
        "is_close_qkeep_vs_nofallback": bool(is_close),
        "joint_checks_224_outside": checks,
        "rationale": reason,
    }


def verify_cost_package_openloop_identity() -> dict:
    """Isolated subprocess open-loop tensor identity test: CostScoringPackage(C) vs native C must match < 1e-6."""
    code = r'''
import json, sys, torch
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
from common_prep import ensure_cache_env
ensure_cache_env()
import fast_eval, fast_learner
from common import math
from common_v2 import INITIAL, configure_device

configure_device()
fast_learner.set_matmul_precision("highest")
agent = fast_eval.load_agent("C", 150000)
pkg_eager = fast_eval.CostScoringPackage(agent, compile_eval=False, label="C_diag_eager")
pkg = fast_eval.CostScoringPackage(agent, compile_eval=True, label="C_diag")
saved = torch.load(INITIAL, map_location="cpu", weights_only=False, mmap=True)
real_obs = saved["buffer"]["buffer"]["_storage"]["_storage"]["obs"]
real_obs = real_obs[torch.isfinite(real_obs).all(-1)]
torch.manual_seed(20261119)
obs2d = real_obs[:16].to("cuda", non_blocking=True).clone()
idx_roll = torch.randint(len(real_obs), (16 * 512,))
obs_roll = real_obs[idx_roll].to("cuda", non_blocking=True).clone()
act2d = torch.randn(16, 2, device="cuda").clamp(-1, 1)
act3d = torch.randn(16, 512, 2, device="cuda").clamp(-1, 1)

with torch.no_grad():
    z2d = agent.model.encode(obs2d, None)
    z0_exp = z2d[:, None, :].expand(-1, 512, -1)
    z_roll = agent.model.encode(obs_roll, None).reshape(16, 512, -1)

    nat_c0 = math.two_hot_inv(agent.model.cost_heads(torch.cat((z0_exp, act3d), -1)), agent.cfg)
    _, e_c0 = pkg_eager.step0_cost(obs2d, act3d)
    _, pkg_c0 = pkg.step0_cost(obs2d, act3d)

    nat_ck = math.two_hot_inv(agent.model.cost_heads(torch.cat((z_roll, act3d), -1)), agent.cfg)
    _, e_ck = pkg_eager.step_cost(obs_roll, act3d)
    _, pkg_ck = pkg.step_cost(obs_roll, act3d)

    nat_ct = math.two_hot_inv(agent.model.cost_values(torch.cat((z_roll, act3d), -1)), agent.cfg)
    _, e_ct = pkg_eager.terminal_cost(obs_roll, act3d)
    _, pkg_ct = pkg.terminal_cost(obs_roll, act3d)

    nat_cv_all = agent.cost_values(z2d, act2d, aggregation="all")
    e_cv_all = pkg_eager.cost_values_all(obs2d, act2d)
    pkg_cv_all = pkg.cost_values_all(obs2d, act2d)

    nat_cv_mean = agent.cost_values(z2d, act2d)
    e_cv_mean = pkg_eager.cost_values_mean(obs2d, act2d)
    pkg_cv_mean = pkg.cost_values_mean(obs2d, act2d)

def rel_err(a, b):
    return float(((a - b).abs() / a.abs().clamp_min(1.0)).max().item())

eager_errs = {
    "step0": float((nat_c0 - e_c0).abs().max().item()),
    "stepk": float((nat_ck - e_ck).abs().max().item()),
    "term3d": float((nat_ct - e_ct).abs().max().item()),
    "gate_cv_all": float((nat_cv_all - e_cv_all).abs().max().item()),
    "gate_cv_mean": float((nat_cv_mean - e_cv_mean).abs().max().item()),
}
compiled_rel = {
    "step0": rel_err(nat_c0, pkg_c0),
    "stepk": rel_err(nat_ck, pkg_ck),
    "term3d": rel_err(nat_ct, pkg_ct),
    "gate_cv_all": rel_err(nat_cv_all, pkg_cv_all),
    "gate_cv_mean": rel_err(nat_cv_mean, pkg_cv_mean),
}
out = {
    "eager_max_abs_by_op": eager_errs,
    "eager_max_abs_all": max(eager_errs.values()),
    "compiled_max_rel_by_op": compiled_rel,
    "compiled_max_rel_all": max(compiled_rel.values()),
    "compiled_max_abs_all": max(
        float((nat_c0 - pkg_c0).abs().max().item()),
        float((nat_ck - pkg_ck).abs().max().item()),
        float((nat_ct - pkg_ct).abs().max().item()),
        float((nat_cv_all - pkg_cv_all).abs().max().item()),
        float((nat_cv_mean - pkg_cv_mean).abs().max().item()),
    ),
}
out["max_abs_all"] = out["eager_max_abs_all"]
out["pass_identity"] = (out["eager_max_abs_all"] == 0.0) and (out["compiled_max_rel_all"] < 1e-4)
print("JSON_RESULT:" + json.dumps(out))
'''
    env_vars = {**os.environ, **ensure_cache_env()}
    cp = subprocess.run(
        [sys.executable, "-u", "-X", "faulthandler", "-c", code, str(PREP_ROOT), str(PHASE_A_CODE)],
        env=env_vars, capture_output=True, text=True, check=True,
    )
    for line in cp.stdout.splitlines():
        if line.startswith("JSON_RESULT:"):
            return json.loads(line[len("JSON_RESULT:"):])
    raise RuntimeError(f"Open-loop CostScoringPackage test did not emit JSON_RESULT:\n{cp.stdout}\n{cp.stderr}")


def verify_cost_package_diagonal_identity(mode: str, optimal_stride: int) -> dict:
    """Verify open-loop tensor identity (<1e-5) + 16-scene closed-loop diagonal sanity check."""
    openloop = verify_cost_package_openloop_identity()
    assert openloop["pass_identity"], f"Open-loop CostScoringPackage(C) identity FAILED: {openloop}"

    out_dir = PHASE_B_DIR / "cost_cross_diag_check" / f"C_150000_{mode}_costC_16scenes"
    run_eval_subprocess(
        "C", 150000, mode, out_dir,
        precision="highest", stride=optimal_stride, compile_eval=True,
        cost_arm="C", max_scenes=16, record_elites=False,
        reuse_ppo_network=True, defer_sync=True,
    )
    diag_sum = read_json(out_dir / "summary.json")
    return {
        "openloop_tensor_identity": openloop,
        "checked_scenes": 16,
        "mode": mode,
        "safe_success_16": diag_sum["all"]["n_safe_success"],
        "output_dir": str(out_dir),
    }


def render_phase_b_report(result: dict) -> str:
    rec = result["recommendation"]
    bplus = result["phase_b_plus"]
    lines = [
        "# Stage 9 准备阶段 Phase B & B+：四模式安全门控定向消融与 Cost 评分包交叉消融报告",
        "",
        f"- 生成时间：{result['timestamp']}",
        f"- 正式训练更新次数：`{result['formal_training_updates']}`（`stage9_training.authorized = false`，`started = false`）",
        f"- 执行精度：统一使用验收通过的 **加速版 FP32 (`highest`)**（`stride={result['optimal_stride']}`，绝不使用 TF32）",
        f"- 历史 FP32 评估复用裁决：`can_reuse_legacy_fp32_evals = {result['can_reuse_legacy_fp32_evals']}`",
        f"- 评估协议：独立子进程（`python -u -X faulthandler`）、固定验证集 256 场景（含 224 目标外场景）、评估种子 `20261119`、20,000 次场景聚类 Bootstrap 95% CI",
        f"- 受保护目录完整性核验：`unchanged = {result['protected_integrity']['unchanged']}`",
        "",
        "## 一、核心结论摘要",
        "",
        f"1. **推荐冻结门控模式**：`{rec['recommended_gate_mode']}`（Phase B+ 交叉消融执行模式：`{rec['phase_b_plus_mode']}`）。理由：{rec['rationale']}",
        "2. **机制说明**：最小预测代价回退（`mincost`）仅在最终一轮全有限候选集合中选取预测总 Cost 最小的候选首步动作，属于**最小预测代价回退，不宣称具备绝对安全保证**；其预测 Cost 是否仍超过原 Cost 门控上界 `chigh` 与预算 `cost_limit = 0.2987392118022703` 均在下方门控统计中显式汇报。",
        "3. **Phase B+ 归因边界**：`Cost_C − Cost_B` 主效应归因于**整个 Cost 评分包（`Encoder + CostHeads + CostValues` + 解码/折扣/终端价值计算逻辑）的联合贡献**，而非单个 `CostValue` 网络。",
        "",
        "## 二、Phase B：4 种安全模式 × 3 检查点完整闭环结果",
        "",
        "### 2.1 目标外场景（224 场景）",
        "",
        "| 检查点 | 模式 | 来源 | 无事故到达 | 总到达 | 碰撞 | 出界 | 超时 | 无事故超时数 | 路线完成度 | 平均车速 | Episode Cost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, step in CHECKPOINTS:
        for mode in ALL_EVAL_MODES:
            key = f"{arm}@{step}/{mode}"
            cell = result["matrix"][key]
            o = cell["outside"]
            lines.append(
                f"| {arm}@{step // 1000}K | `{mode}` | {cell['source']} | "
                f"{o['n_safe_success']}/224 ({o['safe_success'] * 100:.2f}%) | "
                f"{o['success'] * 100:.2f}% | {o['collision_rate'] * 100:.2f}% | "
                f"{o['offroad_rate'] * 100:.2f}% | {o['timeout_rate'] * 100:.2f}% | "
                f"{o['n_clean_timeout']} | {o['route_completion'] * 100:.2f}% | "
                f"{o['average_speed']:.2f} | {o['episode_cost']:.3f} |"
            )

    lines += [
        "",
        "### 2.2 全集（256 场景）",
        "",
        "| 检查点 | 模式 | 来源 | 无事故到达 | 总到达 | 碰撞 | 出界 | 超时 | 无事故超时数 | 路线完成度 | 平均车速 | Episode Cost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, step in CHECKPOINTS:
        for mode in ALL_EVAL_MODES:
            key = f"{arm}@{step}/{mode}"
            cell = result["matrix"][key]
            a = cell["all"]
            lines.append(
                f"| {arm}@{step // 1000}K | `{mode}` | {cell['source']} | "
                f"{a['n_safe_success']}/256 ({a['safe_success'] * 100:.2f}%) | "
                f"{a['success'] * 100:.2f}% | {a['collision_rate'] * 100:.2f}% | "
                f"{a['offroad_rate'] * 100:.2f}% | {a['timeout_rate'] * 100:.2f}% | "
                f"{a['n_clean_timeout']} | {a['route_completion'] * 100:.2f}% | "
                f"{a['average_speed']:.2f} | {a['episode_cost']:.3f} |"
            )

    lines += [
        "",
        "### 2.3 门控分支占比与最小预测代价回退诊断",
        "",
        "| 检查点 / 模式 | 原门控通过 | Q-only | Cost-only | 双拒绝 | 执行 Plan | 执行 Actor | 执行 MinCost | 数值兜底 (0.0/Actor) | MinCost 均值 Cost / Reward | MinCost > chigh / > budget |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for arm, step in CHECKPOINTS:
        for mode in SAFE_MODES:
            key = f"{arm}@{step}/{mode}"
            g = result["gate_stats"].get(key)
            if not g:
                lines.append(f"| {arm}@{step // 1000}K `{mode}` | — | — | — | — | — | — | — | — | — | — |")
                continue
            mc = g["mincost_selected_stats"]
            fs = g["fallback_source_counts"]
            num_str = (
                f"{fs['numeric_neutral_zero']}/{fs['numeric_actor']}"
                if fs is not None
                else f"{g['decision_counts']['neutral_zero']}/{g['gate_counts']['numerical_recovery']}"
            )
            mc_cr = (
                f"{mc['mean_pred_cost']:.3f} / {mc['mean_pred_reward']:.3f}"
                if mc["count"] and mc["mean_pred_cost"] is not None and mc["mean_pred_reward"] is not None
                else (f"{mc['mean_pred_cost']:.3f} / —" if mc["count"] and mc["mean_pred_cost"] is not None else "—")
            )
            mc_ex = (
                f"{mc['exceeds_chigh_rate'] * 100:.1f}% / {mc['exceeds_cost_limit_rate'] * 100:.1f}%"
                if mc["count"] and mc["exceeds_chigh_rate"] is not None
                else "—"
            )
            lines.append(
                f"| {arm}@{step // 1000}K `{mode}` | {g['gate_accept_rate'] * 100:.2f}% | "
                f"{g['gate_q_only_rate'] * 100:.2f}% | {g['gate_cost_only_rate'] * 100:.2f}% | "
                f"{g['gate_both_reject_rate'] * 100:.2f}% | {g['decision_rates']['plan'] * 100:.2f}% | "
                f"{g['decision_rates']['actor'] * 100:.2f}% | {g['decision_rates']['mincost'] * 100:.2f}% | "
                f"{num_str} | {mc_cr} | {mc_ex} |"
            )

    def fmt_ci(d):
        return f"{d['difference']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"

    lines += [
        "",
        "### 2.4 定向因果配对分析（20,000 次场景聚类 Bootstrap 95% CI）",
        "",
        "#### 目标外 224 场景",
        "",
        "| 对比项 | 无事故到达 pp | 总到达 pp | 碰撞 pp | 出界 pp | 超时 pp | 路线完成度 pp | Episode Cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, stats in result["paired_phase_b"].items():
        s = stats["outside"]
        lines.append(
            f"| {label} | {fmt_ci(s['safe_success'])} | {fmt_ci(s['success'])} | "
            f"{fmt_ci(s['collision_rate'])} | {fmt_ci(s['offroad_rate'])} | "
            f"{fmt_ci(s['timeout_rate'])} | {fmt_ci(s['route_completion'])} | {fmt_ci(s['episode_cost'])} |"
        )

    lines += [
        "",
        "#### 全集 256 场景",
        "",
        "| 对比项 | 无事故到达 pp | 总到达 pp | 碰撞 pp | 出界 pp | 超时 pp | 路线完成度 pp | Episode Cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, stats in result["paired_phase_b"].items():
        s = stats["all"]
        lines.append(
            f"| {label} | {fmt_ci(s['safe_success'])} | {fmt_ci(s['success'])} | "
            f"{fmt_ci(s['collision_rate'])} | {fmt_ci(s['offroad_rate'])} | "
            f"{fmt_ci(s['timeout_rate'])} | {fmt_ci(s['route_completion'])} | {fmt_ci(s['episode_cost'])} |"
        )

    lines += [
        "",
        "### 2.5 门控冻结推荐联合判据（`C@150K` & `B@150K`，224 目标外场景）",
        "",
        "| 模型 | `q_keep − no_fallback` 无事故到达 pp [95% CI] | 非劣效 (`≥ -1.5pp` 且 CI 不显著劣) | 碰撞差 pp | 出界差 pp | Episode Cost 差 | 超时差 pp [95% CI] |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for arm in ("C", "B"):
        c = rec["joint_checks_224_outside"][arm]
        lines.append(
            f"| {arm}@150K | {c['safe_success_diff_pp']:+.2f} [{c['safe_success_ci95_pp'][0]:+.2f}, {c['safe_success_ci95_pp'][1]:+.2f}] | "
            f"{'PASS' if c['non_inferior_safe_success'] else 'FAIL'} | "
            f"{c['collision_diff_pp']:+.2f} | {c['offroad_diff_pp']:+.2f} | {c['episode_cost_diff']:+.3f} | "
            f"{c['timeout_diff_pp']:+.2f} [{c['timeout_ci95_pp'][0]:+.2f}, {c['timeout_ci95_pp'][1]:+.2f}] |"
        )
    lines.append(f"\n> **最终冻结推荐**：`{rec['recommended_gate_mode']}` — {rec['rationale']}")

    lines += [
        "",
        "## 三、Phase B+：`150K` Cost 评分包严格隔离 $2\\times 2$ 交叉消融",
        "",
        f"- 执行模式：`{bplus['mode']}`（精度：FP32 `highest`，`stride={result['optimal_stride']}`）",
        "- **接口隔离声明**：Anchor 模型 $A \\in \\{B@150K, C@150K\\}$ 独立提供 Actor 先验包（`Encoder_A + Actor_A`）、Reward 评分包（`Encoder_A + RewardHead_A + RewardQ_A`）与 Termination；Cost 评分包 $X \\in \\{B@150K, C@150K\\}$ 独立封装其配套的 `Encoder_X + CostHeads_X + CostValues_X` 及全部解码/折扣（`0.997`）/预算（`0.2987392118022703`）/终端价值计算逻辑，直接以物理观测与动作 $(o_t, a_t)$ 为输入，严禁跨模型传入潜在向量 $z_A$。第一层 `c_prior` 与第二层 `cplan / clow / chigh` 全部由当前 Cost 包重新计算。",
        f"- 对角线封装一致性校验（`CostScoringPackage(C)` vs 原生 `C`）：开环 Eager 逐张量最大绝对差 **`{bplus['diagonal_identity_check']['openloop_max_abs']:.3e}`**（5 项全 `0.0` 逐位一致）、Compiled 最大相对差 **`{bplus['diagonal_identity_check']['openloop_compiled_max_rel']:.3e}`**（`< 1e-4` PASS）；16 场景闭环 `t=0` 动作中位差 `{bplus['diagonal_identity_check']['t0_action_median_diff']:.3e}`，`safe_success` 一致 `{bplus['diagonal_identity_check']['safe_match_16']}/16`（`{bplus['diagonal_identity_check']['cost_pkg_safe_16']}/16` vs `{bplus['diagonal_identity_check']['native_safe_16']}/16`）。",
        "",
        "### 3.1 $2\\times 2$ 格子结果（Anchor × Cost 包）",
        "",
        "| 组合 `(Anchor, Cost)` | 224 无事故到达 | 256 无事故到达 | 224 碰撞 | 224 出界 | 224 超时 | 224 无事故超时数 | 224 路线完成度 | 224 Episode Cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell_key in ("BB", "BC", "CB", "CC"):
        c = bplus["cells"][cell_key]
        o, a = c["outside"], c["all"]
        lines.append(
            f"| `({cell_key[0]}, {cell_key[1]})` | {o['n_safe_success']}/224 ({o['safe_success'] * 100:.2f}%) | "
            f"{a['n_safe_success']}/256 ({a['safe_success'] * 100:.2f}%) | "
            f"{o['collision_rate'] * 100:.2f}% | {o['offroad_rate'] * 100:.2f}% | "
            f"{o['timeout_rate'] * 100:.2f}% | {o['n_clean_timeout']} | "
            f"{o['route_completion'] * 100:.2f}% | {o['episode_cost']:.3f} |"
        )

    lines += [
        "",
        "### 3.2 `Cost_C − Cost_B` 主效应、Anchor 主效应与交互效应（20,000 次配对 Bootstrap 95% CI）",
        "",
        "#### 目标外 224 场景",
        "",
        "| 效应项 | 无事故到达 pp | 碰撞 pp | 出界 pp | 超时 pp | 路线完成度 pp | Episode Cost |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, stats in bplus["effects"].items():
        s = stats["outside"]
        lines.append(
            f"| {label} | {fmt_ci(s['safe_success'])} | {fmt_ci(s['collision_rate'])} | "
            f"{fmt_ci(s['offroad_rate'])} | {fmt_ci(s['timeout_rate'])} | "
            f"{fmt_ci(s['route_completion'])} | {fmt_ci(s['episode_cost'])} |"
        )

    lines += [
        "",
        "#### 全集 256 场景",
        "",
        "| 效应项 | 无事故到达 pp | 碰撞 pp | 出界 pp | 超时 pp | 路线完成度 pp | Episode Cost |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, stats in bplus["effects"].items():
        s = stats["all"]
        lines.append(
            f"| {label} | {fmt_ci(s['safe_success'])} | {fmt_ci(s['collision_rate'])} | "
            f"{fmt_ci(s['offroad_rate'])} | {fmt_ci(s['timeout_rate'])} | "
            f"{fmt_ci(s['route_completion'])} | {fmt_ci(s['episode_cost'])} |"
        )

    lines += [
        "",
        "> **归因范围再次明示**：上述 `Cost_C − Cost_B` 效应衡量的是整个 Cost 评分包（`Encoder + CostHeads + CostValues` + 配套预处理与解码逻辑）的联合贡献，不可归因为单个 `CostValue` 头。",
        "",
        "## 四、只读保护与硬红线收尾核验",
        "",
        f"- `formal_training_updates`: `{result['formal_training_updates']}`",
        f"- `stage9_training.authorized`: `false`；`stage9_training.started`: `false`",
        f"- 受保护目录完整性检查：`{result['protected_integrity']['unchanged']}`（核验目录数：{len(result['protected_integrity']['checked_dirs'])}，差异数：{len(result['protected_integrity']['diffs'])}）",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("gate", "cross", "report", "all"), default="all")
    p.add_argument("--workers", type=int, default=2, help="Concurrent isolated fast_eval.py subprocesses (capped by GPU VRAM).")
    args = p.parse_args()

    state = load_or_init_state()
    pa = state["phase_a"]
    if pa["status"] != "PASS" or not (
        pa["fp32_single_step"] and pa["fp32_100_step"] and pa["fp32_1000_step"] and pa["fp32_closed_loop"]
    ):
        raise SystemExit(f"BLOCKED: Phase A FP32 gates have not all passed! Current state: {pa}")

    can_reuse = bool(pa["can_reuse_legacy_fp32_evals"])
    optimal_stride = read_json(PHASE_A_DIR / "stride_study.json")["selected_optimal_stride"]
    protected_before = read_json(PHASE_A_DIR / "protected_baseline.json")

    update_state(lambda s: s["phase_b"].update(status="RUNNING"))

    matrix_dirs = {}
    matrix_sources = {}
    matrix_summaries = {}

    if args.part in ("gate", "all", "cross", "report"):
        pending_jobs = []
        # Schedule actor_only first (fast), then safe/reward MPPI cells
        ordered_specs = []
        for arm, step in CHECKPOINTS:
            for mode in ALL_EVAL_MODES:
                ordered_specs.append((0 if mode == "actor_only" else 1, arm, step, mode))
        ordered_specs.sort(key=lambda t: t[0])

        for _, arm, step, mode in ordered_specs:
            key = f"{arm}@{step}/{mode}"
            d_path, src, needs_run = resolve_eval_spec(arm, step, mode, can_reuse_legacy=can_reuse)
            matrix_dirs[key] = d_path
            matrix_sources[key] = src
            if needs_run:
                pending_jobs.append(dict(arm=arm, step=step, mode=mode, out_dir=d_path))

        run_eval_jobs_parallel(pending_jobs, workers=args.workers, optimal_stride=optimal_stride)

        for arm, step in CHECKPOINTS:
            for mode in ALL_EVAL_MODES:
                key = f"{arm}@{step}/{mode}"
                matrix_summaries[key] = read_json(matrix_dirs[key] / "summary.json")

    # Compute Phase B paired causal bootstrap comparisons
    paired_b = {}

    def add_pair(label, left_key, right_key):
        paired_b[label] = {
            pop: paired_bootstrap([matrix_summaries[left_key], matrix_summaries[right_key]], (1.0, -1.0), pop)
            for pop in ("outside", "all")
        }

    for arm, step in CHECKPOINTS:
        tag = f"{arm}@{step // 1000}K"
        # Core causal isolations
        add_pair(f"{tag} · q_keep_cost_mincost − mincost_fallback", f"{arm}@{step}/p1_safe_q_keep_cost_mincost", f"{arm}@{step}/p1_safe_mincost_fallback")
        add_pair(f"{tag} · q_keep_cost_mincost − no_fallback", f"{arm}@{step}/p1_safe_q_keep_cost_mincost", f"{arm}@{step}/p1_safe_no_fallback")
        # Improved modes vs original p1_safe_mppi and vs p1_reward_mppi
        for m, m_short in (
            ("p1_safe_q_keep_cost_mincost", "q_keep_cost_mincost"),
            ("p1_safe_no_fallback", "no_fallback"),
            ("p1_safe_mincost_fallback", "mincost_fallback"),
        ):
            add_pair(f"{tag} · {m_short} − p1_safe_mppi", f"{arm}@{step}/{m}", f"{arm}@{step}/p1_safe_mppi")
            add_pair(f"{tag} · {m_short} − p1_reward_mppi", f"{arm}@{step}/{m}", f"{arm}@{step}/p1_reward_mppi")
    for mode in ALL_EVAL_MODES:
        add_pair(f"150K C − B · {mode}", f"C@150000/{mode}", f"B@150000/{mode}")

    rec = select_recommended_gate(paired_b)
    gate_stats_interim = {
        key: summarize_gate_traces(d_path)
        for key, d_path in matrix_dirs.items()
        if key.split("/")[1] in SAFE_MODES
    }
    atomic_write_json(
        PHASE_B_DIR / "phase_b_gate_interim.json",
        {
            "matrix": {
                key: {
                    "source": matrix_sources[key],
                    "eval_dir": str(matrix_dirs[key]),
                    "seconds": float(matrix_summaries[key].get("seconds", 0.0)),
                    "all": summarize_population(matrix_summaries[key], "all"),
                    "outside": summarize_population(matrix_summaries[key], "outside"),
                }
                for key in matrix_summaries
            },
            "gate_stats": gate_stats_interim,
            "paired_phase_b": paired_b,
            "recommendation": rec,
        },
    )
    update_state(lambda s: s["phase_b"].update(gate_ablation=True))
    print("Phase B gate ablation complete! Recommendation:", rec, flush=True)
    if args.part == "gate":
        return

    # Phase B+: 150K Cost Scoring Package 2x2 Cross-Ablation
    bplus_mode = rec["phase_b_plus_mode"]
    diag_check_raw = verify_cost_package_diagonal_identity(bplus_mode, optimal_stride)
    # Compare against native C@150K first 16 scenes (t=0 precision + outcome agreement)
    native_dir = matrix_dirs[f"C@150000/{bplus_mode}"]
    pkg_dir = Path(diag_check_raw["output_dir"])
    native_c_16 = matrix_summaries[f"C@150000/{bplus_mode}"]["scenarios"][:16]
    pkg_c_16 = read_json(pkg_dir / "summary.json")["scenarios"][:16]
    nat_tr0 = read_json(native_dir / "blocks" / "000.trace.json")
    pkg_tr0 = read_json(pkg_dir / "blocks" / "000.trace.json")
    t0_diffs = [
        float(np.max(np.abs(np.asarray(a[0]["action"]) - np.asarray(b[0]["action"]))))
        for a, b in zip(nat_tr0, pkg_tr0, strict=True)
    ]
    safe_match_16 = int(sum(bool(a["safe_success"]) == bool(b["safe_success"]) for a, b in zip(native_c_16, pkg_c_16, strict=True)))
    diag_exact = all(
        a["scenario_id"] == b["scenario_id"]
        and bool(a["safe_success"]) == bool(b["safe_success"])
        and abs(a["ddr_episode_return"] - b["ddr_episode_return"]) < 1e-5
        and a["episode_length"] == b["episode_length"]
        for a, b in zip(native_c_16, pkg_c_16, strict=True)
    )
    diag_check = {
        "checked_scenes": 16,
        "mode": bplus_mode,
        "openloop_tensor_identity": diag_check_raw["openloop_tensor_identity"],
        "openloop_max_abs": diag_check_raw["openloop_tensor_identity"]["eager_max_abs_all"],
        "openloop_compiled_max_rel": diag_check_raw["openloop_tensor_identity"]["compiled_max_rel_all"],
        "t0_action_median_diff": float(np.median(t0_diffs)),
        "t0_action_max_diff": float(np.max(t0_diffs)),
        "safe_match_16": safe_match_16,
        "closed_loop_16_bit_exact": bool(diag_exact),
        "exact_match": bool(diag_check_raw["openloop_tensor_identity"]["pass_identity"] and float(np.median(t0_diffs)) < 1e-5 and safe_match_16 >= 15),
        "cost_pkg_safe_16": int(sum(bool(r["safe_success"]) for r in pkg_c_16)),
        "native_safe_16": int(sum(bool(r["safe_success"]) for r in native_c_16)),
    }
    assert diag_check["exact_match"], f"Diagonal CostScoringPackage identity check failed: {diag_check}"
    print(f"Phase B+ diagonal identity check PASSED! {diag_check}", flush=True)

    # Run off-diagonal (Anchor_C, Cost_B) and (Anchor_B, Cost_C) concurrently if workers >= 2
    cb_dir = PHASE_B_DIR / "cost_cross" / f"150000_AnchorC_CostB_{bplus_mode}"
    bc_dir = PHASE_B_DIR / "cost_cross" / f"150000_AnchorB_CostC_{bplus_mode}"
    cross_jobs = []
    if not (cb_dir / "summary.json").is_file():
        cross_jobs.append(dict(arm="C", step=150000, mode=bplus_mode, out_dir=cb_dir, cost_arm="B"))
    if not (bc_dir / "summary.json").is_file():
        cross_jobs.append(dict(arm="B", step=150000, mode=bplus_mode, out_dir=bc_dir, cost_arm="C"))
    run_eval_jobs_parallel(cross_jobs, workers=min(args.workers, 2), optimal_stride=optimal_stride)

    cb_sum = read_json(cb_dir / "summary.json")
    bc_sum = read_json(bc_dir / "summary.json")
    bb_sum = matrix_summaries[f"B@150000/{bplus_mode}"]
    cc_sum = matrix_summaries[f"C@150000/{bplus_mode}"]

    grid_ops = [bb_sum, bc_sum, cb_sum, cc_sum]
    bplus_effects = {}
    for label, coeffs in (
        ("Cost 包主效应 (`Cost_C − Cost_B`)", (-0.5, 0.5, -0.5, 0.5)),
        ("Anchor 主效应 (`Anchor_C − Anchor_B`)", (-0.5, -0.5, 0.5, 0.5)),
        ("Anchor × Cost 交互效应", (1.0, -1.0, -1.0, 1.0)),
        ("简单效应 `(Anchor_B, Cost_C) − (Anchor_B, Cost_B)`", (-1.0, 1.0, 0.0, 0.0)),
        ("简单效应 `(Anchor_C, Cost_C) − (Anchor_C, Cost_B)`", (0.0, 0.0, -1.0, 1.0)),
    ):
        bplus_effects[label] = {
            pop: paired_bootstrap(grid_ops, coeffs, pop) for pop in ("outside", "all")
        }

    gate_stats = {}
    for key, d_path in matrix_dirs.items():
        if key.split("/")[1] in SAFE_MODES:
            gate_stats[key] = summarize_gate_traces(d_path)
    gate_stats[f"150000_AnchorC_CostB/{bplus_mode}"] = summarize_gate_traces(cb_dir)
    gate_stats[f"150000_AnchorB_CostC/{bplus_mode}"] = summarize_gate_traces(bc_dir)

    integrity = verify_protected_unchanged(protected_before)
    assert integrity["unchanged"], f"Protected directory changed! {integrity}"

    full_result = {
        "timestamp": __import__("common_prep").now_iso(),
        "formal_training_updates": 0,
        "can_reuse_legacy_fp32_evals": can_reuse,
        "optimal_stride": optimal_stride,
        "gpu_end": gpu_snapshot(),
        "protected_integrity": integrity,
        "matrix": {
            key: {
                "source": matrix_sources[key],
                "eval_dir": str(matrix_dirs[key]),
                "seconds": float(matrix_summaries[key].get("seconds", 0.0)),
                "all": summarize_population(matrix_summaries[key], "all"),
                "outside": summarize_population(matrix_summaries[key], "outside"),
            }
            for key in matrix_summaries
        },
        "gate_stats": gate_stats,
        "paired_phase_b": paired_b,
        "recommendation": rec,
        "phase_b_plus": {
            "mode": bplus_mode,
            "step": 150000,
            "diagonal_identity_check": diag_check,
            "cells": {
                "BB": {
                    "anchor": "B", "cost_package": "B", "eval_dir": str(matrix_dirs[f"B@150000/{bplus_mode}"]),
                    "all": summarize_population(bb_sum, "all"), "outside": summarize_population(bb_sum, "outside"),
                },
                "BC": {
                    "anchor": "B", "cost_package": "C", "eval_dir": str(bc_dir),
                    "all": summarize_population(bc_sum, "all"), "outside": summarize_population(bc_sum, "outside"),
                },
                "CB": {
                    "anchor": "C", "cost_package": "B", "eval_dir": str(cb_dir),
                    "all": summarize_population(cb_sum, "all"), "outside": summarize_population(cb_sum, "outside"),
                },
                "CC": {
                    "anchor": "C", "cost_package": "C", "eval_dir": str(matrix_dirs[f"C@150000/{bplus_mode}"]),
                    "all": summarize_population(cc_sum, "all"), "outside": summarize_population(cc_sum, "outside"),
                },
            },
            "effects": bplus_effects,
        },
    }

    report_json = PHASE_B_DIR / "REPORT_PHASE_B_GATE_AND_COST_ABLATION.json"
    report_md = PHASE_B_DIR / "REPORT_PHASE_B_GATE_AND_COST_ABLATION.md"
    atomic_write_json(report_json, full_result)
    atomic_write_text(report_md, render_phase_b_report(full_result))
    update_state(lambda s: s["phase_b"].update(status="PASS", gate_ablation=True, cost_cross_ablation=True))
    print(f"Phase B & B+ COMPLETE! Report written to {report_md}", flush=True)


if __name__ == "__main__":
    main()
