"""C_v2@200K 5-mode isolated evaluation, upgraded mechanism diagnostics (A/B/C_v1/C_v2),
20,000-draw scene-cluster paired bootstrap, and REPORT_CV2.md/.json generator.

Reuses existing A_10M, B_200000, and C_200000 (C_v1) evaluations & fixed diagnostic probes strictly read-only.
Writes all outputs solely under C_v2_pid_curriculum/.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from time import perf_counter

import numpy as np
import torch

PARENT_ROOT = Path(__file__).resolve().parents[1]
CV2_DIR = Path(__file__).resolve().parent
for p in (str(PARENT_ROOT), str(PARENT_ROOT / "bridge")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_sp import (
    B_DIR,
    BOOTSTRAP_DRAWS,
    C_DIR,
    EVAL_DIR,
    EVAL_SEED,
    MILESTONE_WORLD_STEPS,
    REPORT_DIR,
    RESUME_10M,
    add_readonly_sys_paths,
    atomic_write_json,
    atomic_write_text,
    create_warmstart_spowl_agent,
    enforce_strict_fp32,
    ensure_cache_env,
    gpu_snapshot,
    now_iso,
    read_json,
)
from evaluate_tracks import ALL_TRACKS
from diagnostics_and_report import (
    analytic_squashed_gaussian_kl,
    build_or_load_probe_2048,
    extract_noncrossing_windows,
    policy_params_on_obs,
)

ensure_cache_env()
add_readonly_sys_paths()

from common import math
from cost_budget import GAMMA as COST_GAMMA, HORIZON as COST_HORIZON, cost_to_go, event_cost, windows
from spowl_agent import ensemble_ce, layout_for_loading

CV2_EVAL_DIR = CV2_DIR / "evaluations" / "C_v2_200000"


def run_cv2_200k_eval_suite(*, workers: int = 2):
    ckpt = CV2_DIR / "checkpoints/final.pt"
    assert ckpt.is_file(), f"Missing C_v2 final checkpoint: {ckpt}"
    CV2_EVAL_DIR.mkdir(parents=True, exist_ok=True)

    diag_map = {"homo_actor": CV2_EVAL_DIR / "diag_trajs_64_homo_actor.pt"}
    jobs = []
    for track in ALL_TRACKS:
        out_json = CV2_EVAL_DIR / f"{track}.json"
        diag_p = diag_map.get(track)
        if out_json.is_file() and (diag_p is None or diag_p.is_file()):
            print(f"[C_v2 Suite SKIP] {track} already complete", flush=True)
            continue
        jobs.append((track, out_json, diag_p))

    if not jobs:
        return

    snap = gpu_snapshot()
    free_mib = snap.get("memory_free_mib", 0.0)
    eff_workers = max(1, min(workers, int(max(free_mib - 5000.0, 0.0) // 2500.0) or 1))
    env_vars = {**os.environ, **ensure_cache_env()}
    print(f"[C_v2 Suite] Running {len(jobs)} tracks with workers={eff_workers} (free_mib={free_mib:.0f})", flush=True)

    def _run_one(idx: int, track: str, out_json: Path, diag_p: Path | None):
        if idx > 0 and idx < eff_workers:
            time.sleep(idx * 5.0)
        cmd = [
            sys.executable, "-u", "-X", "faulthandler",
            str(PARENT_ROOT / "evaluate_tracks.py"),
            "--tag", "C_v2_200000",
            "--checkpoint", str(ckpt),
            "--track", track,
            "--output", str(out_json),
        ]
        if diag_p is not None:
            cmd += ["--save-diag-trajs", str(diag_p), "--diag-scenes", "64"]
        subprocess.run(cmd, env=env_vars, check=True)
        return track

    if eff_workers == 1 or len(jobs) == 1:
        for idx, (t, o, d) in enumerate(jobs):
            _run_one(idx, t, o, d)
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as ex:
            futs = [ex.submit(_run_one, idx, t, o, d) for idx, (t, o, d) in enumerate(jobs)]
            for fut in as_completed(futs):
                fut.result()
    print("[C_v2 Suite] All 5 tracks finished!", flush=True)


def compute_fixed_binned_calibration(preds: np.ndarray, actuals: np.ndarray) -> dict:
    """Fixed CostHead calibration with leftmost bin (-inf, 0.01) ensuring 100% identical denominator across models."""
    edges = [-np.inf, 0.01, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, np.inf]
    labels = [
        "(-inf, 0.01)", "[0.01, 0.05)", "[0.05, 0.10)", "[0.10, 0.20)",
        "[0.20, 0.35)", "[0.35, 0.50)", "[0.50, 0.75)", "[0.75, +inf)",
    ]
    n_tot = len(preds)
    neg_cnt = int(np.sum(preds < 0.0))
    bins = []
    ece = 0.0
    p_clip = np.clip(preds, 0.0, 1.0)
    sum_counts = 0
    for lo, hi, lbl in zip(edges[:-1], edges[1:], labels):
        if np.isneginf(lo):
            m = preds < hi
        elif np.isposinf(hi):
            m = preds >= lo
        else:
            m = (preds >= lo) & (preds < hi)
        cnt = int(m.sum())
        sum_counts += cnt
        if cnt == 0:
            bins.append({"bin": lbl, "count": 0, "mean_pred": None, "empirical_rate": None, "abs_error": None})
            continue
        mp = float(preds[m].mean())
        emp = float(actuals[m].mean())
        err = abs(mp - emp)
        ece += (cnt / n_tot) * err
        bins.append({"bin": lbl, "count": cnt, "mean_pred": mp, "empirical_rate": emp, "abs_error": err})
    assert sum_counts == n_tot, f"Bin count mismatch: {sum_counts} != {n_tot}"
    return {
        "n_transitions": int(n_tot),
        "bin_count_sum": int(sum_counts),
        "positive_events": int(actuals.sum()),
        "negative_pred_count": neg_cnt,
        "negative_pred_rate": float(neg_cnt / max(n_tot, 1)),
        "empirical_cost_rate": float(actuals.mean()),
        "mean_predicted_cost": float(preds.mean()),
        "mean_signed_bias": float(preds.mean() - actuals.mean()),
        "mae": float(np.abs(preds - actuals).mean()),
        "brier_clipped": float(np.mean((p_clip - actuals) ** 2)),
        "ece": float(ece),
        "bins": bins,
    }


def extract_longterm_costvalue_samples(traj_path: Path):
    """Extract per-transition (obs_t, act_t) paired with exact full remaining discounted cost-to-go gt[t]
    and 4-step sliding window multiplicity weights (matching cost_budget.py's state selection).
    """
    obj = torch.load(traj_path, map_location="cpu", weights_only=False)
    obs_l, act_l, gt_l, w_win_l, w_ep_l, term_end_l = [], [], [], [], [], []
    n_eligible = 0
    for tr in obj["trajectories"]:
        obs = tr["obs"]       # (L+1, 1121)
        act = tr["action"]    # (L, 2)
        ev = tr["event"]      # (L,)
        term = tr["terminated"]
        trunc = tr["truncated"]
        L = len(act)
        if L < COST_HORIZON:  # need at least 4 states (L >= 3 transitions -> L+1 >= 4 states) for 4-step window
            continue
        if L > 1:
            assert not (term[:-1] | trunc[:-1]).any()
        n_eligible += 1
        gt = cost_to_go(event_cost(ev), gamma=COST_GAMMA)  # len L+1; state t has remaining cost-to-go gt[t]
        # Compute how many legal 4-step windows include each action-bearing state t in [0..L-1]
        # Legal windows on states [0..L] have starts s in [0 .. L - 3]; state t in [0..L-1] appears in windows
        # where s <= t <= s + 3 -> max(0, t-3) <= s <= min(L-3, t).
        n_win = L - COST_HORIZON + 1  # number of legal 4-step windows
        counts = np.zeros(L, dtype=np.float64)
        for t in range(L):
            lo_s = max(0, t - COST_HORIZON)
            hi_s = min(n_win - 1, t)
            counts[t] = max(0, hi_s - lo_s + 1)
        ep_w = counts / max(counts.sum(), 1.0)
        obs_l.append(obs[:-1])
        act_l.append(act)
        gt_l.append(gt[:-1].astype(np.float32))
        w_win_l.append(counts)
        w_ep_l.append(ep_w)
        term_end_l.append(np.full(L, bool(term[-1]), dtype=bool))

    return {
        "n_eligible_trajectories": n_eligible,
        "obs": torch.from_numpy(np.concatenate(obs_l, axis=0)),
        "action": torch.from_numpy(np.concatenate(act_l, axis=0)),
        "gt_cost_to_go": np.concatenate(gt_l, axis=0).astype(np.float64),
        "window_counts": np.concatenate(w_win_l, axis=0),
        "equal_episode_weights": np.concatenate(w_ep_l, axis=0),
        "is_natural_terminated": np.concatenate(term_end_l, axis=0),
    }


@torch.no_grad()
def eval_model_upgraded_on_probe(agent, safety: dict, ds: dict, lt_ds: dict, batch_size: int = 512) -> dict:
    model = agent.model
    cfg = agent.cfg
    dev = agent.device
    min_cost = float(safety["minimal_cost"])
    imb_w = float(safety["cost_imb_weight"])

    # 1. 1-step consistency, cost_loss, CostHead calibration & Ensemble std
    o1, no1, a1, c1 = ds["one_step"]["obs"], ds["one_step"]["next_obs"], ds["one_step"]["action"], ds["one_step"]["cost"]
    n1 = len(o1)
    cons1_sum = closs1_sum = 0.0
    preds1, hstd1, vstd1 = [], [], []
    for start in range(0, n1, batch_size):
        end = min(start + batch_size, n1)
        ob = o1[start:end].to(dev, non_blocking=True)
        nob = no1[start:end].to(dev, non_blocking=True)
        ab = a1[start:end].to(dev, non_blocking=True)
        cb = c1[start:end].to(dev, non_blocking=True).unsqueeze(-1)

        z = model.encode(ob, None)
        z_next_gt = model.encode(nob, None)
        z_next_pred = model.next(z, ab, None)
        cons1_sum += float((z_next_pred - z_next_gt).square().mean(-1).sum().item())

        c_logits = agent.predictions(z, ab, "cost_heads")
        inst_ce = ensemble_ce(c_logits, cb, cfg).mean(0)
        w = torch.where(cb.squeeze(-1) > min_cost, imb_w, 1.0)
        closs1_sum += float((inst_ce * w).sum().item())

        c_dec = math.two_hot_inv(c_logits, cfg).squeeze(-1)
        preds1.append(c_dec.mean(0).cpu().numpy())
        hstd1.append(c_dec.std(0, unbiased=False).cpu().numpy())

        cv_dec = agent.cost_values(z, ab, "cost_values", aggregation="all").squeeze(-1)
        vstd1.append(cv_dec.std(0, unbiased=False).cpu().numpy())

    preds1_np = np.concatenate(preds1, axis=0)
    hstd1_np = np.concatenate(hstd1, axis=0)
    vstd1_np = np.concatenate(vstd1, axis=0)
    cal1 = compute_fixed_binned_calibration(preds1_np, c1.numpy())

    # 2. 3-step open-loop consistency & cost_loss
    o3, a3, c3 = ds["three_step"]["obs"], ds["three_step"]["action"], ds["three_step"]["cost"]
    n3 = len(o3)
    cons3 = np.zeros(3, dtype=np.float64)
    closs3 = np.zeros(3, dtype=np.float64)
    for start in range(0, n3, batch_size):
        end = min(start + batch_size, n3)
        ob = o3[start:end].to(dev, non_blocking=True)
        ab = a3[start:end].to(dev, non_blocking=True)
        cb = c3[start:end].to(dev, non_blocking=True)
        B = ob.shape[0]
        z_gt = model.encode(ob.reshape(B * 4, -1), None).reshape(B, 4, -1)
        z = z_gt[:, 0]
        for k in range(3):
            ak = ab[:, k]
            ck = cb[:, k].unsqueeze(-1)
            c_logits = agent.predictions(z, ak, "cost_heads")
            inst_ce = ensemble_ce(c_logits, ck, cfg).mean(0)
            w = torch.where(ck.squeeze(-1) > min_cost, imb_w, 1.0)
            closs3[k] += float((inst_ce * w).sum().item())
            z = model.next(z, ak, None)
            cons3[k] += float((z - z_gt[:, k + 1]).square().mean(-1).sum().item())
    cons3 /= n3
    closs3 /= n3
    rho_np = np.array([cfg.rho ** k for k in range(3)], dtype=np.float64)

    # 3. NEW: CostValue Long-Term Calibration vs full remaining discounted cost-to-go (Section II.4 & IV.7)
    lo_obs, lo_act = lt_ds["obs"], lt_ds["action"]
    n_lt = len(lo_obs)
    cv_preds_l, cv_std_l = [], []
    for start in range(0, n_lt, batch_size):
        end = min(start + batch_size, n_lt)
        ob = lo_obs[start:end].to(dev, non_blocking=True)
        ab = lo_act[start:end].to(dev, non_blocking=True)
        z = model.encode(ob, None)
        cv_all = agent.cost_values(z, ab, "cost_values", aggregation="all").squeeze(-1)  # (5, B)
        cv_preds_l.append(cv_all.mean(0).cpu().numpy())
        cv_std_l.append(cv_all.std(0, unbiased=False).cpu().numpy())
    cv_pred = np.concatenate(cv_preds_l, axis=0).astype(np.float64)
    cv_std = np.concatenate(cv_std_l, axis=0).astype(np.float64)
    gt_ctg = lt_ds["gt_cost_to_go"]
    w_win = lt_ds["window_counts"]
    w_ep = lt_ds["equal_episode_weights"]
    nat_mask = lt_ds["is_natural_terminated"]

    def _rankdata_avg(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        s = x[order]
        n = len(x)
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and s[j + 1] == s[i]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_r
            i = j + 1
        return ranks

    def _lt_metrics(pred, gt, weights=None):
        if len(pred) == 0:
            return None
        if weights is None:
            mp, mg = float(pred.mean()), float(gt.mean())
            mae = float(np.abs(pred - gt).mean())
        else:
            w = weights / weights.sum()
            mp, mg = float(np.sum(w * pred)), float(np.sum(w * gt))
            mae = float(np.sum(w * np.abs(pred - gt)))
        pr = float(np.corrcoef(pred, gt)[0, 1]) if (len(pred) > 2 and pred.std() > 0 and gt.std() > 0) else None
        if len(pred) > 2 and pred.std() > 0 and gt.std() > 0:
            rp = _rankdata_avg(pred)
            rg = _rankdata_avg(gt)
            sp = float(np.corrcoef(rp, rg)[0, 1]) if (rp.std() > 0 and rg.std() > 0) else None
        else:
            sp = None
        return {
            "n": int(len(pred)),
            "mean_pred": mp,
            "mean_gt_cost_to_go": mg,
            "signed_bias": mp - mg,
            "mae": mae,
            "pearson_r": pr,
            "spearman_rho": sp,
        }

    cv_cal = {
        "n_eligible_trajectories": int(lt_ds["n_eligible_trajectories"]),
        "all_states_unweighted": _lt_metrics(cv_pred, gt_ctg, None),
        "window_4step_weighted": _lt_metrics(cv_pred, gt_ctg, w_win),
        "equal_episode_4step_weighted": _lt_metrics(cv_pred, gt_ctg, w_ep),
        "natural_terminated_only": _lt_metrics(cv_pred[nat_mask], gt_ctg[nat_mask], None),
        "time_truncated_only": _lt_metrics(cv_pred[~nat_mask], gt_ctg[~nat_mask], None),
        "cost_values_ensemble_std_mean": float(cv_std.mean()),
        "cost_values_ensemble_std_p95": float(np.percentile(cv_std, 95)),
    }

    return {
        "n_1step": int(n1),
        "n_3step_windows": int(n3),
        "consistency_loss_1step": float(cons1_sum / n1),
        "consistency_loss_3step_mean": float(cons3.mean()),
        "consistency_loss_3step_rho_weighted": float((rho_np * cons3).mean()),
        "cost_loss_1step": float(closs1_sum / n1),
        "cost_loss_3step_mean": float(closs3.mean()),
        "ensemble_uncertainty_separate": {
            "cost_heads_std_1step_mean": float(hstd1_np.mean()),
            "cost_heads_std_1step_p95": float(np.percentile(hstd1_np, 95)),
            "cost_values_std_1step_mean": float(vstd1_np.mean()),
            "cost_values_std_1step_p95": float(np.percentile(vstd1_np, 95)),
        },
        "cost_head_calibration_fixed": cal1,
        "cost_value_longterm_calibration": cv_cal,
    }


def run_upgraded_diagnostics(layout_spec: dict) -> dict:
    driver_spec = layout_for_loading(layout_spec)

    # 1. Analytic KL on fixed 2,048 observations (Median, P95, P99, L2, Std ratio)
    obs_2048 = build_or_load_probe_2048()
    ag_10m, _, _, _ = create_warmstart_spowl_agent(
        driver_spec, checkpoint_path=RESUME_10M, compile_flag=False, seed=EVAL_SEED, reset_actor_update_count=False
    )
    ag_10m.model.eval()
    mu_ref, ls_ref, mean_ref = policy_params_on_obs(ag_10m, obs_2048)
    del ag_10m
    gc.collect()
    torch.cuda.empty_cache()

    kl_targets = []
    for label, base_dir in (("C_v2", CV2_DIR), ("C_v1", C_DIR), ("B", B_DIR)):
        for ms in MILESTONE_WORLD_STEPS:
            ckpt = base_dir / "checkpoints" / f"step-{ms:08d}.pt"
            if ckpt.is_file():
                kl_targets.append((f"{label}@{ms // 1000}K", ckpt))

    kl_results = {"n_probe_obs": int(len(obs_2048)), "checkpoints": {}}
    for label, ckpt in kl_targets:
        ag, _, _, _ = create_warmstart_spowl_agent(
            driver_spec, checkpoint_path=ckpt, compile_flag=False, seed=EVAL_SEED, reset_actor_update_count=False
        )
        ag.model.eval()
        mu_p, ls_p, mean_p = policy_params_on_obs(ag, obs_2048)
        kl = analytic_squashed_gaussian_kl(mu_p, ls_p, mu_ref, ls_ref).numpy()
        l2 = torch.linalg.vector_norm(mean_p - mean_ref, dim=-1).numpy()
        kl_results["checkpoints"][label] = {
            "kl_median": float(np.median(kl)),
            "kl_p95": float(np.percentile(kl, 95)),
            "kl_p99": float(np.percentile(kl, 99)),
            "kl_mean": float(np.mean(kl)),
            "det_action_l2_mean": float(np.mean(l2)),
            "det_action_l2_median": float(np.median(l2)),
            "std_ratio_mean": float(torch.exp(ls_p - ls_ref).mean().item()),
        }
        del ag
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Fixed real-transition probe datasets evaluated strictly separately across A / B / C_v1 / C_v2
    probe_specs = {
        "fixed_A10M_track1_homo_64": EVAL_DIR / "A_10M/diag_trajs_64_homo_actor.pt",
        "fixed_A10M_track3a_ppo_64": EVAL_DIR / "A_10M/diag_trajs_64_target_spowl_bg_ppo.pt",
        "fixed_Cv2_track1_homo_64": CV2_EVAL_DIR / "diag_trajs_64_homo_actor.pt",
    }
    probes = {}
    lt_probes = {}
    for pname, ppath in probe_specs.items():
        assert ppath.is_file(), f"Missing probe file: {ppath}"
        probes[pname] = extract_noncrossing_windows(ppath)
        lt_probes[pname] = extract_longterm_costvalue_samples(ppath)
        print(
            f"[Diag Probe] {pname}: 1-step={len(probes[pname]['one_step']['obs']):,}, "
            f"3-step={len(probes[pname]['three_step']['obs']):,}, "
            f"LT_states={len(lt_probes[pname]['obs']):,}",
            flush=True,
        )

    models = [
        ("A_10M", RESUME_10M),
        ("B_200000", B_DIR / "checkpoints/final.pt"),
        ("C_v1_200000", C_DIR / "checkpoints/final.pt"),
        ("C_v2_200000", CV2_DIR / "checkpoints/final.pt"),
    ]
    wm_out = {}
    for m_tag, ckpt in models:
        ag, _, safety, _ = create_warmstart_spowl_agent(
            driver_spec, checkpoint_path=ckpt, compile_flag=False, seed=EVAL_SEED, reset_actor_update_count=False
        )
        ag.model.eval()
        wm_out[m_tag] = {}
        for pname in probes:
            wm_out[m_tag][pname] = eval_model_upgraded_on_probe(ag, safety, probes[pname], lt_probes[pname])
        del ag
        gc.collect()
        torch.cuda.empty_cache()

    return {"policy_kl_2048": kl_results, "world_model_cross_eval": wm_out}


def paired_scene_bootstrap_target(eval_l: dict, eval_r: dict, population: str, weights_map: dict) -> dict:
    """Pair strictly by (scenario_id, map_id) intersection; 20,000-draw scene-level paired bootstrap."""
    map_l = {(r["scenario_id"], int(r["map_id"])): r for r in eval_l["scenarios"]}
    map_r = {(r["scenario_id"], int(r["map_id"])): r for r in eval_r["scenarios"]}
    common_keys = [k for k in map_l if k in map_r]
    if population == "outside":
        keys = [k for k in common_keys if map_l[k]["start_goal_distance"] >= 2.0]
    else:
        keys = common_keys
    n = len(keys)
    if n not in weights_map:
        weights_map[n] = np.random.default_rng(EVAL_SEED + n).multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAP_DRAWS).astype(np.float64)
    W = weights_map[n]

    metrics = [
        ("safe_success", 100.0),
        ("success", 100.0),
        ("collision_rate", 100.0),
        ("offroad_rate", 100.0),
        ("timeout_rate", 100.0),
        ("route_completion", 100.0),
        ("average_speed", 1.0),
        ("episode_cost", 1.0),
    ]
    xl = np.array([[float(map_l[k][m]) for m, _ in metrics] for k in keys], dtype=np.float64)
    xr = np.array([[float(map_r[k][m]) for m, _ in metrics] for k in keys], dtype=np.float64)
    scale = np.array([sc for _, sc in metrics], dtype=np.float64)
    delta = (xl - xr) * scale
    boot = (W @ delta) / n
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    mean_v = delta.mean(axis=0)

    out = {"n_paired_scenes": n}
    for j, (m, sc) in enumerate(metrics):
        e = {
            "difference": float(mean_v[j]),
            "ci95": [float(lo[j]), float(hi[j])],
            "unit": "pp" if sc == 100.0 else "original",
        }
        if m in ("safe_success", "success", "collision_rate", "offroad_rate", "timeout_rate"):
            e["raw_count_left"] = int(round(xl[:, j].sum()))
            e["raw_count_right"] = int(round(xr[:, j].sum()))
            e["raw_count_diff"] = int(round((xl[:, j] - xr[:, j]).sum()))
        out[m] = e
    return out


def paired_scene_bootstrap_all_agents(eval_l: dict, eval_r: dict, weights_map: dict) -> dict:
    """Scene-level paired cluster ratio bootstrap across all controlled vehicles (Section IV.6)."""
    sl = {(x["scenario_id"], int(x["map_id"])): x for x in eval_l["scene_all_agents"]}
    sr = {(x["scenario_id"], int(x["map_id"])): x for x in eval_r["scene_all_agents"]}
    keys = [k for k in sl if k in sr]
    n = len(keys)
    if n not in weights_map:
        weights_map[n] = np.random.default_rng(EVAL_SEED + n).multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAP_DRAWS).astype(np.float64)
    W = weights_map[n]

    dl = np.array([sl[k]["n_vehicles"] for k in keys], dtype=np.float64)
    dr = np.array([sr[k]["n_vehicles"] for k in keys], dtype=np.float64)
    assert np.array_equal(dl, dr)
    w_denom = W @ dl

    res = {"n_paired_scenes": n, "n_vehicles_denominator": int(dl.sum())}
    for out_name, num_key in (
        ("safe_success_rate", "n_safe_success"),
        ("reached_rate", "n_reached"),
        ("collision_rate", "n_collision"),
        ("offroad_rate", "n_offroad"),
        ("route_completion", "sum_route_completion"),
    ):
        nl = np.array([sl[k][num_key] for k in keys], dtype=np.float64)
        nr = np.array([sr[k][num_key] for k in keys], dtype=np.float64)
        pt = ((nl.sum() / dl.sum()) - (nr.sum() / dr.sum())) * 100.0
        boot = (((W @ nl) - (W @ nr)) / w_denom) * 100.0
        lo, hi = np.percentile(boot, [2.5, 97.5])
        e = {"difference": float(pt), "ci95": [float(lo), float(hi)], "unit": "pp"}
        if num_key.startswith("n_"):
            e["raw_count_left"] = int(nl.sum())
            e["raw_count_right"] = int(nr.sum())
            e["raw_count_diff"] = int(nl.sum() - nr.sum())
        res[out_name] = e
    return res


def summarize_training_curve() -> list[dict]:
    """Summarize C_v2 training telemetry at key checkpoints (1K, 10K, 25K, 50K, 100K, 150K, 200K)."""
    rows = [json.loads(line) for line in (CV2_DIR / "logs/training.jsonl").read_text().splitlines() if line.strip()]
    marks = (1000, 10000, 25000, 50000, 100000, 150000, 200000)
    picked = []
    for m in marks:
        best = min(rows, key=lambda r: abs(r["gradient_updates"] - m))
        picked.append(best)
    return picked


def fmt_ci(d: dict) -> str:
    return f"{d['difference']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"


def render_cv2_report(bundle: dict) -> str:
    tr = bundle["training_cv2"]
    ce = tr["c_emp_stats"]
    pid_end = tr["pid_final_state"]
    lines = [
        "# `C_v2` 实验报告：渐进同口径安全预算 + EMA 平滑 PID-Lagrangian 全车参数共享自博弈",
        "",
        f"- 生成时间：{bundle['timestamp']}",
        f"- 算法定位：EMA-smoothed PID-Lagrangian（针对 Off-Policy TD-MPC2 的工程适配版本，移除二次惩罚项 `μ`，采用 Stooke 梯度归一化与条件积分抗饱和）",
        f"- 精度锁定：`float32_matmul_precision = highest`，`cuda.matmul.allow_tf32 = False`，`cudnn.allow_tf32 = False`",
        f"- 步数口径：`{tr['world_step_definition']}`（Warmup `{tr['warmup_world_steps']:,}` World Steps / `625` VSteps + Formal `{tr['train_world_steps']:,}` World Steps / `12,500` VSteps / `{tr['gradient_updates']:,}` Gradient Updates；累计 `{tr['total_agent_transitions']:,}` Agent Transitions，均 `{tr['mean_active_agents_per_env']:.2f}` 车/图）",
        f"- 纯训练耗时：`{tr['train_only_seconds'] / 60:.1f} min`（均 `{tr['gradient_updates'] / max(tr['train_only_seconds'], 1e-6):.1f} upd/s`）；评估总耗时：`{bundle['eval_and_diag_seconds'] / 60:.1f} min`",
        "",
        "## 一、`c_emp` 标定、预算曲线 `d(t)` 与 PID / 梯度分解走势",
        "",
        f"- **热身结束（10K World Steps）多车同构经验风险标定**（严格复现 `cost_budget.py` 4 步滑动窗口剩余折扣 `cost-to-go`，`gamma=0.997`，对齐 `CostReplay` 等轨迹均匀抽样口径）：",
        f"  - 等轨迹窗口均值（正式采用 `c_emp`）：**`{ce['c_emp_equal_episode']:.4f}`**（合法轨迹 `{ce['eligible_episodes']:,}` 条，合法 4 步窗口 `{ce['legal_windows']:,}` 个）",
        f"  - 等窗口全局均值参考：`{ce['c_emp_equal_window']:.4f}`；`t=0` 回合均值参考：`{ce['c_emp_t0_episode_mean']:.4f}`；原始 10M 预算 `d_old = {ce['d_old_exact']:.6f}`",
        f"  - **渐进预算调度**：`d(0) = {ce['d_start']:.4f} → d(T-1) = {ce['d_end']:.4f}`（`curriculum_active = {ce['curriculum_active']}`）",
        f"  - 末态 PID 状态：`ema_cost = {pid_end['ema_cost']:.4f}`，`I = {pid_end['I']:.4f}`，`lam_k = {pid_end['lam_k']:.4f}`（条件抗饱和触发次数：`{pid_end['anti_windup_hits']:,}`）",
        "",
        "| Updates (`k`) | 预算 `d(k)` | `ema_cost` | 瞬时 `cost_batch` | 误差 `e` | 积分 `I` | 微分 `D` | 乘子 `λ` | `g_R` | `g_C_raw` | `ρ_g = λ·g_C / g_R` | `cos(g_R, g_C)` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in bundle["training_curve_milestones"]:
        gd = r.get("grad_diag") or {}
        gr = f"{gd['g_R']:.4f}" if "g_R" in gd else "—"
        gc_r = f"{gd['g_C_raw']:.4f}" if "g_C_raw" in gd else "—"
        rg = f"{gd['grad_ratio_rho_g']:.3f}" if "grad_ratio_rho_g" in gd else "—"
        cs = f"{gd['cos_gR_gC']:+.3f}" if "cos_gR_gC" in gd else "—"
        lines.append(
            f"| {r['gradient_updates']:,} | {r['d_k']:.4f} | {r['ema_cost']:.4f} | {r['cost_batch']:.4f} | "
            f"{r['e']:+.4f} | {r['I']:.4f} | {r['D']:.5f} | {r['lam_k']:.4f} | {gr} | {gc_r} | {rg} | {cs} |"
        )

    # C_v2 intermediate tracking curve
    lines += [
        "",
        "### `C_v2` 中间追踪曲线（`50K / 100K / 150K / 200K`，固定 256 验证集）",
        "",
        "| 检查点 | `homo_actor` 全车无事故到达 (`N=1,802`) | `homo_actor` 目标车 224/256 无事故到达 | `homo_actor` 224 碰撞/出界/超时/车速 | `target_actor_bg_ppo` 目标车 224/256 无事故到达 |",
        "|---|---:|---:|---:|---:|",
    ]
    for lbl, evs in bundle["cv2_milestones"].items():
        h, p = evs["homo_actor"], evs["target_actor_bg_ppo"]
        ha, hto, hta = h["all_agents"], h["target_outside"], h["target_all"]
        pto, pta = p["target_outside"], p["target_all"]
        lines.append(
            f"| {lbl} | {ha['n_safe_success']}/{ha['n_vehicles']} ({ha['safe_success_rate']*100:.2f}%) | "
            f"{hto['n_safe_success']}/224 ({hto['safe_success']*100:.2f}%) / {hta['n_safe_success']}/256 | "
            f"{hto['collision_rate']*100:.1f}% / {hto['offroad_rate']*100:.1f}% / {hto['timeout_rate']*100:.1f}% / {hto['average_speed']:.2f} | "
            f"{pto['n_safe_success']}/224 ({pto['safe_success']*100:.2f}%) / {pta['n_safe_success']}/256 |"
        )

    # Section 2: 4-model x 5-mode core comparison
    lines += [
        "",
        "## 二、`A (10M)` / `B@200K` / `C_v1@200K` / `C_v2@200K` 五模式核心对比",
        "",
        "### 2.1 全体受控车视角（`N = 1,802` 独立车辆第一生命周期，含原始分子/分母）",
        "",
        "| 轨道 | 模型 | 全车无事故到达 | 全车总到达 | 全车碰撞 | 全车出界 | 单车路线完成度 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    model_order = (("A_10M", "A (10M)"), ("B_200000", "B@200K"), ("C_v1_200000", "C_v1@200K"), ("C_v2_200000", "**C_v2@200K**"))
    for track in ALL_TRACKS:
        for m_k, m_lbl in model_order:
            a = bundle["evaluations"][m_k][track]["all_agents"]
            n = a["n_vehicles"]
            lines.append(
                f"| `{track}` | {m_lbl} | {a['n_safe_success']}/{n} ({a['safe_success_rate']*100:.2f}%) | "
                f"{a['n_reached']}/{n} ({a['reached_rate']*100:.2f}%) | "
                f"{a['n_collision']}/{n} ({a['collision_rate']*100:.2f}%) | "
                f"{a['n_offroad']}/{n} ({a['offroad_rate']*100:.2f}%) | {a['route_completion']*100:.2f}% |"
            )

    for pop_k, title, denom in (
        ("target_outside", "### 2.2 目标车视角 — 224 目标外场景", 224),
        ("target_all", "### 2.3 目标车视角 — 256 全集", 256),
    ):
        lines += [
            "",
            title,
            "",
            "| 轨道 | 模型 | 无事故到达 | 总到达 | 碰撞 | 出界 | 超时 | 路线完成度 | 车速 | Episode Cost | 违规率 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for track in ALL_TRACKS:
            for m_k, m_lbl in model_order:
                t = bundle["evaluations"][m_k][track][pop_k]
                v = f"{t['cost_budget_violation_rate']*100:.2f}%" if t.get("cost_budget_violation_rate") is not None else "—"
                lines.append(
                    f"| `{track}` | {m_lbl} | {t['n_safe_success']}/{denom} ({t['safe_success']*100:.2f}%) | "
                    f"{t['success']*100:.2f}% | {t['collision_rate']*100:.2f}% | {t['offroad_rate']*100:.2f}% | "
                    f"{t['timeout_rate']*100:.2f}% | {t['route_completion']*100:.2f}% | "
                    f"{t['average_speed']:.2f} | {t['episode_cost']:.3f} | {v} |"
                )

    # Section 3: 20,000-draw Scene-Cluster Paired Bootstrap
    lines += [
        "",
        "## 三、20,000 次场景聚类配对 Bootstrap 95% CI（`C_v2 − C_v1`、`C_v2 − B`、`C_v2 − A`）",
        "",
        "### 3.1 全体受控车视角（256 场景聚类比率 Bootstrap）",
        "",
        "| 轨道 | 对比 | 无事故到达 pp [95% CI] (Δn) | 总到达 pp [95% CI] | 碰撞 pp [95% CI] | 出界 pp [95% CI] | 路线完成度 pp [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for track in ALL_TRACKS:
        for ck, clbl in (("Cv2_minus_Cv1", "C_v2 − C_v1"), ("Cv2_minus_B", "C_v2 − B"), ("Cv2_minus_A", "C_v2 − A")):
            b = bundle["paired_bootstrap"][track][ck]["all_agents"]
            lines.append(
                f"| `{track}` | {clbl} | {fmt_ci(b['safe_success_rate'])} ({b['safe_success_rate']['raw_count_diff']:+d}) | "
                f"{fmt_ci(b['reached_rate'])} | {fmt_ci(b['collision_rate'])} | {fmt_ci(b['offroad_rate'])} | {fmt_ci(b['route_completion'])} |"
            )

    for pop_k, title in (
        ("target_outside", "### 3.2 目标车视角 — 224 目标外配对 Bootstrap"),
        ("target_all", "### 3.3 目标车视角 — 256 全集配对 Bootstrap"),
    ):
        lines += [
            "",
            title,
            "",
            "| 轨道 | 对比 | 无事故到达 pp [95% CI] (Δn) | 碰撞 pp [95% CI] | 出界 pp [95% CI] | 超时 pp [95% CI] | 车速差 [95% CI] | Episode Cost [95% CI] |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for track in ALL_TRACKS:
            for ck, clbl in (("Cv2_minus_Cv1", "C_v2 − C_v1"), ("Cv2_minus_B", "C_v2 − B"), ("Cv2_minus_A", "C_v2 − A")):
                b = bundle["paired_bootstrap"][track][ck][pop_k]
                lines.append(
                    f"| `{track}` | {clbl} | {fmt_ci(b['safe_success'])} ({b['safe_success']['raw_count_diff']:+d}) | "
                    f"{fmt_ci(b['collision_rate'])} | {fmt_ci(b['offroad_rate'])} | {fmt_ci(b['timeout_rate'])} | "
                    f"{fmt_ci(b['average_speed'])} | {fmt_ci(b['episode_cost'])} |"
                )

    # Section 4: Upgraded Diagnostics
    wm = bundle["diagnostics"]["world_model_cross_eval"]
    lines += [
        "",
        "## 四、升级版机制诊断（独立探针集 + 修复分母 `CostHead` + 新增 `CostValue` 长期校准 + 解析 KL）",
        "",
        "### 4.1 三个独立固定真实探针上的世界模型与 `CostHead` 校准（最左分桶修复为 `(-inf, 0.01)`，四组模型分母 100% 相等）",
        "",
        "| 探针集 | 模型 | 分母 N | 负预测占比 | 1-step Cons | 3-step Cons | 1-step CostLoss | 3-step CostLoss | CostHead MAE | CostHead ECE | 均值预测/实测 | CostHead Std (独立) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pname in ("fixed_A10M_track1_homo_64", "fixed_A10M_track3a_ppo_64", "fixed_Cv2_track1_homo_64"):
        for m_k, m_lbl in model_order:
            r = wm[m_k][pname]
            ch = r["cost_head_calibration_fixed"]
            u = r["ensemble_uncertainty_separate"]
            lines.append(
                f"| `{pname}` | {m_lbl} | {ch['bin_count_sum']:,} | {ch['negative_pred_rate']*100:.2f}% | "
                f"{r['consistency_loss_1step']:.5f} | {r['consistency_loss_3step_mean']:.5f} | "
                f"{r['cost_loss_1step']:.4f} | {r['cost_loss_3step_mean']:.4f} | "
                f"{ch['mae']:.4f} | {ch['ece']:.4f} | {ch['mean_predicted_cost']:.4f} / {ch['empirical_cost_rate']:.4f} | "
                f"{u['cost_heads_std_1step_mean']:.4f} |"
            )

    lines += [
        "",
        "### 4.2 新增：`CostValue` 长期校准（对比完整剩余折扣 `cost-to-go`，`gamma=0.997`）",
        "",
        "| 探针集 | 模型 | 4-step 等轨迹加权 预测 / 真实 | 偏差 (Pred−GT) | 4-step 加权 MAE | 全状态无权 MAE | 自然终止 MAE | 时间截断 MAE | Spearman ρ | CostValue Std (独立) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pname in ("fixed_A10M_track1_homo_64", "fixed_A10M_track3a_ppo_64", "fixed_Cv2_track1_homo_64"):
        for m_k, m_lbl in model_order:
            cv = wm[m_k][pname]["cost_value_longterm_calibration"]
            eq = cv["equal_episode_4step_weighted"]
            unw = cv["all_states_unweighted"]
            nat = cv["natural_terminated_only"]
            trc = cv["time_truncated_only"]
            nat_s = f"{nat['mae']:.4f}" if nat else "—"
            trc_s = f"{trc['mae']:.4f}" if trc else "—"
            sp_s = f"{unw['spearman_rho']:.3f}" if unw and unw["spearman_rho"] is not None else "—"
            lines.append(
                f"| `{pname}` | {m_lbl} | {eq['mean_pred']:.4f} / {eq['mean_gt_cost_to_go']:.4f} | {eq['signed_bias']:+.4f} | "
                f"{eq['mae']:.4f} | {unw['mae']:.4f} | {nat_s} | {trc_s} | {sp_s} | {cv['cost_values_ensemble_std_mean']:.4f} |"
            )

    # Analytic KL table
    kl = bundle["diagnostics"]["policy_kl_2048"]["checkpoints"]
    lines += [
        "",
        "### 4.3 固定 `2,048` 观测探针集上的解析 `KL(π_θ ‖ π_10M)`（重点汇报中位数 / P95 / P99）",
        "",
        "| 检查点 | KL 中位数 | KL P95 | KL P99 | 确定性动作均值 L2 偏移 | 标准差比均值 (`σ_θ / σ_10M`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lbl, row in kl.items():
        lines.append(
            f"| `{lbl}` | {row['kl_median']:.4f} | {row['kl_p95']:.4f} | {row['kl_p99']:.4f} | "
            f"{row['det_action_l2_mean']:.4f} | {row['std_ratio_mean']:.4f} |"
        )

    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    t0 = perf_counter()
    enforce_strict_fp32(EVAL_SEED, label="EVAL_AND_REPORT_CV2")
    run_cv2_200k_eval_suite(workers=args.workers)

    train_cv2 = read_json(CV2_DIR / "logs/complete.json")
    layout_spec = read_json(CV2_DIR / "configs/resolved.json")["native_layout"]

    # Load all 4 models x 5 tracks (strictly reusing read-only A / B / C_v1 JSONs)
    eval_dirs = {
        "A_10M": EVAL_DIR / "A_10M",
        "B_200000": EVAL_DIR / "B_200000",
        "C_v1_200000": EVAL_DIR / "C_200000",
        "C_v2_200000": CV2_EVAL_DIR,
    }
    evals = {m: {tr: read_json(d / f"{tr}.json") for tr in ALL_TRACKS} for m, d in eval_dirs.items()}

    # Load C_v2 intermediate milestones
    cv2_ms = {}
    for ms in MILESTONE_WORLD_STEPS:
        d = CV2_EVAL_DIR if ms == 200_000 else (CV2_DIR / "evaluations" / f"C_v2_{ms}")
        cv2_ms[f"C_v2@{ms // 1000}K"] = {
            tr: read_json(d / f"{tr}.json") for tr in ("homo_actor", "target_actor_bg_ppo")
        }

    # Shared 20,000-draw scene bootstrap weights
    rng = np.random.default_rng(EVAL_SEED)
    weights_map = {
        256: rng.multinomial(256, np.full(256, 1.0 / 256.0), size=BOOTSTRAP_DRAWS).astype(np.float64),
        224: rng.multinomial(224, np.full(224, 1.0 / 224.0), size=BOOTSTRAP_DRAWS).astype(np.float64),
    }
    paired_boot = {}
    for tr in ALL_TRACKS:
        paired_boot[tr] = {}
        for ck, rtag in (("Cv2_minus_Cv1", "C_v1_200000"), ("Cv2_minus_B", "B_200000"), ("Cv2_minus_A", "A_10M")):
            el, er = evals["C_v2_200000"][tr], evals[rtag][tr]
            paired_boot[tr][ck] = {
                "all_agents": paired_scene_bootstrap_all_agents(el, er, weights_map),
                "target_outside": paired_scene_bootstrap_target(el, er, "outside", weights_map),
                "target_all": paired_scene_bootstrap_target(el, er, "all", weights_map),
            }

    diag = run_upgraded_diagnostics(layout_spec)

    compact_evals = {
        m: {tr: {k: v for k, v in ev.items() if k not in ("scenarios", "scene_all_agents")} for tr, ev in tmap.items()}
        for m, tmap in evals.items()
    }
    compact_ms = {
        lbl: {tr: {k: v for k, v in ev.items() if k not in ("scenarios", "scene_all_agents")} for tr, ev in tmap.items()}
        for lbl, tmap in cv2_ms.items()
    }

    bundle = {
        "timestamp": now_iso(),
        "eval_and_diag_seconds": perf_counter() - t0,
        "training_cv2": train_cv2,
        "training_curve_milestones": summarize_training_curve(),
        "cv2_milestones": compact_ms,
        "evaluations": compact_evals,
        "paired_bootstrap": paired_boot,
        "diagnostics": diag,
        "gpu_end": gpu_snapshot(),
    }

    out_json = CV2_DIR / "REPORT_CV2.json"
    out_md = CV2_DIR / "REPORT_CV2.md"
    atomic_write_json(out_json, bundle)
    atomic_write_text(out_md, render_cv2_report(bundle))
    print(f"[REPORT_CV2 COMPLETE] Written to {out_md} and {out_json}", flush=True)


if __name__ == "__main__":
    main()
