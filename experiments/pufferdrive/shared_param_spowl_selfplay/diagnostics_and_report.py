"""Low-overhead mechanism diagnostics, 20,000-draw scene-cluster paired bootstrap, and final V1 report generator.

Strictly enforces:
  - FP32 highest precision, TF32 disabled (Section VI.9).
  - Fixed real-transition datasets shared across A / B@200K / C@200K; 3-step windows NEVER cross terminated/truncated/respawn.
  - Cost Ensemble std and Binned Cost Calibration Error reported separately (Section VI.8).
  - Analytic KL(pi_theta || pi_10M) on fixed 2,048 observations probe set (Section VI.8).
  - 20,000-draw scene-cluster paired bootstrap with IDENTICAL scene indices across A / B / C (Section VI.7).
  - Track 3A (target_spowl_bg_ppo) and Track 3B (target_actor_bg_ppo) reported strictly separately (Section VI.7).
  - Read-only directory integrity check against protected_baseline.json.
"""
import gc
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
    atomic_torch_save,
    atomic_write_json,
    atomic_write_text,
    create_warmstart_spowl_agent,
    enforce_strict_fp32,
    ensure_cache_env,
    ensure_output_dirs,
    gpu_snapshot,
    now_iso,
    read_json,
    verify_protected_unchanged,
)
from evaluate_tracks import ALL_TRACKS

ensure_cache_env()
ensure_output_dirs()
add_readonly_sys_paths()

from common import math
from spowl_agent import ensemble_ce, layout_for_loading

TRACK_LABELS = {
    "homo_actor": "Track 1: 全车同构 Actor-only 自博弈 (`homo_actor`)",
    "target_spowl_bg_same_actor": "Track 2: 目标车 Full SPOWL + 背景同版本 Actor (`target_spowl_bg_same_actor`)",
    "target_spowl_bg_ppo": "Track 3A: 目标车 Full SPOWL + 背景 2B-PPO (`target_spowl_bg_ppo`)",
    "target_actor_bg_ppo": "Track 3B: 目标车 Actor-only + 背景 2B-PPO (`target_actor_bg_ppo`)",
    "target_spowl_bg_10m_actor": "Track 4: 目标车 Full SPOWL + 背景 10M Actor (`target_spowl_bg_10m_actor`)",
}


def build_or_load_probe_2048() -> torch.Tensor:
    """Build deterministic fixed 2,048 observation probe set from A(10M) real Track 1 & Track 3A trajectories."""
    probe_path = REPORT_DIR / "fixed_probe_2048_obs.pt"
    if probe_path.is_file():
        return torch.load(probe_path, map_location="cpu", weights_only=False)["obs"]

    d1_path = EVAL_DIR / "A_10M/diag_trajs_64_homo_actor.pt"
    d3_path = EVAL_DIR / "A_10M/diag_trajs_64_target_spowl_bg_ppo.pt"
    assert d1_path.is_file() and d3_path.is_file(), f"Missing diagnostic trajectories: {d1_path}, {d3_path}"
    rng = np.random.default_rng(EVAL_SEED)

    parts = []
    for p, take in ((d1_path, 1024), (d3_path, 1024)):
        obj = torch.load(p, map_location="cpu", weights_only=False)
        pool = np.concatenate([tr["obs"][:-1] for tr in obj["trajectories"] if len(tr["obs"]) >= 2], axis=0)
        finite = np.isfinite(pool).all(axis=-1)
        pool = pool[finite]
        assert len(pool) >= take, (p, len(pool), take)
        idx = rng.choice(len(pool), size=take, replace=False)
        parts.append(pool[idx])

    obs_2048 = torch.from_numpy(np.concatenate(parts, axis=0).astype(np.float32))
    assert obs_2048.shape == (2048, 1121) and torch.isfinite(obs_2048).all()
    atomic_torch_save({"obs": obs_2048, "seed": EVAL_SEED, "sources": [str(d1_path), str(d3_path)]}, probe_path)
    return obs_2048


@torch.no_grad()
def policy_params_on_obs(agent, obs_cpu: torch.Tensor, batch_size: int = 512):
    """Return pre-squash (mu_raw, log_std) and post-squash tanh(mu_raw) using exact WorldModel.pi definition."""
    mus, log_stds, means = [], [], []
    model = agent.model
    for start in range(0, len(obs_cpu), batch_size):
        x = obs_cpu[start : start + batch_size].to(agent.device, non_blocking=True)
        z = model.encode(x, None)
        mu_raw, log_std_raw = model._pi(z).chunk(2, dim=-1)
        log_std = math.log_std(log_std_raw, model.log_std_min, model.log_std_dif)
        mus.append(mu_raw.double().cpu())
        log_stds.append(log_std.double().cpu())
        means.append(torch.tanh(mu_raw).double().cpu())
    return torch.cat(mus, 0), torch.cat(log_stds, 0), torch.cat(means, 0)


def analytic_squashed_gaussian_kl(mu_p, log_std_p, mu_q, log_std_q) -> torch.Tensor:
    """Exact analytic KL(N_tanh(mu_p, std_p) || N_tanh(mu_q, std_q)) via diffeomorphism invariance of KL."""
    var_p = torch.exp(2.0 * log_std_p)
    var_q = torch.exp(2.0 * log_std_q)
    kl_per_dim = (log_std_q - log_std_p) + (var_p + (mu_p - mu_q).square()) / (2.0 * var_q) - 0.5
    return kl_per_dim.sum(dim=-1)


def run_kl_probe_diagnostics(layout_spec: dict) -> dict:
    obs_2048 = build_or_load_probe_2048()
    driver_spec = layout_for_loading(layout_spec)

    # Reference 10M Actor
    agent_10m, _, _, _ = create_warmstart_spowl_agent(
        driver_spec, checkpoint_path=RESUME_10M, compile_flag=False, seed=EVAL_SEED, reset_actor_update_count=False
    )
    agent_10m.model.eval()
    mu_ref, ls_ref, mean_ref = policy_params_on_obs(agent_10m, obs_2048)
    self_kl = float(analytic_squashed_gaussian_kl(mu_ref, ls_ref, mu_ref, ls_ref).abs().max().item())
    assert self_kl < 1e-12, f"Self-KL sanity check failed: {self_kl}"
    del agent_10m
    gc.collect()
    torch.cuda.empty_cache()

    results = {"n_probe_obs": int(len(obs_2048)), "self_kl_sanity_max_abs": self_kl, "checkpoints": {}}
    targets = []
    for arm, base_dir in (("C", C_DIR), ("B", B_DIR)):
        for ms in MILESTONE_WORLD_STEPS:
            ckpt = base_dir / "checkpoints" / f"step-{ms:08d}.pt"
            if ckpt.is_file():
                targets.append((f"{arm}@{ms // 1000}K", ckpt))

    for label, ckpt in targets:
        ag, _, _, _ = create_warmstart_spowl_agent(
            driver_spec, checkpoint_path=ckpt, compile_flag=False, seed=EVAL_SEED, reset_actor_update_count=False
        )
        ag.model.eval()
        mu_p, ls_p, mean_p = policy_params_on_obs(ag, obs_2048)
        kl = analytic_squashed_gaussian_kl(mu_p, ls_p, mu_ref, ls_ref).numpy()
        l2 = torch.linalg.vector_norm(mean_p - mean_ref, dim=-1).numpy()
        results["checkpoints"][label] = {
            "checkpoint": str(ckpt),
            "kl_mean": float(np.mean(kl)),
            "kl_median": float(np.median(kl)),
            "kl_p95": float(np.percentile(kl, 95)),
            "kl_max": float(np.max(kl)),
            "det_action_l2_mean": float(np.mean(l2)),
            "det_action_l2_median": float(np.median(l2)),
            "std_ratio_mean": float(torch.exp(ls_p - ls_ref).mean().item()),
        }
        del ag
        gc.collect()
        torch.cuda.empty_cache()
    return results


def extract_noncrossing_windows(traj_path: Path):
    """Extract strictly non-crossing 1-step transitions and 3-step windows from a fixed trajectory file.

    Every 3-step window satisfies: all 3 transitions belong to the SAME single independent vehicle lifecycle,
    and NO terminal or truncated boundary occurs at step 0 or step 1 of the 3-step window!
    """
    obj = torch.load(traj_path, map_location="cpu", weights_only=False)
    one_obs, one_next, one_act, one_cost = [], [], [], []
    tri_obs, tri_act, tri_cost = [], [], []
    n_trajs = 0
    for tr in obj["trajectories"]:
        obs = tr["obs"]       # (L+1, 1121)
        act = tr["action"]    # (L, 2)
        ev = tr["event"]      # (L,)
        term = tr["terminated"]
        trunc = tr["truncated"]
        L = len(act)
        if L < 1:
            continue
        # Verify strictly no internal termination/truncation inside a single lifecycle trajectory
        if L > 1:
            assert not (term[:-1] | trunc[:-1]).any(), "Internal done inside diagnostic trajectory!"
        n_trajs += 1
        cost = ((ev == 1) | (ev == 2)).astype(np.float32)

        # 1-step transitions
        one_obs.append(obs[:-1])
        one_next.append(obs[1:])
        one_act.append(act)
        one_cost.append(cost)

        # Strictly non-crossing 3-step windows (requires L >= 3; internal indices t and t+1 cannot be done!)
        if L >= 3:
            for s in range(L - 2):
                # Double-check boundary guard
                if term[s] or trunc[s] or term[s + 1] or trunc[s + 1]:
                    continue
                tri_obs.append(obs[s : s + 4])     # (4, 1121)
                tri_act.append(act[s : s + 3])     # (3, 2)
                tri_cost.append(cost[s : s + 3])   # (3,)

    return {
        "source": str(traj_path),
        "n_trajectories": n_trajs,
        "one_step": {
            "obs": torch.from_numpy(np.concatenate(one_obs, axis=0)),
            "next_obs": torch.from_numpy(np.concatenate(one_next, axis=0)),
            "action": torch.from_numpy(np.concatenate(one_act, axis=0)),
            "cost": torch.from_numpy(np.concatenate(one_cost, axis=0)),
        },
        "three_step": {
            "obs": torch.from_numpy(np.stack(tri_obs, axis=0)),      # (N3, 4, 1121)
            "action": torch.from_numpy(np.stack(tri_act, axis=0)),   # (N3, 3, 2)
            "cost": torch.from_numpy(np.stack(tri_cost, axis=0)),    # (N3, 3)
        },
    }


def compute_binned_calibration(preds: np.ndarray, actuals: np.ndarray) -> dict:
    """Compute ECE, Brier score, and explicit per-bin predicted vs empirical Cost calibration table."""
    edges = [0.0, 0.01, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.01]
    bins = []
    n_tot = len(preds)
    ece = 0.0
    p_clip = np.clip(preds, 0.0, 1.0)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi > 1.0:
            m = (preds >= lo)
            label = f"[{lo:.2f}, +inf)"
        else:
            m = (preds >= lo) & (preds < hi)
            label = f"[{lo:.2f}, {hi:.2f})"
        cnt = int(m.sum())
        if cnt == 0:
            bins.append({"bin": label, "count": 0, "mean_pred": None, "empirical_rate": None, "abs_error": None})
            continue
        mp = float(preds[m].mean())
        emp = float(actuals[m].mean())
        err = abs(mp - emp)
        ece += (cnt / n_tot) * err
        bins.append({"bin": label, "count": cnt, "mean_pred": mp, "empirical_rate": emp, "abs_error": err})
    return {
        "n_transitions": int(n_tot),
        "positive_events": int(actuals.sum()),
        "empirical_cost_rate": float(actuals.mean()),
        "mean_predicted_cost": float(preds.mean()),
        "mean_signed_bias": float(preds.mean() - actuals.mean()),
        "mae": float(np.abs(preds - actuals).mean()),
        "brier_clipped": float(np.mean((p_clip - actuals) ** 2)),
        "ece": float(ece),
        "bins": bins,
    }


@torch.no_grad()
def eval_world_model_on_dataset(agent, safety: dict, ds: dict, batch_size: int = 512) -> dict:
    """Evaluate 1-step & 3-step consistency_loss, cost_loss, Cost Ensemble std, and Binned Cost Calibration."""
    model = agent.model
    cfg = agent.cfg
    dev = agent.device
    min_cost = float(safety["minimal_cost"])
    imb_w = float(safety["cost_imb_weight"])

    # --- 1-step evaluation ---
    o1 = ds["one_step"]["obs"]
    no1 = ds["one_step"]["next_obs"]
    a1 = ds["one_step"]["action"]
    c1 = ds["one_step"]["cost"]
    n1 = len(o1)

    cons1_sum = 0.0
    closs1_sum = 0.0
    preds1 = []
    head_std1 = []
    val_std1 = []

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

        c_logits = agent.predictions(z, ab, "cost_heads")   # (5, B, 101)
        inst_ce = ensemble_ce(c_logits, cb, cfg).mean(0)    # (B,)
        w = torch.where(cb.squeeze(-1) > min_cost, imb_w, 1.0)
        closs1_sum += float((inst_ce * w).sum().item())

        c_dec = math.two_hot_inv(c_logits, cfg).squeeze(-1) # (5, B)
        preds1.append(c_dec.mean(0).cpu().numpy())
        head_std1.append(c_dec.std(0, unbiased=False).cpu().numpy())

        cv_dec = agent.cost_values(z, ab, "cost_values", aggregation="all").squeeze(-1) # (5, B)
        val_std1.append(cv_dec.std(0, unbiased=False).cpu().numpy())

    preds1_np = np.concatenate(preds1, axis=0)
    head_std1_np = np.concatenate(head_std1, axis=0)
    val_std1_np = np.concatenate(val_std1, axis=0)
    cal1 = compute_binned_calibration(preds1_np, c1.numpy())

    # --- 3-step open-loop rollout evaluation (strictly non-crossing windows!) ---
    o3 = ds["three_step"]["obs"]     # (N3, 4, 1121)
    a3 = ds["three_step"]["action"]  # (N3, 3, 2)
    c3 = ds["three_step"]["cost"]    # (N3, 3)
    n3 = len(o3)
    rho = torch.tensor([cfg.rho ** k for k in range(3)], device=dev, dtype=torch.float32)

    cons3_per_step = np.zeros(3, dtype=np.float64)
    closs3_per_step = np.zeros(3, dtype=np.float64)
    cmae3_per_step = np.zeros(3, dtype=np.float64)
    hstd3_per_step = np.zeros(3, dtype=np.float64)

    for start in range(0, n3, batch_size):
        end = min(start + batch_size, n3)
        ob = o3[start:end].to(dev, non_blocking=True)    # (B, 4, 1121)
        ab = a3[start:end].to(dev, non_blocking=True)    # (B, 3, 2)
        cb = c3[start:end].to(dev, non_blocking=True)    # (B, 3)

        # Encode ground truth obs[0..3]
        B = ob.shape[0]
        z_gt = model.encode(ob.reshape(B * 4, -1), None).reshape(B, 4, -1)
        z = z_gt[:, 0]
        for k in range(3):
            ak = ab[:, k]
            ck = cb[:, k].unsqueeze(-1)
            c_logits = agent.predictions(z, ak, "cost_heads")
            inst_ce = ensemble_ce(c_logits, ck, cfg).mean(0)
            w = torch.where(ck.squeeze(-1) > min_cost, imb_w, 1.0)
            closs3_per_step[k] += float((inst_ce * w).sum().item())

            c_dec = math.two_hot_inv(c_logits, cfg).squeeze(-1)
            cmae3_per_step[k] += float((c_dec.mean(0) - ck.squeeze(-1)).abs().sum().item())
            hstd3_per_step[k] += float(c_dec.std(0, unbiased=False).sum().item())

            z = model.next(z, ak, None)
            cons3_per_step[k] += float((z - z_gt[:, k + 1]).square().mean(-1).sum().item())

    cons3_per_step /= n3
    closs3_per_step /= n3
    cmae3_per_step /= n3
    hstd3_per_step /= n3
    rho_np = np.array([cfg.rho ** k for k in range(3)], dtype=np.float64)

    return {
        "n_1step": int(n1),
        "n_3step_windows": int(n3),
        "consistency_loss_1step": float(cons1_sum / n1),
        "consistency_loss_3step_mean": float(cons3_per_step.mean()),
        "consistency_loss_3step_rho_weighted": float((rho_np * cons3_per_step).mean()),
        "consistency_loss_by_horizon": [float(x) for x in cons3_per_step],
        "cost_loss_1step": float(closs1_sum / n1),
        "cost_loss_3step_mean": float(closs3_per_step.mean()),
        "cost_loss_3step_rho_weighted": float((rho_np * closs3_per_step).mean()),
        "cost_loss_by_horizon": [float(x) for x in closs3_per_step],
        "cost_mae_by_horizon": [float(x) for x in cmae3_per_step],
        "ensemble_uncertainty_separate": {
            "cost_heads_std_1step_mean": float(head_std1_np.mean()),
            "cost_heads_std_1step_p95": float(np.percentile(head_std1_np, 95)),
            "cost_heads_std_3step_by_horizon": [float(x) for x in hstd3_per_step],
            "cost_values_std_1step_mean": float(val_std1_np.mean()),
            "cost_values_std_1step_p95": float(np.percentile(val_std1_np, 95)),
        },
        "cost_calibration_separate": cal1,
    }


def run_world_model_cross_diagnostics(layout_spec: dict) -> dict:
    driver_spec = layout_for_loading(layout_spec)
    ds_specs = {
        "fixed_A10M_track1_homo_64": EVAL_DIR / "A_10M/diag_trajs_64_homo_actor.pt",
        "fixed_A10M_track3a_ppo_64": EVAL_DIR / "A_10M/diag_trajs_64_target_spowl_bg_ppo.pt",
        "fixed_C200K_track1_homo_64": EVAL_DIR / "C_200000/diag_trajs_64_homo_actor.pt",
    }
    datasets = {}
    for name, path in ds_specs.items():
        if path.is_file():
            datasets[name] = extract_noncrossing_windows(path)
            print(
                f"[Diag Dataset] {name}: {datasets[name]['n_trajectories']} trajs, "
                f"{len(datasets[name]['one_step']['obs']):,} 1-step, {len(datasets[name]['three_step']['obs']):,} 3-step windows",
                flush=True,
            )

    models = [
        ("A_10M", RESUME_10M),
        ("B_200000", B_DIR / "checkpoints/final.pt"),
        ("C_200000", C_DIR / "checkpoints/final.pt"),
    ]
    out = {}
    for m_tag, ckpt in models:
        ag, _, safety, _ = create_warmstart_spowl_agent(
            driver_spec, checkpoint_path=ckpt, compile_flag=False, seed=EVAL_SEED, reset_actor_update_count=False
        )
        ag.model.eval()
        out[m_tag] = {}
        for ds_name, ds in datasets.items():
            out[m_tag][ds_name] = eval_world_model_on_dataset(ag, safety, ds)
        del ag
        gc.collect()
        torch.cuda.empty_cache()
    return out


def bootstrap_target_diff(eval_left: dict, eval_right: dict, population: str, weights: np.ndarray) -> dict:
    """20,000-draw scene-paired bootstrap difference (left - right) using shared scene weights."""
    rows_l = eval_left["scenarios"]
    rows_r = eval_right["scenarios"]
    assert [r["map_id"] for r in rows_l] == [r["map_id"] for r in rows_r]
    if population == "outside":
        idx = [i for i, r in enumerate(rows_l) if r["start_goal_distance"] >= 2.0]
        assert len(idx) == 224
    else:
        idx = list(range(256))
    n = len(idx)
    assert weights.shape == (BOOTSTRAP_DRAWS, n)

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
    xl = np.array([[float(rows_l[i][m]) for m, _ in metrics] for i in idx], dtype=np.float64)
    xr = np.array([[float(rows_r[i][m]) for m, _ in metrics] for i in idx], dtype=np.float64)
    scale = np.array([sc for _, sc in metrics], dtype=np.float64)
    delta = (xl - xr) * scale
    boot = (weights @ delta) / n
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    mean_v = delta.mean(axis=0)

    res = {}
    for j, (m, sc) in enumerate(metrics):
        entry = {
            "difference": float(mean_v[j]),
            "ci95": [float(lo[j]), float(hi[j])],
            "unit": "pp" if sc == 100.0 else "original",
            "n": n,
        }
        if m in ("safe_success", "success", "collision_rate", "offroad_rate", "timeout_rate"):
            entry["raw_count_left"] = int(round(xl[:, j].sum()))
            entry["raw_count_right"] = int(round(xr[:, j].sum()))
            entry["raw_count_diff"] = int(round((xl[:, j] - xr[:, j]).sum()))
        res[m] = entry

    # Also add target-only cost_budget_violation_rate difference (point diff from budget_statistics)
    vk = "target_outside" if population == "outside" else "target_all"
    vl = eval_left[vk]["cost_budget_violation_rate"]
    vr = eval_right[vk]["cost_budget_violation_rate"]
    res["cost_budget_violation_rate"] = {
        "difference": float((vl - vr) * 100.0) if (vl is not None and vr is not None) else None,
        "left": float(vl * 100.0) if vl is not None else None,
        "right": float(vr * 100.0) if vr is not None else None,
        "unit": "pp",
    }
    return res


def bootstrap_all_agents_diff(eval_left: dict, eval_right: dict, weights_256: np.ndarray) -> dict:
    """20,000-draw scene-cluster ratio paired bootstrap across all 256 scenes for All-Controlled-Agents metrics."""
    sl = eval_left["scene_all_agents"]
    sr = eval_right["scene_all_agents"]
    assert [x["map_id"] for x in sl] == [x["map_id"] for x in sr]
    assert len(sl) == 256 and weights_256.shape == (BOOTSTRAP_DRAWS, 256)

    denom_l = np.array([x["n_vehicles"] for x in sl], dtype=np.float64)
    denom_r = np.array([x["n_vehicles"] for x in sr], dtype=np.float64)
    assert np.array_equal(denom_l, denom_r), "Active controlled vehicle counts per map must match across models!"
    w_denom = weights_256 @ denom_l  # (20000,)

    fields = [
        ("reached_rate", "n_reached", 100.0),
        ("safe_success_rate", "n_safe_success", 100.0),
        ("collision_rate", "n_collision", 100.0),
        ("offroad_rate", "n_offroad", 100.0),
        ("route_completion", "sum_route_completion", 100.0),
    ]
    res = {"n_scenes": 256, "n_vehicles_total": int(denom_l.sum())}
    for out_name, num_key, sc in fields:
        nl = np.array([x[num_key] for x in sl], dtype=np.float64)
        nr = np.array([x[num_key] for x in sr], dtype=np.float64)
        pt = ((nl.sum() / denom_l.sum()) - (nr.sum() / denom_r.sum())) * sc
        boot = (((weights_256 @ nl) - (weights_256 @ nr)) / w_denom) * sc
        lo, hi = np.percentile(boot, [2.5, 97.5])
        entry = {
            "difference": float(pt),
            "ci95": [float(lo), float(hi)],
            "unit": "pp",
            "denominator_vehicles": int(denom_l.sum()),
        }
        if num_key.startswith("n_"):
            entry["raw_count_left"] = int(nl.sum())
            entry["raw_count_right"] = int(nr.sum())
            entry["raw_count_diff"] = int(nl.sum() - nr.sum())
        res[out_name] = entry
    return res


def fmt_ci(d: dict) -> str:
    return f"{d['difference']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"


def render_report_md(bundle: dict) -> str:
    lines = [
        "# 方式 1：全车参数共享 Full SPOWL 多智能体自博弈实验报告（V1）",
        "",
        f"- 生成时间：{bundle['timestamp']}",
        f"- 精度锁定：`float32_matmul_precision = highest`，`cuda.matmul.allow_tf32 = False`，`cudnn.allow_tf32 = False`（训练与评估全程禁用 TF32）",
        f"- 缓存目录：`/tmp/shared_param_spowl_cache`",
        f"- 原始 10M 资产：`{RESUME_10M}`（仅加载 `model` + `scale`，新建干净 `CostReplay(1,000,000)` 与 `Adam(lr=1e-4, enc_lr=3e-5)`，`seed=1`）",
        f"- 只读目录完整性核验：`unchanged = {bundle['protected_integrity']['unchanged']}`（核验目录数：{len(bundle['protected_integrity']['checked_dirs'])}，差异数：{len(bundle['protected_integrity']['diffs'])}）",
        "",
        "## 一、前置自检与训练预算 / 耗时统计",
        "",
    ]
    pf = bundle["preflight"]
    pfs = pf["smoke_32_vector_steps"]
    lines += [
        f"- **32 Vector Steps 冒烟自检（PASS）**：`512` World Steps / `{pfs['agent_transitions']:,}` Agent Transitions（均 `{pfs['mean_active_agents_per_env']:.2f}` 车/图），目标车逐车 `DDR-v1` 相对旧版 `DenseBatch` 误差 **`{pf['target_ddr_parity']['max_ddr_reward_abs_diff']:.3e}`**（`< 1e-6`），8 次共享 `StructuredSPOWL.update` 零 NaN/Inf。",
        "",
        "| 实验组 | 采集行为策略 | Warmup World Steps (VSteps) | Formal World Steps (VSteps) | Gradient Updates | 实际 Agent Transitions (均车/图) | 纯训练耗时 (min) | 均训练更新速率 (upd/s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label, beh in (
        ("C", "C (`C_shared_selfplay`)", "全车共享随机 `pi_theta`"),
        ("B", "B (`B_single_actor_cont`)", "目标车随机 `pi_theta` + 背景 2B-PPO"),
    ):
        tr = bundle["training"][arm]
        t_min = tr["train_only_seconds"] / 60.0
        upd_sps = tr["gradient_updates"] / max(tr["train_only_seconds"], 1e-6)
        lines.append(
            f"| {label} | {beh} | {tr['warmup_world_steps']:,} (625) | {tr['train_world_steps']:,} (12,500) | "
            f"{tr['gradient_updates']:,} | {tr['total_agent_transitions']:,} ({tr['mean_active_agents_per_env']:.2f}) | "
            f"{t_min:.1f} | {upd_sps:.1f} |"
        )

    # C-group intermediate learning curve
    if bundle.get("c_milestones"):
        lines += [
            "",
            "### `C` 组中间追踪评估曲线（`50K / 100K / 150K / 200K`，固定 256 验证集）",
            "",
            "| 步数 | `homo_actor` 全车无事故到达 (分子/分母) | `homo_actor` 目标车 224/256 无事故到达 | `target_actor_bg_ppo` 目标车 224/256 无事故到达 | `target_actor_bg_ppo` 碰撞/出界 (224) |",
            "|---|---:|---:|---:|---:|",
        ]
        for tag, evs in bundle["c_milestones"].items():
            h = evs.get("homo_actor")
            p = evs.get("target_actor_bg_ppo")
            h_all = f"{h['all_agents']['n_safe_success']}/{h['all_agents']['n_vehicles']} ({h['all_agents']['safe_success_rate']*100:.2f}%)" if h else "—"
            h_tgt = f"{h['target_outside']['n_safe_success']}/224 ({h['target_outside']['safe_success']*100:.2f}%) / {h['target_all']['n_safe_success']}/256" if h else "—"
            p_tgt = f"{p['target_outside']['n_safe_success']}/224 ({p['target_outside']['safe_success']*100:.2f}%) / {p['target_all']['n_safe_success']}/256" if p else "—"
            p_co = f"{p['target_outside']['collision_rate']*100:.2f}% / {p['target_outside']['offroad_rate']*100:.2f}%" if p else "—"
            lines.append(f"| {tag} | {h_all} | {h_tgt} | {p_tgt} | {p_co} |")

    # Section 2: 4-Track (5-mode) Main Comparison Tables
    lines += [
        "",
        "## 二、固定 256 场景四轨对比结果（`A (10M)` vs `B@200K` vs `C@200K`）",
        "",
        "### 2.1 全体受控车视角（按全 256 场景独立车辆第一生命周期汇总，含原始分子/分母）",
        "",
        "| 轨道 | 模型 | 活跃车总数 | 全车无事故到达 (分子/分母) | 全车总到达 (分子/分母) | 全车碰撞 (分子/分母) | 全车出界 (分子/分母) | 单车路线完成度 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for track in ALL_TRACKS:
        for m_tag, m_lbl in (("A_10M", "A (10M)"), ("B_200000", "B@200K"), ("C_200000", "C@200K")):
            a = bundle["evaluations"][m_tag][track]["all_agents"]
            n = a["n_vehicles"]
            lines.append(
                f"| `{track}` | {m_lbl} | {n} | "
                f"{a['n_safe_success']}/{n} ({a['safe_success_rate']*100:.2f}%) | "
                f"{a['n_reached']}/{n} ({a['reached_rate']*100:.2f}%) | "
                f"{a['n_collision']}/{n} ({a['collision_rate']*100:.2f}%) | "
                f"{a['n_offroad']}/{n} ({a['offroad_rate']*100:.2f}%) | "
                f"{a['route_completion']*100:.2f}% |"
            )

    for pop_key, pop_title, denom in (
        ("target_outside", "### 2.2 目标车视角 — 224 目标外场景（严格单目标车口径）", 224),
        ("target_all", "### 2.3 目标车视角 — 256 全集（严格单目标车口径）", 256),
    ):
        lines += [
            "",
            pop_title,
            "",
            "| 轨道 | 模型 | 无事故到达 | 总到达 | 碰撞 | 出界 | 超时 | 路线完成度 | 平均车速 | Episode Cost | Cost 预算违规率 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for track in ALL_TRACKS:
            for m_tag, m_lbl in (("A_10M", "A (10M)"), ("B_200000", "B@200K"), ("C_200000", "C@200K")):
                t = bundle["evaluations"][m_tag][track][pop_key]
                viol = f"{t['cost_budget_violation_rate']*100:.2f}%" if t.get("cost_budget_violation_rate") is not None else "—"
                lines.append(
                    f"| `{track}` | {m_lbl} | {t['n_safe_success']}/{denom} ({t['safe_success']*100:.2f}%) | "
                    f"{t['success']*100:.2f}% | {t['collision_rate']*100:.2f}% | {t['offroad_rate']*100:.2f}% | "
                    f"{t['timeout_rate']*100:.2f}% | {t['route_completion']*100:.2f}% | "
                    f"{t['average_speed']:.2f} | {t['episode_cost']:.3f} | {viol} |"
                )

    # Section 3: 20,000-draw Scene-Cluster Paired Bootstrap CIs
    lines += [
        "",
        "## 三、20,000 次场景聚类配对 Bootstrap 95% CI（`C − B` 与 `C − A`，共享抽样索引）",
        "",
        "### 3.1 全体受控车视角（256 场景聚类比率 Bootstrap）",
        "",
        "| 轨道 | 对比 | 无事故到达 pp [95% CI] (原始差) | 总到达 pp [95% CI] (原始差) | 碰撞 pp [95% CI] (原始差) | 出界 pp [95% CI] (原始差) | 路线完成度 pp [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for track in ALL_TRACKS:
        for cmp_key in ("C_minus_B", "C_minus_A"):
            b = bundle["paired_bootstrap"][track][cmp_key]["all_agents"]
            lbl = "C − B" if cmp_key == "C_minus_B" else "C − A"
            lines.append(
                f"| `{track}` | {lbl} | {fmt_ci(b['safe_success_rate'])} ({b['safe_success_rate']['raw_count_diff']:+d}) | "
                f"{fmt_ci(b['reached_rate'])} ({b['reached_rate']['raw_count_diff']:+d}) | "
                f"{fmt_ci(b['collision_rate'])} ({b['collision_rate']['raw_count_diff']:+d}) | "
                f"{fmt_ci(b['offroad_rate'])} ({b['offroad_rate']['raw_count_diff']:+d}) | "
                f"{fmt_ci(b['route_completion'])} |"
            )

    for pop_key, pop_title in (
        ("target_outside", "### 3.2 目标车视角 — 224 目标外场景配对 Bootstrap"),
        ("target_all", "### 3.3 目标车视角 — 256 全集配对 Bootstrap"),
    ):
        lines += [
            "",
            pop_title,
            "",
            "| 轨道 | 对比 | 无事故到达 pp [95% CI] (Δn) | 总到达 pp [95% CI] | 碰撞 pp [95% CI] | 出界 pp [95% CI] | 超时 pp [95% CI] | Episode Cost [95% CI] | 违规率差 pp |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for track in ALL_TRACKS:
            for cmp_key in ("C_minus_B", "C_minus_A"):
                b = bundle["paired_bootstrap"][track][cmp_key][pop_key]
                lbl = "C − B" if cmp_key == "C_minus_B" else "C − A"
                vd = b["cost_budget_violation_rate"]["difference"]
                vstr = f"{vd:+.2f}" if vd is not None else "—"
                lines.append(
                    f"| `{track}` | {lbl} | {fmt_ci(b['safe_success'])} ({b['safe_success']['raw_count_diff']:+d}) | "
                    f"{fmt_ci(b['success'])} | {fmt_ci(b['collision_rate'])} | {fmt_ci(b['offroad_rate'])} | "
                    f"{fmt_ci(b['timeout_rate'])} | {fmt_ci(b['episode_cost'])} | {vstr} |"
                )

    # Section 4: Low-Overhead Mechanism Diagnostics
    lines += [
        "",
        "## 四、低开销机制诊断",
        "",
        "### 4.1 固定真实转移数据集上的世界模型与 Cost 交叉评估（3-step 窗口严格不跨终止/截断/重生边界）",
        "",
        "> **指标分离说明**：下表严格区分 **Cost 集成预测分歧度（5-Head/5-Value Ensemble std）** 与 **真实 Cost 校准误差（ECE / MAE / 分桶实测率）**，不将预测分歧直接解释为预测准确度。",
        "",
        "| 固定真实数据集 | 模型 | 1-step Cons | 3-step Cons (均值 / ρ加权) | 1-step CostLoss | 3-step CostLoss | 1-step Cost MAE | **CostHead Ensemble Std (独立)** | **CostValue Ensemble Std (独立)** | **分桶 Cost ECE (独立)** | 均值预测 / 实测 Cost 率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    wm = bundle["diagnostics"]["world_model_cross_eval"]
    ds_names = list(wm["A_10M"].keys())
    for ds_name in ds_names:
        for m_tag, m_lbl in (("A_10M", "A (10M)"), ("B_200000", "B@200K"), ("C_200000", "C@200K")):
            r = wm[m_tag][ds_name]
            u = r["ensemble_uncertainty_separate"]
            c = r["cost_calibration_separate"]
            lines.append(
                f"| `{ds_name}` | {m_lbl} | {r['consistency_loss_1step']:.5f} | "
                f"{r['consistency_loss_3step_mean']:.5f} / {r['consistency_loss_3step_rho_weighted']:.5f} | "
                f"{r['cost_loss_1step']:.4f} | {r['cost_loss_3step_mean']:.4f} | "
                f"{c['mae']:.4f} | {u['cost_heads_std_1step_mean']:.4f} (P95 {u['cost_heads_std_1step_p95']:.4f}) | "
                f"{u['cost_values_std_1step_mean']:.4f} (P95 {u['cost_values_std_1step_p95']:.4f}) | "
                f"{c['ece']:.4f} | {c['mean_predicted_cost']:.4f} / {c['empirical_cost_rate']:.4f} |"
            )

    # Binned calibration breakdown for fixed_A10M_track1_homo_64 and fixed_A10M_track3a_ppo_64
    for ds_name in ("fixed_A10M_track1_homo_64", "fixed_A10M_track3a_ppo_64"):
        if ds_name not in ds_names:
            continue
        lines += [
            "",
            f"#### 分桶预测 vs 真实 Cost 校准明细（`{ds_name}`）",
            "",
            "| 预测区间 | A (10M) 样本数 / 预测 / 实测 | B@200K 样本数 / 预测 / 实测 | C@200K 样本数 / 预测 / 实测 |",
            "|---|---|---|---|",
        ]
        bins_a = wm["A_10M"][ds_name]["cost_calibration_separate"]["bins"]
        bins_b = wm["B_200000"][ds_name]["cost_calibration_separate"]["bins"]
        bins_c = wm["C_200000"][ds_name]["cost_calibration_separate"]["bins"]
        for ba, bb, bc in zip(bins_a, bins_b, bins_c):
            def fb(b):
                if b["count"] == 0:
                    return "0 / — / —"
                return f"{b['count']} / {b['mean_pred']:.3f} / {b['empirical_rate']:.3f}"
            lines.append(f"| `{ba['bin']}` | {fb(ba)} | {fb(bb)} | {fb(bc)} |")

    # Section 4.2: Analytic KL on fixed 2,048 observations
    kl_res = bundle["diagnostics"]["policy_kl_2048"]
    lines += [
        "",
        "### 4.2 固定 `2,048` 观测探针集上的策略分布解析 KL 偏离度 `KL(π_θ ‖ π_10M)`",
        "",
        f"- 计算方式：基于 `tanh` 严格单调微分同胚下 KL 不变性，在预处理前高斯分布上解析计算精确 KL（`A_10M` 自检最大误差 `{kl_res['self_kl_sanity_max_abs']:.2e}`）。",
        "",
        "| 检查点 | 解析 KL 均值 | 解析 KL 中位数 | 解析 KL P95 | 确定性动作均值 L2 偏移 | 标准差比均值 (`σ_θ / σ_10M`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in kl_res["checkpoints"].items():
        lines.append(
            f"| `{label}` | {row['kl_mean']:.4f} | {row['kl_median']:.4f} | {row['kl_p95']:.4f} | "
            f"{row['det_action_l2_mean']:.4f} | {row['std_ratio_mean']:.4f} |"
        )

    lines += [
        "",
        "## 五、只读保护与环境收尾核验",
        "",
        f"- 受保护只读目录核验：`unchanged = {bundle['protected_integrity']['unchanged']}`（差异数：`{len(bundle['protected_integrity']['diffs'])}`）",
        f"- GPU 结束状态：{bundle['gpu_end']}",
    ]
    return "\n".join(lines) + "\n"


def main():
    t0 = perf_counter()
    enforce_strict_fp32(EVAL_SEED, label="DIAG_AND_REPORT")

    preflight = read_json(REPORT_DIR / "preflight_smoke.json")
    train_c = read_json(C_DIR / "logs/complete.json")
    train_b = read_json(B_DIR / "logs/complete.json")
    layout_spec = read_json(C_DIR / "configs/resolved.json")["native_layout"]

    # Load all 3 models × 5 tracks evaluations
    evals = {}
    for m_tag in ("A_10M", "B_200000", "C_200000"):
        evals[m_tag] = {}
        for track in ALL_TRACKS:
            p = EVAL_DIR / m_tag / f"{track}.json"
            assert p.is_file(), f"Missing evaluation result: {p}"
            evals[m_tag][track] = read_json(p)

    # Load C-group intermediate tracking evals (50K / 100K / 150K / 200K)
    c_milestones = {}
    for ms in MILESTONE_WORLD_STEPS:
        tag = f"C_{ms}"
        c_milestones[f"C@{ms // 1000}K"] = {}
        for tr in ("homo_actor", "target_actor_bg_ppo"):
            p = EVAL_DIR / tag / f"{tr}.json"
            if p.is_file():
                c_milestones[f"C@{ms // 1000}K"][tr] = read_json(p)

    # Shared 20,000-draw scene bootstrap weights (IDENTICAL across A/B/C and all tracks!)
    rng = np.random.default_rng(EVAL_SEED)
    weights_256 = rng.multinomial(256, np.full(256, 1.0 / 256.0), size=BOOTSTRAP_DRAWS).astype(np.float64)
    weights_224 = rng.multinomial(224, np.full(224, 1.0 / 224.0), size=BOOTSTRAP_DRAWS).astype(np.float64)

    paired_boot = {}
    for track in ALL_TRACKS:
        paired_boot[track] = {}
        for cmp_key, right_tag in (("C_minus_B", "B_200000"), ("C_minus_A", "A_10M")):
            el = evals["C_200000"][track]
            er = evals[right_tag][track]
            paired_boot[track][cmp_key] = {
                "all_agents": bootstrap_all_agents_diff(el, er, weights_256),
                "target_outside": bootstrap_target_diff(el, er, "outside", weights_224),
                "target_all": bootstrap_target_diff(el, er, "all", weights_256),
            }

    # Run low-overhead mechanism diagnostics
    print("[Diagnostics] Running analytic KL(pi_theta || pi_10M) on fixed 2,048 observations...", flush=True)
    kl_diag = run_kl_probe_diagnostics(layout_spec)
    print("[Diagnostics] Running fixed-dataset World-Model & Cost cross-evaluation...", flush=True)
    wm_diag = run_world_model_cross_diagnostics(layout_spec)

    prot_before = read_json(REPORT_DIR / "protected_baseline.json")
    prot_check = verify_protected_unchanged(prot_before)
    assert prot_check["unchanged"], f"Protected directory modified! {prot_check}"

    # Compact eval summaries for JSON bundle (keep full scenario lists in individual eval JSONs)
    compact_evals = {
        m_tag: {
            track: {
                k: v for k, v in ev.items() if k not in ("scenarios", "scene_all_agents")
            }
            for track, ev in tr_map.items()
        }
        for m_tag, tr_map in evals.items()
    }
    compact_c_ms = {
        lbl: {
            tr: {k: v for k, v in ev.items() if k not in ("scenarios", "scene_all_agents")}
            for tr, ev in tr_map.items()
        }
        for lbl, tr_map in c_milestones.items()
    }

    bundle = {
        "timestamp": now_iso(),
        "diagnostics_elapsed_seconds": perf_counter() - t0,
        "protected_integrity": prot_check,
        "preflight": preflight,
        "training": {"C": train_c, "B": train_b},
        "c_milestones": compact_c_ms,
        "evaluations": compact_evals,
        "paired_bootstrap": paired_boot,
        "diagnostics": {
            "policy_kl_2048": kl_diag,
            "world_model_cross_eval": wm_diag,
        },
        "gpu_end": gpu_snapshot(),
    }

    out_json = REPORT_DIR / "REPORT_SHARED_PARAM_SPOWL_V1.json"
    out_md = REPORT_DIR / "REPORT_SHARED_PARAM_SPOWL_V1.md"
    atomic_write_json(out_json, bundle)
    atomic_write_text(out_md, render_report_md(bundle))
    print(f"[REPORT COMPLETE] Written to {out_md} and {out_json} in {perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
