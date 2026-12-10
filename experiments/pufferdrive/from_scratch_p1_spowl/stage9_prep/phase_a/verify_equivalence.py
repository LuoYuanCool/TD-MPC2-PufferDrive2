"""Phase A Equivalence Verification:
- Optimization #1: GPUReplay exact VRAM budget & CPU-vs-GPU sampling comparison
- Optimization #3: FastOnlinePlanner equivalence check
- Layer 1: Single-step numerical equivalence (A / B / C; FP32 highest & TF32 high vs Legacy Eager FP32)
- Layer 2: Continuous 100-step & 1,000-step drift (A / B / C; FP32 highest & TF32 high vs Legacy Eager FP32)

All executed on temporary in-memory clones with ZERO formal training writes.
"""
import argparse
import copy
import gc
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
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
from common_v2 import INITIAL, configure_device
from offline_common import restore_rng, rng_state
from runtime import StrictCapture, actor_weight
from check03 import Planner


def flatten_tensors(obj, prefix=""):
    """Yield (name, tensor) for all floating-point tensors in nested dicts/lists/tuples."""
    if torch.is_tensor(obj):
        if obj.is_floating_point():
            yield prefix, obj.detach().to(dtype=torch.float64, device="cpu")
        return
    if isinstance(obj, dict):
        for k in sorted(obj.keys(), key=str):
            sub = f"{prefix}.{k}" if prefix else str(k)
            yield from flatten_tensors(obj[k], sub)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            sub = f"{prefix}[{i}]"
            yield from flatten_tensors(v, sub)


def error_stats(got, ref) -> dict:
    """Compute max_abs, max_rel, l2, rel_l2, nan_inf_count over matching tensor trees."""
    got_map = dict(flatten_tensors(got))
    ref_map = dict(flatten_tensors(ref))
    assert got_map.keys() == ref_map.keys(), (
        set(got_map.keys()) - set(ref_map.keys()),
        set(ref_map.keys()) - set(got_map.keys()),
    )
    max_abs = 0.0
    max_rel = 0.0
    sq_diff = 0.0
    sq_ref = 0.0
    nonfinite = 0
    worst_key = None
    for k, r in ref_map.items():
        g = got_map[k]
        assert g.shape == r.shape, (k, g.shape, r.shape)
        if not torch.isfinite(g).all() or not torch.isfinite(r).all():
            nonfinite += int((~torch.isfinite(g)).sum().item() + (~torch.isfinite(r)).sum().item())
            continue
        diff = (g - r).abs()
        m_abs = float(diff.max().item()) if diff.numel() else 0.0
        if m_abs > max_abs:
            max_abs = m_abs
            worst_key = k
        denom = r.abs().clamp_min(1e-8)
        m_rel = float((diff / denom).max().item()) if diff.numel() else 0.0
        if m_rel > max_rel:
            max_rel = m_rel
        sq_diff += float(diff.square().sum().item())
        sq_ref += float(r.square().sum().item())
    l2 = float(np.sqrt(sq_diff))
    ref_l2 = float(np.sqrt(sq_ref))
    rel_l2 = l2 / max(ref_l2, 1e-12)
    return {
        "max_abs": max_abs,
        "max_rel": max_rel,
        "l2": l2,
        "rel_l2": rel_l2,
        "ref_l2": ref_l2,
        "nonfinite": nonfinite,
        "worst_key": worst_key,
    }


def snapshot_agent(agent):
    return {
        "model": {
            k: v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v)
            for k, v in agent.model.state_dict().items()
        },
        "optim": copy.deepcopy(agent.optim.state_dict()),
        "pi_optim": copy.deepcopy(agent.pi_optim.state_dict()),
        "scale": copy.deepcopy(agent.scale.state_dict()),
    }


def restore_agent(agent, snap):
    agent.model.load_state_dict(copy.deepcopy(snap["model"]), strict=True)
    agent.optim.load_state_dict(copy.deepcopy(snap["optim"]))
    agent.pi_optim.load_state_dict(copy.deepcopy(snap["pi_optim"]))
    agent.scale.load_state_dict(copy.deepcopy(snap["scale"]))


def attach_grad_hooks(agent):
    """Capture Critic/Encoder (`optim`) grads and Actor (`pi_optim`) grads right before optimizer.step().

    Using optimizer step_pre_hooks works identically for both `.backward()` (Arm A) and
    `torch.autograd.grad(...)` + `p.grad = g` (Arms B/C), and is 100% CUDA-Graph capturable.
    """
    critic_grads = {}
    actor_grads = {}
    name_by_id = {id(p): name for name, p in agent.model.named_parameters()}
    critic_pairs = []
    for group in agent.optim.param_groups:
        for p in group["params"]:
            if p.requires_grad:
                name = name_by_id[id(p)]
                buf = torch.zeros_like(p)
                critic_grads[name] = buf
                critic_pairs.append((p, buf))
    actor_pairs = []
    for group in agent.pi_optim.param_groups:
        for p in group["params"]:
            if p.requires_grad:
                name = name_by_id[id(p)]
                buf = torch.zeros_like(p)
                actor_grads[name] = buf
                actor_pairs.append((p, buf))

    def _capture_critic(_opt, _args, _kwargs):
        for p, buf in critic_pairs:
            if p.grad is not None:
                buf.copy_(p.grad)

    def _capture_actor(_opt, _args, _kwargs):
        for p, buf in actor_pairs:
            if p.grad is not None:
                buf.copy_(p.grad)

    handles = [
        agent.optim.register_step_pre_hook(_capture_critic),
        agent.pi_optim.register_step_pre_hook(_capture_actor),
    ]
    return critic_grads, actor_grads, handles


def verify_online_planner(saved_init) -> dict:
    """Verify compiled FastOnlinePlanner._plan_spowl vs legacy uncompiled Planner._plan_spowl (H=3 implicit)."""
    fast_learner.set_matmul_precision("highest")
    agent, _ = fast_learner.make_stage9_v2("C", fused_phys=False, compile_update=False, capacity=4096)
    obs_cpu = saved_init["buffer"]["buffer"]["_storage"]["_storage"]["obs"][:16].clone()
    obs_gpu = obs_cpu.to(agent.device)
    first_gpu = torch.zeros(16, dtype=torch.bool, device=agent.device)
    first_gpu[0] = True
    prev_gpu = torch.zeros((3, 16, 2), device=agent.device)

    p_ref = Planner(agent, 16)
    p_fast = fast_learner.FastOnlinePlanner(agent, 16, compile_planner=True)

    # Warmup compile for both eval modes
    for ev in (False, True):
        p_fast._plan_spowl(obs_gpu, first_gpu, prev_gpu, ev)
    torch.cuda.synchronize()

    out = {}
    for ev in (False, True):
        rng = rng_state()
        r_act, r_mean, r_tele, r_fail, r_pol, r_plan = p_ref._plan_spowl(obs_gpu, first_gpu, prev_gpu, ev)
        torch.cuda.synchronize()
        restore_rng(rng)
        f_act, f_mean, f_tele, f_fail, f_pol, f_plan = p_fast._plan_spowl(obs_gpu, first_gpu, prev_gpu, ev)
        torch.cuda.synchronize()
        out[f"evaluation_{ev}"] = {
            "action": error_stats(f_act, r_act),
            "warm_mean": error_stats(f_mean, r_mean),
            "telemetry": error_stats(f_tele, r_tele),
            "policy": error_stats(f_pol, r_pol),
            "plan": error_stats(f_plan, r_plan),
            "failed_exact_match": bool(torch.equal(f_fail, r_fail)),
        }
    del agent, p_ref, p_fast
    gc.collect()
    torch.cuda.empty_cache()
    return out


def verify_layer1_single_step(saved_init, arm: str) -> dict:
    """Layer 1 single-step numerical equivalence for one arm (legacy eager FP32 vs fast FP32 vs fast TF32)."""
    print(f"[Layer 1] Running arm {arm} ...", flush=True)
    fast_learner.set_matmul_precision("highest")
    a_ref, _ = fast_learner.make_stage9_v2(arm, fused_phys=False, compile_update=False, capacity=4096)
    s_buf = copy.deepcopy(saved_init["buffer"])
    s_buf["capacity"] = 4096
    r_gpu = gpu_replay.GPUReplay(a_ref.cfg, storage_device="cuda:0")
    r_gpu.install(s_buf)

    torch.manual_seed(20261208)
    torch.cuda.manual_seed_all(20261208)
    idx = r_gpu.pregenerate_update_indices(4)
    warm_batches = [r_gpu.gather_packed_window(idx[i]) for i in range(3)]
    test_batch = r_gpu.gather_packed_window(idx[3])

    # Run 3 eager warmup steps so Adam state (exp_avg, exp_avg_sq, step=3) is non-trivial
    a_ref.terminal_weight.fill_(0.5)
    for b in warm_batches:
        a_ref.update_batch(*b)
    torch.cuda.synchronize()
    base_snap = snapshot_agent(a_ref)
    base_rng = rng_state()

    # 1) Reference: Legacy Eager FP32 (highest)
    cg_ref, ag_ref, h_ref = attach_grad_hooks(a_ref)
    restore_rng(base_rng)
    metrics_ref = a_ref.update_batch(*test_batch)
    torch.cuda.synchronize()
    ref_out = {
        "metrics": {k: v.detach().cpu().clone() for k, v in metrics_ref.items()},
        "critic_grads": {k: v.detach().cpu().clone() for k, v in cg_ref.items()},
        "actor_grads": {k: v.detach().cpu().clone() for k, v in ag_ref.items()},
        "state": snapshot_agent(a_ref),
    }
    for h in h_ref:
        h.remove()
    del a_ref
    gc.collect()
    torch.cuda.empty_cache()

    results = {"arm": arm, "variants": {}}
    for label, prec in (("fast_fp32_highest", "highest"), ("fast_tf32_high", "high")):
        fast_learner.set_matmul_precision(prec)
        a_fast, _ = fast_learner.make_stage9_v2(arm, fused_phys=True, compile_update=True, capacity=4096)
        a_fast.terminal_weight.fill_(0.5)
        restore_agent(a_fast, base_snap)

        # Warmup compilation before attaching grad hooks & capturing CUDA graph
        t_c0 = perf_counter()
        a_fast.update_batch(*test_batch)
        torch.cuda.synchronize()
        compile_s = perf_counter() - t_c0

        restore_agent(a_fast, base_snap)
        cg_f, ag_f, h_f = attach_grad_hooks(a_fast)
        cap = StrictCapture(a_fast.update_batch, a_fast.device)
        cap.warmup = 0

        restore_rng(base_rng)
        torch.cuda.reset_peak_memory_stats()
        metrics_f = cap(*test_batch)
        torch.cuda.synchronize()
        assert cap.graph is not None and not cap.disabled, f"CUDA Graph capture failed on {arm}/{label}"
        peak_gb = torch.cuda.max_memory_allocated() / 1e9

        got_out = {
            "metrics": {k: v.detach().cpu().clone() for k, v in metrics_f.items()},
            "critic_grads": {k: v.detach().cpu().clone() for k, v in cg_f.items()},
            "actor_grads": {k: v.detach().cpu().clone() for k, v in ag_f.items()},
            "state": snapshot_agent(a_fast),
        }
        loss_keys = [k for k in ref_out["metrics"] if "loss" in k or k in ("phi_AL", "psi")]
        comp = {
            "losses": error_stats({k: got_out["metrics"][k] for k in loss_keys},
                                  {k: ref_out["metrics"][k] for k in loss_keys}),
            "all_metrics": error_stats(got_out["metrics"], ref_out["metrics"]),
            "critic_encoder_grads": error_stats(got_out["critic_grads"], ref_out["critic_grads"]),
            "actor_grads": error_stats(got_out["actor_grads"], ref_out["actor_grads"]),
            "updated_params": error_stats(got_out["state"]["model"], ref_out["state"]["model"]),
            "optim_state": error_stats(got_out["state"]["optim"], ref_out["state"]["optim"]),
            "pi_optim_state": error_stats(got_out["state"]["pi_optim"], ref_out["state"]["pi_optim"]),
            "running_scale": error_stats(got_out["state"]["scale"], ref_out["state"]["scale"]),
        }
        total_nonfinite = sum(v["nonfinite"] for v in comp.values())
        fp32_gate_pass = (
            total_nonfinite == 0
            and comp["losses"]["max_abs"] < 1e-5
            and comp["critic_encoder_grads"]["max_abs"] < 1e-5
            and comp["actor_grads"]["max_abs"] < 1e-5
            and comp["updated_params"]["max_abs"] < 1e-5
        )
        results["variants"][label] = {
            "precision": prec,
            "captured_cuda_graph": True,
            "compile_warmup_seconds": compile_s,
            "peak_allocated_gb": peak_gb,
            "total_nonfinite": total_nonfinite,
            "passes_1e5_gate": fp32_gate_pass,
            "errors": comp,
        }
        print(
            f"  [Layer 1 {arm}/{label}] pass={fp32_gate_pass} loss={comp['losses']['max_abs']:.2e} "
            f"c_grad={comp['critic_encoder_grads']['max_abs']:.2e} "
            f"a_grad={comp['actor_grads']['max_abs']:.2e} "
            f"param={comp['updated_params']['max_abs']:.2e} scale={comp['running_scale']['max_abs']:.2e}",
            flush=True,
        )
        for h in h_f:
            h.remove()
        del cap, a_fast
        gc.collect()
        torch.cuda.empty_cache()

    del r_gpu
    gc.collect()
    torch.cuda.empty_cache()
    return results


def verify_layer2_multi_step(saved_init, arm: str, total_steps: int = 1000) -> dict:
    """Layer 2 continuous 100-step and 1,000-step drift across A/B/C on identical pre-sampled batch sequence."""
    print(f"[Layer 2] Running arm {arm} for {total_steps} steps ...", flush=True)
    fast_learner.set_matmul_precision("highest")
    s_buf = copy.deepcopy(saved_init["buffer"])
    s_buf["capacity"] = 4096
    a_tmp, _ = fast_learner.make_stage9_v2(arm, fused_phys=False, compile_update=False, capacity=4096)
    r_gpu = gpu_replay.GPUReplay(a_tmp.cfg, storage_device="cuda:0")
    r_gpu.install(s_buf)

    # Pre-generate 3 warmup + total_steps fixed index sets so ALL three runs see the EXACT SAME Batch sequence!
    torch.manual_seed(20261209)
    torch.cuda.manual_seed_all(20261209)
    all_idx = r_gpu.pregenerate_update_indices(total_steps + 3)
    warm_idx = all_idx[:3]
    seq_idx = all_idx[3:]

    # Warmup 3 eager steps so Adam is initialized before step 1 of drift measurement
    a_tmp.terminal_weight.fill_(actor_weight(100000))
    for i in range(3):
        a_tmp.update_batch(*r_gpu.gather_packed_window(warm_idx[i]))
    torch.cuda.synchronize()
    init_snap = snapshot_agent(a_tmp)
    init_rng = rng_state()
    del a_tmp
    gc.collect()
    torch.cuda.empty_cache()

    def run_variant(label: str, *, prec: str, fused_phys: bool, compile_update: bool, capture: bool):
        fast_learner.set_matmul_precision(prec)
        agent, _ = fast_learner.make_stage9_v2(
            arm, fused_phys=fused_phys, compile_update=compile_update, capacity=4096
        )
        restore_agent(agent, init_snap)
        agent.terminal_weight.fill_(actor_weight(100000))

        # Warmup compilation on first batch, then cleanly restore initial snapshot & RNG
        # BEFORE constructing StrictCapture so CUDA Graph bakes the live optimizer tensor pointers!
        first_batch = r_gpu.gather_packed_window(seq_idx[0])
        if compile_update:
            agent.update_batch(*first_batch)
            torch.cuda.synchronize()
            restore_agent(agent, init_snap)
        runner = StrictCapture(agent.update_batch, agent.device) if capture else agent.update_batch
        if capture:
            runner.warmup = 0

        restore_rng(init_rng)
        loss_curve = np.zeros((total_steps, 2), dtype=np.float64)  # total_loss, pi_loss
        nonfinite_steps = 0
        snaps = {}
        t0 = perf_counter()
        for t in range(total_steps):
            batch = r_gpu.gather_packed_window(seq_idx[t])
            agent.terminal_weight.fill_(actor_weight(100000 + t + 1))
            m = runner(*batch)
            tl = float(m["total_loss"].item())
            pl = float(m["pi_loss"].item())
            loss_curve[t, 0] = tl
            loss_curve[t, 1] = pl
            if not (np.isfinite(tl) and np.isfinite(pl)):
                nonfinite_steps += 1
            if (t + 1) in (100, total_steps):
                torch.cuda.synchronize()
                snaps[t + 1] = snapshot_agent(agent)
        elapsed = perf_counter() - t0
        print(
            f"  [Layer 2 {arm}/{label}] {total_steps} steps in {elapsed:.1f}s "
            f"({total_steps / elapsed:.1f} upd/s), nonfinite={nonfinite_steps}",
            flush=True,
        )
        del runner, agent
        gc.collect()
        torch.cuda.empty_cache()
        return {"snaps": snaps, "loss_curve": loss_curve, "nonfinite_steps": nonfinite_steps, "seconds": elapsed}

    # Legacy baseline: exact eager FP32 kernels (fused_phys=False, compile_update=False) captured into CUDA Graph
    # (note: CUDA Graph replays exact identical eager kernels with 0.0 difference vs uncaptured eager!)
    ref = run_variant("legacy_eager_fp32", prec="highest", fused_phys=False, compile_update=False, capture=True)
    fast_fp32 = run_variant("fast_fp32_highest", prec="highest", fused_phys=True, compile_update=True, capture=True)
    fast_tf32 = run_variant("fast_tf32_high", prec="high", fused_phys=True, compile_update=True, capture=True)

    out = {"arm": arm, "total_steps": total_steps, "legacy_seconds": ref["seconds"], "variants": {}}
    for label, got in (("fast_fp32_highest", fast_fp32), ("fast_tf32_high", fast_tf32)):
        horizons = {}
        for h in (100, total_steps):
            lc_diff = np.abs(got["loss_curve"][:h] - ref["loss_curve"][:h])
            lc_ref = np.maximum(np.abs(ref["loss_curve"][:h]), 1e-8)
            horizons[str(h)] = {
                "params": error_stats(got["snaps"][h]["model"], ref["snaps"][h]["model"]),
                "optim": error_stats(got["snaps"][h]["optim"], ref["snaps"][h]["optim"]),
                "pi_optim": error_stats(got["snaps"][h]["pi_optim"], ref["snaps"][h]["pi_optim"]),
                "running_scale": error_stats(got["snaps"][h]["scale"], ref["snaps"][h]["scale"]),
                "loss_curve_total_max_abs": float(lc_diff[:, 0].max()),
                "loss_curve_total_mean_abs": float(lc_diff[:, 0].mean()),
                "loss_curve_total_max_rel": float((lc_diff[:, 0] / lc_ref[:, 0]).max()),
                "loss_curve_pi_max_abs": float(lc_diff[:, 1].max()),
                "loss_curve_pi_mean_abs": float(lc_diff[:, 1].mean()),
                "loss_curve_pi_max_rel": float((lc_diff[:, 1] / lc_ref[:, 1]).max()),
                "nonfinite_steps": int(got["nonfinite_steps"]),
            }
            print(
                f"  [Layer 2 {arm}/{label} @{h}] param_max_abs={horizons[str(h)]['params']['max_abs']:.3e} "
                f"param_rel_l2={horizons[str(h)]['params']['rel_l2']:.3e} "
                f"loss_max_abs={horizons[str(h)]['loss_curve_total_max_abs']:.3e} "
                f"pi_loss_max_abs={horizons[str(h)]['loss_curve_pi_max_abs']:.3e}",
                flush=True,
            )
        out["variants"][label] = {
            "seconds": got["seconds"],
            "nonfinite_steps": int(got["nonfinite_steps"]),
            "horizons": horizons,
        }
    del r_gpu
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("replay", "planner", "layer1", "layer2", "all"), default="all")
    p.add_argument("--arms", nargs="+", default=["A", "B", "C"])
    args = p.parse_args()

    ensure_cache_env()
    configure_device()
    load_or_init_state()
    saved_init = torch.load(INITIAL, map_location="cpu", weights_only=False)

    out_path = PHASE_A_DIR / "equivalence_layers12.json"
    data = read_json(out_path) if out_path.exists() else {"gpu_start": gpu_snapshot()}

    if args.part in ("replay", "all") and "gpu_replay_audit" not in data:
        print("=== Running Optimization #1 GPUReplay Audit (capacity=1,000,000) ===", flush=True)
        cfg, _ = fast_learner.configuration()
        cfg.horizon = 5
        data["gpu_replay_audit"] = gpu_replay.compare_cpu_vs_gpu_replay_sampling(cfg, INITIAL, count=16)
        atomic_write_json(out_path, data)
        print("GPUReplay audit saved:", data["gpu_replay_audit"]["vram_audit"]["total_gib"], "GiB", flush=True)

    if args.part in ("planner", "all") and "online_planner_equivalence" not in data:
        print("=== Running Online Collector FastOnlinePlanner Equivalence ===", flush=True)
        data["online_planner_equivalence"] = verify_online_planner(saved_init)
        atomic_write_json(out_path, data)
        print("Online planner equivalence saved.", flush=True)

    if args.part in ("layer1", "all"):
        data.setdefault("layer1", {})
        for arm in args.arms:
            if arm not in data["layer1"]:
                data["layer1"][arm] = verify_layer1_single_step(saved_init, arm)
                atomic_write_json(out_path, data)
        if all(a in data["layer1"] for a in ("A", "B", "C")):
            l1_pass = all(data["layer1"][a]["variants"]["fast_fp32_highest"]["passes_1e5_gate"] for a in ("A", "B", "C"))
            update_state(lambda s: s["phase_a"].update(fp32_single_step=bool(l1_pass)))
            print(f"Layer 1 FP32 overall pass = {l1_pass}", flush=True)

    if args.part in ("layer2", "all"):
        data.setdefault("layer2", {})
        for arm in args.arms:
            if arm not in data["layer2"]:
                data["layer2"][arm] = verify_layer2_multi_step(saved_init, arm, total_steps=1000)
                atomic_write_json(out_path, data)
        if all(a in data["layer2"] for a in ("A", "B", "C")):
            # Layer 2 pass check: zero NaN/Inf and tight bounded drift across 100 and 1000 steps
            l2_100_pass = all(
                data["layer2"][a]["variants"]["fast_fp32_highest"]["horizons"]["100"]["nonfinite_steps"] == 0
                and data["layer2"][a]["variants"]["fast_fp32_highest"]["horizons"]["100"]["params"]["nonfinite"] == 0
                and data["layer2"][a]["variants"]["fast_fp32_highest"]["horizons"]["100"]["params"]["rel_l2"] < 1e-3
                for a in ("A", "B", "C")
            )
            l2_1000_pass = all(
                data["layer2"][a]["variants"]["fast_fp32_highest"]["horizons"]["1000"]["nonfinite_steps"] == 0
                and data["layer2"][a]["variants"]["fast_fp32_highest"]["horizons"]["1000"]["params"]["nonfinite"] == 0
                and data["layer2"][a]["variants"]["fast_fp32_highest"]["horizons"]["1000"]["params"]["rel_l2"] < 1e-2
                for a in ("A", "B", "C")
            )
            update_state(lambda s: s["phase_a"].update(
                fp32_100_step=bool(l2_100_pass),
                fp32_1000_step=bool(l2_1000_pass),
            ))
            print(f"Layer 2 FP32 pass: 100-step={l2_100_pass}, 1000-step={l2_1000_pass}", flush=True)

    data["gpu_end"] = gpu_snapshot()
    atomic_write_json(out_path, data)


if __name__ == "__main__":
    main()
