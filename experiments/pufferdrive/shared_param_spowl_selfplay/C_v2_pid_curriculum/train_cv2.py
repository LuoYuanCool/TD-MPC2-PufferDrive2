"""C_v2: Shared-Parameter Full SPOWL Self-Play with Progressive 4-Step Window Curriculum Budget
and EMA-Smoothed Conditional Anti-Windup PID-Lagrangian (engineering adaptation for Off-Policy TD-MPC2).

All outputs live strictly under:
  experiments/pufferdrive/shared_param_spowl_selfplay/C_v2_pid_curriculum/
Zero modifications to vendor/, tdmpc2/, or any existing A / B / C_v1 directories.
"""
import argparse
import gc
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PARENT_ROOT = Path(__file__).resolve().parents[1]
CV2_DIR = Path(__file__).resolve().parent
for p in (str(PARENT_ROOT), str(PARENT_ROOT / "bridge")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_sp import (
    LR_WARMSTART,
    MILESTONE_WORLD_STEPS,
    RESUME_10M,
    TRAIN_SEED,
    TRAIN_WORLD_STEPS,
    WARMUP_WORLD_STEPS,
    add_readonly_sys_paths,
    atomic_torch_save,
    atomic_write_json,
    create_warmstart_spowl_agent,
    enforce_strict_fp32,
    ensure_cache_env,
    gpu_snapshot,
    now_iso,
)
from all_agents_env import AllAgentsDenseBatch
from collector import MultiAgentCollector

ensure_cache_env()
add_readonly_sys_paths()

from common import math
from cost_budget import GAMMA as COST_GAMMA, HORIZON as COST_HORIZON, cost_to_go, event_cost, windows
from offline_common import restore_rng, rng_state
from replay_mix import UpdateBatches
from spowl_agent import CostReplay, ensemble_ce, layout_of
from trainer.pufferdrive import CapturedUpdate, write_jsonl

# Exact PID hyperparameters (Section I.3)
ALPHA_EMA = 0.01
PID_KP = 0.5
PID_KI = 5e-5
PID_KD = 5.0
LAM_MAX = 10.0


def compute_replay_c_emp(replay: CostReplay, gamma: float = COST_GAMMA, horizon: int = COST_HORIZON) -> dict:
    """Replicate native cost_budget.py's exact 4-step window remaining discounted cost-to-go measure.

    Because BatchedReplay.sample_updates draws eligible episodes uniformly and legal 4-step starts
    uniformly inside each episode (with equal weight on all 4 positions in update_pi), the exact
    expectation under CostReplay's sampling measure is the equal-eligible-episode mean of per-episode
    4-step window means (`c_emp_equal_episode`). We also record `c_emp_equal_window` and `c_emp_t0_mean`.
    """
    assert replay.num_eps > 0, "Replay is empty after warmup"
    storage = replay._buffer._storage._storage
    capacity = replay.capacity
    total = replay.total_rows
    first = max(0, total - capacity)
    spans = list(replay.episodes)

    begins, counts = replay.sampling_ranges()
    legal = dict(zip(begins.astype(int).tolist(), counts.astype(int).tolist()))

    events_np = storage["event"].detach().cpu().numpy()
    term_np = storage["terminated"].detach().cpu().numpy()
    trunc_np = storage["truncated"].detach().cpu().numpy()

    ep_window_means = []
    window_sum_total = 0.0
    window_count_total = 0
    t0_vals = []
    truncated_eps = 0
    terminated_eps = 0
    total_events = np.zeros(3, dtype=np.int64)

    for start, length in spans:
        kept = max(start, first)
        idx = np.arange(kept, start + length) % capacity
        ev = events_np[idx]
        tm = term_np[idx]
        tr = trunc_np[idx]
        skip = int(kept == start)
        ev_valid = ev[skip:]
        tm_valid = tm[skip:]
        tr_valid = tr[skip:]
        assert not (tm_valid[:-1].astype(bool) | tr_valid[:-1]).any(), "Internal boundary inside replay trajectory"
        assert bool(tm_valid[-1]) or bool(tr_valid[-1]), "Missing trajectory end flag"
        if bool(tm_valid[-1]):
            terminated_eps += 1
        if bool(tr_valid[-1]):
            truncated_eps += 1
        total_events += np.bincount(ev_valid, minlength=3)

        if kept in legal:
            # Exact cost_budget.py line 101-105:
            # Row r>0 stores incoming action/event; state row t has outgoing cost on row t+1.
            gt = cost_to_go(event_cost(ev[1:]), gamma=gamma)
            w = windows(gt, horizon=horizon)
            expected_n = legal.pop(kept)
            assert len(w) == expected_n, (len(w), expected_n)
            ep_window_means.append(float(w.mean()))
            window_sum_total += float(w.sum())
            window_count_total += int(w.size)
            t0_vals.append(float(gt[0]))

    assert not legal, f"Unmatched legal episodes in sampling_ranges: {len(legal)}"
    assert len(ep_window_means) > 0, "No eligible episodes (len >= horizon+1) in warmup replay"

    c_emp_eq_ep = float(np.mean(ep_window_means))
    c_emp_eq_win = float(window_sum_total / max(window_count_total, 1))
    c_emp_t0 = float(np.mean(t0_vals))
    return {
        "gamma_cost": float(gamma),
        "horizon": int(horizon),
        "replay_episodes_retained": len(spans),
        "eligible_episodes": len(ep_window_means),
        "legal_windows": int(window_count_total // (horizon + 1)),
        "window_state_occurrences": int(window_count_total),
        "terminated_episodes": int(terminated_eps),
        "truncated_episodes": int(truncated_eps),
        "event_counts": {"normal": int(total_events[0]), "collision": int(total_events[1]), "offroad": int(total_events[2])},
        "sampler_weighting": "Equal eligible episodes, equal legal 4-step starts inside each, equal 4 positions (exact match to BatchedReplay.sample_updates & cost_budget.py).",
        "c_emp_equal_episode": c_emp_eq_ep,
        "c_emp_equal_window": c_emp_eq_win,
        "c_emp_t0_episode_mean": c_emp_t0,
        "c_emp_adopted": c_emp_eq_ep,
    }


def scheduled_budget(k: int, total_updates: int, c_emp: float, d_old: float) -> float:
    """Exact budget schedule (Section IV.4): k in 0..T-1, d_0 = c_emp, d_{T-1} = 0.5*c_emp if c_emp > d_old."""
    if c_emp <= d_old:
        return float(c_emp)
    return float(c_emp * (1.0 - 0.5 * float(k) / float(total_updates - 1)))


class PIDLagrangianState:
    """EMA-smoothed conditional anti-windup PID-Lagrangian state (Off-Policy TD-MPC2 engineering adaptation)."""

    def __init__(self, c_emp: float, d_old: float, total_updates: int):
        self.c_emp = float(c_emp)
        self.d_old = float(d_old)
        self.total_updates = int(total_updates)
        self.alpha_ema = float(ALPHA_EMA)
        self.K_P = float(PID_KP)
        self.K_I = float(PID_KI)
        self.K_D = float(PID_KD)
        self.lam_max = float(LAM_MAX)

        # Initial state (Section I.3): ema_cost = c_emp (zero cold-start bias), I = 0.0, lam = 0.0
        self.ema_cost = float(c_emp)
        self.prev_ema_cost = float(c_emp)
        self.I = 0.0
        self.lam_k = 0.0
        self.last_e = 0.0
        self.last_D = 0.0
        self.last_d_k = float(c_emp)
        self.k_updates = 0
        self.anti_windup_hits = 0

    def step(self, cost_batch_val: float, k: int) -> dict:
        """Execute exact Section I.3 + IV.3 dual update on scalar cost_batch.detach().item()."""
        d_k = scheduled_budget(k, self.total_updates, self.c_emp, self.d_old)
        prev_ema = self.ema_cost
        ema = (1.0 - self.alpha_ema) * prev_ema + self.alpha_ema * float(cost_batch_val)
        e = ema - d_k
        D = max(0.0, ema - prev_ema)
        I_cand = float(np.clip(self.I + self.K_I * e, 0.0, self.lam_max))
        lam_raw = self.K_P * e + I_cand + self.K_D * D

        # Conditional anti-windup clamping
        if (lam_raw >= self.lam_max and e > 0.0) or (lam_raw <= 0.0 and e < 0.0):
            # Freeze I and recompute lam_raw with unchanged I
            lam_raw = self.K_P * e + self.I + self.K_D * D
            self.anti_windup_hits += 1
        else:
            self.I = I_cand

        lam_k = float(np.clip(lam_raw, 0.0, self.lam_max))
        self.prev_ema_cost = prev_ema
        self.ema_cost = ema
        self.lam_k = lam_k
        self.last_e = e
        self.last_D = D
        self.last_d_k = d_k
        self.k_updates = k + 1
        return {
            "d_k": d_k,
            "ema_cost": ema,
            "cost_batch": float(cost_batch_val),
            "e": e,
            "I": self.I,
            "D": D,
            "lam_k": lam_k,
        }

    def state_dict(self) -> dict:
        return dict(
            adaptation_label="EMA-smoothed PID-Lagrangian (Off-Policy TD-MPC2 engineering adaptation)",
            c_emp=self.c_emp,
            d_old=self.d_old,
            total_updates=self.total_updates,
            alpha_ema=self.alpha_ema,
            K_P=self.K_P,
            K_I=self.K_I,
            K_D=self.K_D,
            lam_max=self.lam_max,
            ema_cost=self.ema_cost,
            prev_ema_cost=self.prev_ema_cost,
            I=self.I,
            lam_k=self.lam_k,
            last_e=self.last_e,
            last_D=self.last_D,
            last_d_k=self.last_d_k,
            k_updates=self.k_updates,
            anti_windup_hits=self.anti_windup_hits,
        )

    def load_state_dict(self, s: dict):
        for k in (
            "c_emp", "d_old", "total_updates", "alpha_ema", "K_P", "K_I", "K_D", "lam_max",
            "ema_cost", "prev_ema_cost", "I", "lam_k", "last_e", "last_D", "last_d_k",
            "k_updates", "anti_windup_hits",
        ):
            setattr(self, k, s[k])


class CV2PIDLearner:
    """Wraps a warm-started StructuredSPOWL with:
      1. CUDA-Graph captured world-model/critic update (100% original losses & cost_imb_weight=10).
      2. Exact Section IV.3 PID-Lagrangian + Stooke-normalized linear Actor update (preserving Actor safety grad,
         freezing CostValue params, zero mu quadratic term).
      3. Low-overhead every-2000-updates Actor gradient decomposition via torch.autograd.grad.
    """

    def __init__(self, agent, pid: PIDLagrangianState):
        self.agent = agent
        self.pid = pid
        self.pi_params = tuple(p for g in agent.pi_optim.param_groups for p in g["params"])
        # Verify pi_optim parameters are exactly model._pi (StructuredStateEncoder is NOT in pi_optim)
        assert {id(p) for p in self.pi_params} == {id(p) for p in agent.model._pi.parameters()}
        # Capture world-model / critic / cost-critic update in CUDA Graph for high FP32 throughput
        self._wm_update_captured = CapturedUpdate(self._update_world_model_only, agent.device)
        # Pre-allocate GPU scalars for lam_k & d_k to avoid small CPU->GPU alloc churn
        self._lam_buf = torch.zeros((), device=agent.device, dtype=torch.float32)
        self._d_buf = torch.zeros((), device=agent.device, dtype=torch.float32)
        self._rho_pi = agent.cfg.rho ** torch.arange(agent.cfg.horizon + 1, device=agent.device)

    def _update_world_model_only(self, obs, action, reward, packed, task=None):
        """Exact original StructuredSPOWL critic/encoder/dynamics/cost_heads/cost_values update (no Actor yet)."""
        ag = self.agent
        terminated, truncated, cost = packed.split(1, dim=-1)
        done = terminated.bool() | truncated.bool()
        valid = torch.cat((torch.ones_like(done[:1]), ~done[:-1]), 0)
        with torch.no_grad():
            next_z = ag.model.encode(obs[1:], task)
            future_action, _ = ag.model.pi(next_z, task)
            y = reward + ag.discount * (1 - terminated) * ag.model.Q(next_z, future_action, task, return_type="min", target=True)
            yc = cost + ag.cost_discount * (1 - terminated) * ag.cost_values(next_z, future_action, "target_cost_values")

        ag.model.train()
        z = ag.model.encode(obs[0], task)
        rollout = [z]
        for a in action.unbind(0):
            z = ag.model.next(z, a, task)
            rollout.append(z)
        zs = torch.stack(rollout)
        rho = ag.cfg.rho ** torch.arange(ag.cfg.horizon, device=ag.device)
        mask = valid.squeeze(-1)

        def weighted(loss_tensor):
            per_step = torch.where(mask, loss_tensor, 0).sum(-1) / mask.sum(-1).clamp_min(1)
            return (rho * per_step).mean()

        consistency = weighted((zs[1:] - next_z).square().mean(-1))
        rew = weighted(ensemble_ce(ag.model.reward(zs[:-1], action, task), reward, ag.cfg))
        value = weighted(ensemble_ce(ag.model.Q(zs[:-1], action, task, return_type="all"), y, ag.cfg).mean(0))
        term_pred = ag.model.termination(zs[1:], task, unnormalized=True)
        termination = (
            torch.where(valid, F.binary_cross_entropy_with_logits(term_pred, terminated, reduction="none"), 0).sum()
            / valid.sum().clamp_min(1)
        )
        instant_logits = ag.predictions(zs[:-1], action, "cost_heads")
        instant = ensemble_ce(instant_logits, cost, ag.cfg).mean(0)
        cost_loss = weighted(
            instant * torch.where(cost.squeeze(-1) > ag.safe["minimal_cost"], ag.safe["cost_imb_weight"], 1.0)
        )
        cost_value = weighted(ensemble_ce(ag.predictions(zs[:-1], action, "cost_values"), yc, ag.cfg).mean(0))
        loss = (
            ag.cfg.consistency_coef * consistency
            + ag.cfg.reward_coef * rew
            + ag.cfg.value_coef * value
            + ag.cfg.termination_coef * termination
            + ag.safe["cost_coef"] * cost_loss
            + ag.safe["cvalue_coef"] * cost_value
        )
        loss.backward()
        grad = nn.utils.clip_grad_norm_(ag.model.parameters(), ag.cfg.grad_clip_norm)
        ag.optim.step()
        ag.optim.zero_grad(set_to_none=True)
        ag.model.eval()

        stats = dict(
            consistency_loss=consistency.detach(),
            reward_loss=rew.detach(),
            value_loss=value.detach(),
            termination_loss=termination.detach(),
            cost_loss=cost_loss.detach(),
            cost_value_loss=cost_value.detach(),
            total_loss=loss.detach(),
            grad_norm=grad.detach(),
            actual_cost=cost.mean().detach(),
            cvalue_target=yc.mean().detach(),
            predicted_cost=math.two_hot_inv(instant_logits.detach(), ag.cfg).mean(),
            **{k: v.detach().mean() for k, v in math.termination_statistics(term_pred[-1].sigmoid(), terminated[-1]).items()},
        )
        return zs.detach(), stats

    def verify_actor_safety_gradient(self, obs_batch: torch.Tensor) -> dict:
        """One-time startup check (Section IV.1): verify grad(cost_batch, pi_params) != 0 and CostValue params untouched."""
        ag = self.agent
        ag.model.eval()
        with torch.no_grad():
            z = ag.model.encode(obs_batch, None).unsqueeze(0)  # (1, B, 512)
        cv_before = [p.detach().clone() for p in ag.model.cost_values.parameters()]
        ag.model.train()
        action, _ = ag.model.pi(z, None)
        cost_batch = ag.cost_values(z.flatten(0, 1), action.flatten(0, 1), detach=True).mean()
        grads = torch.autograd.grad(cost_batch, self.pi_params, retain_graph=False)
        ag.model.eval()
        g_norm = float(torch.sqrt(sum(g.detach().square().sum() for g in grads)).item())
        cv_after = list(ag.model.cost_values.parameters())
        assert g_norm > 0.0 and np.isfinite(g_norm), f"Actor safety gradient vanished or nonfinite: {g_norm}"
        assert all(torch.equal(a, b.detach()) for a, b in zip(cv_before, cv_after)), "CostValue parameters mutated!"
        assert all(p.grad is None for p in ag.model.cost_values.parameters()), "Unexpected grad on CostValue params!"
        return {"actor_safety_grad_norm_init": g_norm, "cost_values_frozen_verified": True}

    def update(self, batch_tuple, k: int, *, compute_grad_diag: bool = False) -> tuple[dict, dict | None]:
        """Execute 1 exact Section IV.3 update step (WM graph + PID Actor step + EMA targets)."""
        ag = self.agent
        obs, action_b, reward_b, packed, task = batch_tuple

        # 1. World-Model / Critic / Cost-Critic update (captured CUDA Graph)
        torch.compiler.cudagraph_mark_step_begin()
        zs_det, wm_stats = self._wm_update_captured(obs, action_b, reward_b, packed, task)

        # 2. Actor forward & Reward Loss `base` (exact original StructuredSPOWL.update_pi formula)
        ag.model.train()
        act_pi, info = ag.model.pi(zs_det, task)
        qs = ag.model.Q(zs_det, act_pi, task, return_type="avg", detach=True)
        ag.scale.update(qs[0])
        base = (-(ag.cfg.entropy_coef * info["scaled_entropy"] + ag.scale(qs)).mean((1, 2)) * self._rho_pi).mean()

        # 3. Current CostValue mean `cost_batch` (CostValue weights detached via params.data; action grad PRESERVED!)
        cost_batch = ag.cost_values(zs_det.flatten(0, 1), act_pi.flatten(0, 1), detach=True).mean()

        # 4-6. Read scalar cost_batch.detach().item() -> compute d(k) -> update PID state -> get lam_k
        pid_info = self.pid.step(float(cost_batch.detach().item()), k)
        lam_k = pid_info["lam_k"]
        d_k = pid_info["d_k"]

        # Optional low-overhead every-2000-updates gradient decomposition (Section IV.5)
        grad_diag = None
        if compute_grad_diag:
            g_r_list = torch.autograd.grad(base, self.pi_params, retain_graph=True)
            g_c_list = torch.autograd.grad(cost_batch, self.pi_params, retain_graph=True)
            dot = sum((gr.detach().double() * gc.detach().double()).sum() for gr, gc in zip(g_r_list, g_c_list))
            nr2 = sum(gr.detach().double().square().sum() for gr in g_r_list)
            nc2 = sum(gc.detach().double().square().sum() for gc in g_c_list)
            g_r = float(torch.sqrt(nr2).item())
            g_c_raw = float(torch.sqrt(nc2).item())
            g_c_weighted = float(lam_k * g_c_raw)
            rho_g = float(g_c_weighted / (g_r + 1e-8))
            cos_rc = float((dot / (torch.sqrt(nr2 * nc2).clamp_min(1e-16))).item())
            grad_diag = {
                "g_R": g_r,
                "g_C_raw": g_c_raw,
                "g_C_weighted": g_c_weighted,
                "grad_ratio_rho_g": rho_g,
                "cos_gR_gC": cos_rc,
            }

        # 7. Stooke-normalized linear Lagrangian Actor loss (NO mu quadratic term!)
        self._lam_buf.fill_(lam_k)
        self._d_buf.fill_(d_k)
        lam_det = self._lam_buf.detach()
        d_det = self._d_buf.detach()
        loss_actor = (base + lam_det * (cost_batch - d_det)) / (1.0 + lam_det)

        # 8. Actor backward, clip, optimizer step, buffer sync, and Target EMA updates
        loss_actor.backward()
        pi_grad = nn.utils.clip_grad_norm_(self.pi_params, ag.cfg.grad_clip_norm)
        ag.pi_optim.step()
        ag.pi_optim.zero_grad(set_to_none=True)

        with torch.no_grad():
            ag.model.lagrange_multiplier.copy_(lam_det)
            ag.model.actor_update_count.add_(1)
        ag.model.soft_update_target_Q()
        ag.soft_update_cost()
        ag.model.eval()

        stats = {k_name: v for k_name, v in wm_stats.items()}
        stats.update(
            pi_loss=loss_actor.detach(),
            pi_unconstrained_loss=base.detach(),
            pi_grad_norm=pi_grad.detach(),
            pi_entropy=info["entropy"].detach().mean(),
            pi_scaled_entropy=info["scaled_entropy"].detach().mean(),
            pi_scale=ag.scale.value.detach().mean(),
            policy_predicted_cost=cost_batch.detach(),
            actor_update_count=ag.model.actor_update_count.float().detach(),
            **pid_info,
        )
        return stats, grad_diag


@torch.no_grad()
def sample_stochastic_actions(agent, obs_batch: np.ndarray) -> np.ndarray:
    x = torch.as_tensor(obs_batch, device=agent.device, dtype=torch.float32)
    z = agent.model.encode(x, None)
    act, _ = agent.model.pi(z, None)
    return act.clamp(-1.0, 1.0).cpu().numpy()


def run_mid_eval_sequential(step_mark: int, ckpt_path: Path):
    """Pause training and run lightweight isolated subprocess tracking evals sequentially (zero GPU contention)."""
    env_vars = {**os.environ, **ensure_cache_env()}
    eval_root = CV2_DIR / "evaluations" / f"C_v2_{step_mark}"
    for track in ("homo_actor", "target_actor_bg_ppo"):
        out_json = eval_root / f"{track}.json"
        if out_json.is_file():
            print(f"[C_v2 Mid-Eval] Skipping existing {out_json}", flush=True)
            continue
        cmd = [
            sys.executable, "-u", "-X", "faulthandler",
            str(PARENT_ROOT / "evaluate_tracks.py"),
            "--tag", f"C_v2_{step_mark}",
            "--checkpoint", str(ckpt_path),
            "--track", track,
            "--output", str(out_json),
        ]
        print(f"[C_v2 Mid-Eval] Paused training -> running C_v2@{step_mark} {track} ...", flush=True)
        subprocess.run(cmd, env=env_vars, check=True)


def train_cv2(*, run_mid_evals: bool = True):
    complete_path = CV2_DIR / "logs/complete.json"
    if complete_path.is_file():
        print(f"[TRAIN C_v2] Already complete: {complete_path}", flush=True)
        return

    for sub in ("logs", "checkpoints", "configs", "evaluations"):
        (CV2_DIR / sub).mkdir(parents=True, exist_ok=True)

    prec = enforce_strict_fp32(TRAIN_SEED, label="TRAIN_C_v2")

    from common_sp import load_spowl_cfg_and_safety

    cfg_init, _ = load_spowl_cfg_and_safety(lr=LR_WARMSTART, compile_flag=True, seed=TRAIN_SEED)
    env = AllAgentsDenseBatch(
        cfg_init.drive_map_dir,
        cfg_init.drive_envs,
        TRAIN_SEED,
        cfg_init.drive_workers,
        load_ppo_background=False,
        evaluation=False,
    )
    assert env.size == 16
    warmup_vsteps = WARMUP_WORLD_STEPS // env.size      # 625
    train_vsteps = TRAIN_WORLD_STEPS // env.size        # 12,500
    total_vsteps = warmup_vsteps + train_vsteps         # 13,125
    milestone_vsteps = {m // env.size: m for m in MILESTONE_WORLD_STEPS}

    try:
        agent, cfg, safety, warm_meta = create_warmstart_spowl_agent(
            env.envs[0],
            checkpoint_path=RESUME_10M,
            lr=LR_WARMSTART,
            compile_flag=True,
            seed=TRAIN_SEED,
            reset_actor_update_count=True,
        )
        d_old_exact = float(safety["cost_limit"])
        native_layout = layout_of(env.envs[0])
        replay = CostReplay(cfg)
        assert replay.capacity == 1_000_000
        collector = MultiAgentCollector(env, collect_mode="all")

        # Startup safety gradient verification (Section IV.1) using live initial active observations
        mask0 = env.active_mask.astype(bool)
        obs0_t = torch.as_tensor(env.obs_all[mask0], device=agent.device, dtype=torch.float32)

        resume_path = CV2_DIR / "checkpoints/resume.pt"
        train_log = (CV2_DIR / "logs/training.jsonl").open("a+", buffering=1)
        ep_log = (CV2_DIR / "logs/episodes.jsonl").open("a+", buffering=1)
        files = {"training": train_log, "episodes": ep_log}

        vstep = 0
        total_world_steps = 0
        train_world_steps = 0
        total_agent_transitions = 0
        train_agent_transitions = 0
        gradient_updates = 0
        elapsed = 0.0
        eval_seconds = 0.0
        c_emp_stats = None
        pid = None
        learner = None
        last_stats = {}
        last_grad_diag = None
        next_log_upd = 1000
        next_grad_upd = 2000

        if resume_path.is_file():
            saved = torch.load(resume_path, map_location="cpu", weights_only=False, mmap=True)
            assert saved["arm"] == "C_v2"
            agent.load(saved)
            agent.optim.load_state_dict(saved["optimizer"])
            agent.pi_optim.load_state_dict(saved["policy_optimizer"])
            agent.scale.load_state_dict(saved["scale"])
            if saved["episodes"]:
                replay.restore(saved)
            env.restore(saved["simulator"])
            collector.restore(saved["collector"])
            vstep = int(saved["vector_steps"])
            total_world_steps = int(saved["total_world_steps"])
            train_world_steps = int(saved["train_world_steps"])
            total_agent_transitions = int(saved["total_agent_transitions"])
            train_agent_transitions = int(saved["train_agent_transitions"])
            gradient_updates = int(saved["gradient_updates"])
            elapsed = float(saved["elapsed_seconds"])
            eval_seconds = float(saved["evaluation_seconds"])
            c_emp_stats = saved.get("c_emp_stats")
            if saved.get("pid_state") is not None:
                pid = PIDLagrangianState(c_emp_stats["c_emp_adopted"], d_old_exact, TRAIN_WORLD_STEPS)
                pid.load_state_dict(saved["pid_state"])
                learner = CV2PIDLearner(agent, pid)
            next_log_upd = ((gradient_updates // 1000) + 1) * 1000
            next_grad_upd = ((gradient_updates // 2000) + 1) * 2000
            restore_rng(saved["rng"])
            for k_f, f in files.items():
                off = saved["offsets"][k_f]
                if f.tell() < off:
                    raise RuntimeError(f"Missing committed log data for {k_f}")
                f.truncate(off)
                f.seek(0, 2)
            del saved
            print(
                f"[TRAIN C_v2] Resumed at vstep={vstep:,} | train_world={train_world_steps:,} | "
                f"upd={gradient_updates:,} | lam={pid.lam_k if pid else 0.0:.4f}",
                flush=True,
            )

        # Quick safety gradient check before any update if starting fresh
        if learner is None:
            tmp_pid = PIDLagrangianState(d_old_exact, d_old_exact, TRAIN_WORLD_STEPS)
            tmp_learner = CV2PIDLearner(agent, tmp_pid)
            grad_check = tmp_learner.verify_actor_safety_gradient(obs0_t)
            del tmp_learner, tmp_pid
            print(f"[TRAIN C_v2] Actor safety gradient check PASSED: {grad_check}", flush=True)
        else:
            grad_check = {"resumed": True}

        resolved_cfg = {
            "arm": "C_v2",
            "algorithm": "Shared-Parameter Full SPOWL + Progressive 4-Step Window Curriculum Budget + EMA-Smoothed PID-Lagrangian (Off-Policy TD-MPC2 engineering adaptation)",
            "world_step_definition": "1 Vector Step = 16 parallel envs x 1 sim tick = 16 World Steps (identical to C_v1)",
            "precision": prec,
            "warmstart": warm_meta,
            "d_old_exact": d_old_exact,
            "pid_hyperparams": {
                "alpha_ema": ALPHA_EMA, "K_P": PID_KP, "K_I": PID_KI, "K_D": PID_KD, "lam_max": LAM_MAX,
                "stooke_gradient_normalization": True,
                "conditional_anti_windup": True,
                "quadratic_mu_term_removed": True,
            },
            "budget": {
                "num_envs": env.size,
                "warmup_vector_steps": warmup_vsteps,
                "warmup_world_steps": WARMUP_WORLD_STEPS,
                "train_vector_steps": train_vsteps,
                "train_world_steps": TRAIN_WORLD_STEPS,
                "total_vector_steps": total_vsteps,
                "total_world_steps": WARMUP_WORLD_STEPS + TRAIN_WORLD_STEPS,
                "gradient_updates_target": TRAIN_WORLD_STEPS,
                "updates_per_vector_step": env.size,
                "milestones_train_world_steps": list(MILESTONE_WORLD_STEPS),
            },
            "lr": LR_WARMSTART,
            "enc_lr_scale": cfg.enc_lr_scale,
            "replay_capacity": replay.capacity,
            "seed": TRAIN_SEED,
            "native_layout": native_layout,
            "startup_safety_grad_check": grad_check,
            "gpu": torch.cuda.get_device_name(0),
            "spowl_safety": safety,
        }
        atomic_write_json(CV2_DIR / "configs/resolved.json", resolved_cfg)

        pending = {"save": False, "stop": False}

        def handle_sig(sig, _):
            pending["save"] = True
            pending["stop"] |= (sig != signal.SIGUSR1)

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
            signal.signal(sig, handle_sig)

        t_begin = perf_counter() - elapsed

        def milestone_payload():
            return dict(
                checkpoint_kind="model_eval_and_optim_checkpoint",
                arm="C_v2",
                model=agent.model.state_dict(),
                scale=agent.scale.state_dict(),
                pid_state=pid.state_dict() if pid is not None else None,
                c_emp_stats=c_emp_stats,
                optimizer=agent.optim.state_dict(),
                policy_optimizer=agent.pi_optim.state_dict(),
                rng=rng_state(),
                native_layout=native_layout,
                precision=prec,
                world_step_definition=resolved_cfg["world_step_definition"],
                vector_steps=vstep,
                total_world_steps=total_world_steps,
                train_world_steps=train_world_steps,
                total_agent_transitions=total_agent_transitions,
                train_agent_transitions=train_agent_transitions,
                gradient_updates=gradient_updates,
                replay_episodes=replay.num_eps,
                replay_total_rows=replay.total_rows,
                elapsed_seconds=perf_counter() - t_begin,
            )

        def save_full_resume():
            for f in files.values():
                f.flush()
            payload = {
                **milestone_payload(),
                "checkpoint_kind": "full_resumable_checkpoint",
                "evaluation_seconds": eval_seconds,
                "episodes": replay.num_eps,
                "total_replay_rows": replay.total_rows,
                "episode_boundaries": list(replay.episodes),
                "buffer": replay._buffer.state_dict() if replay.num_eps else None,
                "simulator": env.save(),
                "collector": collector.save(),
                "offsets": {k_f: f.tell() for k_f, f in files.items()},
            }
            atomic_torch_save(payload, resume_path)

        enabled = np.ones(env.size, dtype=bool)
        actions_all = np.zeros((env.size, env.cap, 2), dtype=np.float32)
        last_print_t = perf_counter()
        last_print_upd = gradient_updates

        print(
            f"[TRAIN C_v2] Starting: warmup={WARMUP_WORLD_STEPS:,} world steps ({warmup_vsteps} vsteps) + "
            f"train={TRAIN_WORLD_STEPS:,} world steps ({train_vsteps} vsteps, {TRAIN_WORLD_STEPS:,} updates)",
            flush=True,
        )

        try:
            while vstep < total_vsteps:
                in_warmup = (vstep < warmup_vsteps)
                actions_all.fill(0.0)
                mask_bool = env.active_mask.astype(bool)
                obs_batch = env.obs_all[mask_bool]
                act_batch = sample_stochastic_actions(agent, obs_batch)
                actions_all[mask_bool] = act_batch
                step_out = env.step_all_agents(actions_all, enabled)

                vstep += 1
                total_world_steps += env.size
                if not in_warmup:
                    train_world_steps += env.size

                c_info = collector.observe_and_commit(env, actions_all, step_out, replay, ep_log, total_world_steps)
                n_ag = c_info["agent_transitions"]
                total_agent_transitions += n_ag
                if not in_warmup:
                    train_agent_transitions += n_ag

                # Exact end of 10,000 World Steps warmup -> measure c_emp from shared CostReplay & init PID!
                if vstep == warmup_vsteps:
                    c_emp_stats = compute_replay_c_emp(replay)
                    c_emp = c_emp_stats["c_emp_adopted"]
                    d_end = scheduled_budget(TRAIN_WORLD_STEPS - 1, TRAIN_WORLD_STEPS, c_emp, d_old_exact)
                    c_emp_stats["d_old_exact"] = d_old_exact
                    c_emp_stats["d_start"] = scheduled_budget(0, TRAIN_WORLD_STEPS, c_emp, d_old_exact)
                    c_emp_stats["d_end"] = d_end
                    c_emp_stats["curriculum_active"] = bool(c_emp > d_old_exact)
                    atomic_write_json(CV2_DIR / "configs/warmup_c_emp.json", c_emp_stats)

                    pid = PIDLagrangianState(c_emp, d_old_exact, TRAIN_WORLD_STEPS)
                    learner = CV2PIDLearner(agent, pid)
                    with torch.no_grad():
                        agent.model.lagrange_multiplier.zero_()
                    print(
                        f"[C_v2 WARMUP COMPLETE] 10K world steps ({total_agent_transitions:,} agent trans, {replay.num_eps:,} eps) | "
                        f"c_emp(eq_ep)={c_emp:.4f} | c_emp(eq_win)={c_emp_stats['c_emp_equal_window']:.4f} | "
                        f"c_emp(t0)={c_emp_stats['c_emp_t0_episode_mean']:.4f} | d_old={d_old_exact:.6f} | "
                        f"schedule: d(0)={c_emp_stats['d_start']:.4f} -> d(T-1)={d_end:.4f}",
                        flush=True,
                    )
                    last_print_t = perf_counter()
                    last_print_upd = 0
                    continue

                if not in_warmup:
                    assert learner is not None and pid is not None
                    batches = UpdateBatches(replay.sample_updates(env.size), replay)
                    for _ in range(env.size):
                        k_idx = gradient_updates  # 0 .. T-1
                        do_gd = ((k_idx + 1) >= next_grad_upd)
                        stats_u, gd_u = learner.update(batches.sample(), k_idx, compute_grad_diag=do_gd)
                        gradient_updates += 1
                        last_stats = stats_u
                        if gd_u is not None:
                            last_grad_diag = gd_u
                            next_grad_upd += 2000

                        # Telemetry every 1,000 updates (Section II.1)
                        if gradient_updates >= next_log_upd or gradient_updates == TRAIN_WORLD_STEPS:
                            raw = {
                                kk: (float(vv.item()) if isinstance(vv, torch.Tensor) else float(vv))
                                for kk, vv in last_stats.items()
                            }
                            if not np.isfinite(list(raw.values())).all():
                                raise RuntimeError(f"Nonfinite training metrics at upd={gradient_updates}: {raw}")
                            row = dict(
                                phase="train",
                                vector_steps=vstep,
                                total_world_steps=total_world_steps,
                                train_world_steps=train_world_steps,
                                total_agent_transitions=total_agent_transitions,
                                train_agent_transitions=train_agent_transitions,
                                gradient_updates=gradient_updates,
                                replay_episodes=replay.num_eps,
                                replay_total_rows=replay.total_rows,
                                elapsed_seconds=perf_counter() - t_begin,
                                d_t=raw["d_k"],
                                anti_windup_hits=int(pid.anti_windup_hits),
                                **raw,
                            )
                            if last_grad_diag is not None:
                                row["grad_diag"] = dict(last_grad_diag)
                            write_jsonl(train_log, row)
                            next_log_upd += 1000

                    assert gradient_updates == train_world_steps
                    assert int(agent.model.actor_update_count.item()) == gradient_updates

                    now = perf_counter()
                    formal_vstep = vstep - warmup_vsteps
                    at_milestone = formal_vstep in milestone_vsteps
                    if now - last_print_t >= 30.0 or at_milestone:
                        dt = max(now - last_print_t, 1e-6)
                        u_sps = (gradient_updates - last_print_upd) / dt
                        gd_str = (
                            f" | gC/gR={last_grad_diag['grad_ratio_rho_g']:.3f} cos={last_grad_diag['cos_gR_gC']:+.3f}"
                            if last_grad_diag is not None
                            else ""
                        )
                        print(
                            f"[C_v2] upd={gradient_updates:,}/{TRAIN_WORLD_STEPS:,} ({u_sps:.1f} upd/s) | "
                            f"d={pid.last_d_k:.3f} ema={pid.ema_cost:.3f} e={pid.last_e:+.3f} "
                            f"I={pid.I:.4f} D={pid.last_D:.4f} lam={pid.lam_k:.4f}{gd_str} | "
                            f"loss={float(last_stats['total_loss'].item()):.3f}",
                            flush=True,
                        )
                        last_print_t = now
                        last_print_upd = gradient_updates

                    if at_milestone:
                        ms_step = milestone_vsteps[formal_vstep]
                        ckpt_file = CV2_DIR / "checkpoints" / f"step-{ms_step:08d}.pt"
                        atomic_torch_save(milestone_payload(), ckpt_file)
                        if ms_step == TRAIN_WORLD_STEPS:
                            atomic_torch_save(milestone_payload(), CV2_DIR / "checkpoints/final.pt")
                        save_full_resume()
                        print(f"[C_v2] Saved milestone checkpoint {ckpt_file.name}", flush=True)

                        # Pause training synchronously for 50K/100K/150K mid-evals (Section IV.9)
                        if run_mid_evals and ms_step < TRAIN_WORLD_STEPS:
                            torch.cuda.empty_cache()
                            t_ev0 = perf_counter()
                            run_mid_eval_sequential(ms_step, ckpt_file)
                            eval_seconds += perf_counter() - t_ev0
                            last_print_t = perf_counter()
                            last_print_upd = gradient_updates

                    elif pending["save"]:
                        save_full_resume()
                        pending["save"] = False
                        if pending["stop"]:
                            print(f"[C_v2] Cleanly paused via signal at upd={gradient_updates:,}", flush=True)
                            return

            assert vstep == total_vsteps
            assert train_world_steps == TRAIN_WORLD_STEPS == gradient_updates
            assert int(agent.model.actor_update_count.item()) == TRAIN_WORLD_STEPS

            complete_obj = {
                "timestamp": now_iso(),
                "arm": "C_v2",
                "precision": prec,
                "world_step_definition": resolved_cfg["world_step_definition"],
                "c_emp_stats": c_emp_stats,
                "pid_final_state": pid.state_dict(),
                "vector_steps": vstep,
                "warmup_world_steps": WARMUP_WORLD_STEPS,
                "train_world_steps": train_world_steps,
                "total_world_steps": total_world_steps,
                "total_agent_transitions": total_agent_transitions,
                "train_agent_transitions": train_agent_transitions,
                "mean_active_agents_per_env": total_agent_transitions / max(total_world_steps, 1),
                "gradient_updates": gradient_updates,
                "replay_episodes": replay.num_eps,
                "replay_total_rows": replay.total_rows,
                "replay_storage_device": str(replay._storage_device),
                "elapsed_seconds": perf_counter() - t_begin,
                "evaluation_seconds": eval_seconds,
                "train_only_seconds": (perf_counter() - t_begin) - eval_seconds,
                "final_checkpoint": str(CV2_DIR / "checkpoints/final.pt"),
                "final_metrics": {
                    kk: (float(vv.item()) if isinstance(vv, torch.Tensor) else float(vv))
                    for kk, vv in last_stats.items()
                },
                "final_grad_diag": last_grad_diag,
                "gpu_end": gpu_snapshot(),
            }
            atomic_write_json(complete_path, complete_obj)
            if resume_path.is_file():
                resume_path.unlink()
            print(
                f"[TRAIN C_v2 COMPLETE] upd={gradient_updates:,} | train_time={complete_obj['train_only_seconds']/60:.1f} min | "
                f"d_end={pid.last_d_k:.4f} | ema_end={pid.ema_cost:.4f} | lam_end={pid.lam_k:.4f} | I_end={pid.I:.4f}",
                flush=True,
            )
        finally:
            for f in files.values():
                if not f.closed:
                    f.close()
    finally:
        env.close()
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-mid-evals", action="store_true")
    args = p.parse_args()
    train_cv2(run_mid_evals=not args.no_mid_evals)


if __name__ == "__main__":
    main()
