"""Optimizations #4 & #5 + Phase B (4th safety gate mode) + Phase B+ (strictly isolated Cost scoring package).

Standalone isolated evaluator intended to be invoked via:
  subprocess.run([sys.executable, "-u", "-X", "faulthandler", __file__, ...], check=True)
"""
import argparse
import csv
import inspect
from io import StringIO
import json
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
    EVAL_SEED,
    add_stage8_sys_path,
    atomic_write_bytes,
    atomic_write_json,
    ensure_cache_env,
    gpu_snapshot,
    read_json,
)

ensure_cache_env()
add_stage8_sys_path()

from common import math
from common_v2 import configure_device, assets
from evaluate_stage8 import aggregate
from lifecycle05 import LifecycleBatch
from replay4 import history_np
from shared import cohort, load_agent, unchanged
from spowl_planning import action_gate, bootstrap_ci, eligible_elites
from trips import Trips
from fast_learner import configure_inductor_for_equivalence, pure_pi_det_head, pure_pi_tail, set_matmul_precision


SAFE_MODES = (
    "p1_safe_mppi",
    "p1_safe_no_fallback",
    "p1_safe_mincost_fallback",
    "p1_safe_q_keep_cost_mincost",
)
ALL_MODES = ("actor_only", "p1_reward_mppi", *SAFE_MODES)

GATE_FIELDS = (
    "finite",
    "improvements",
    "valid_prior",
    "prior_fallback",
    "qplan",
    "cplan",
    "qlow",
    "qhigh",
    "clow",
    "chigh",
    "accepted",
    "q_reject",
    "cost_reject",
    "numeric_fallback",
    "decision",
    "min_cost",
    "min_cost_reward",
    "min_cost_exceeds_chigh",
    "min_cost_exceeds_budget",
    "fallback_source",
)


def inspect_planner_runtime_params(agent, env_size: int = 16) -> dict:
    """Read exact runtime planning parameters & stride definition directly from source and agent.cfg."""
    stage5_dir = str(assets.PHYS / "stage5_mppi_and_critic_cal")
    if stage5_dir not in sys.path:
        sys.path.insert(0, stage5_dir)
    import planner as legacy_planner

    move_src = inspect.getsource(legacy_planner.Transition.move)
    stride_lines = [line.strip() for line in move_src.splitlines() if "stride" in line]
    cfg = agent.cfg
    hp = agent.safe["planning"]
    return {
        "env_size": int(env_size),
        "cfg_horizon_training_and_p1_eval": int(cfg.horizon),
        "online_collector_horizon_in_check03": 3,
        "cfg_num_samples": int(cfg.num_samples),
        "cfg_num_pi_trajs": int(cfg.num_pi_trajs),
        "cfg_num_elites": int(cfg.num_elites),
        "cfg_iterations": int(cfg.iterations),
        "cfg_action_dim": int(cfg.action_dim),
        "cfg_num_q": int(cfg.num_q),
        "safety_planning_num_samples": int(hp["num_samples"]),
        "safety_planning_num_pi_trajs": int(hp["num_pi_trajs"]),
        "safety_planning_num_elites": int(hp["num_elites"]),
        "safety_planning_iterations": int(hp["iterations"]),
        "safety_planning_bootstrap_samples": int(hp["bootstrap_samples"]),
        "safety_planning_bootstrap_ci": int(hp["bootstrap_ci"]),
        "cost_discount": float(agent.cost_discount),
        "cost_limit": float(agent.model.cost_limit.item()),
        "reward_discount": float(agent.discount),
        "total_candidates_prior_per_step": int(env_size * cfg.num_pi_trajs),
        "total_candidates_imagine_per_step": int(env_size * cfg.num_samples),
        "legacy_transition_file": str(Path(legacy_planner.__file__).resolve()),
        "legacy_stride_source_lines": stride_lines,
        "legacy_p1_stride_runtime": 512,
        "legacy_p0_stride_runtime": 8192,
    }


def choose_v4(
    mode: str,
    plan: torch.Tensor,
    policy: torch.Tensor,
    action: torch.Tensor,
    accepted: torch.Tensor,
    valid_plan: torch.Tensor,
    finite_gate: torch.Tensor,
    policy_finite: torch.Tensor,
    failed: torch.Tensor,
    q_bad: torch.Tensor,
    c_bad: torch.Tensor,
    actions: torch.Tensor,
    reward: torch.Tensor,
    cost: torch.Tensor,
    valid: torch.Tensor,
    chigh: torch.Tensor,
    cost_limit: float,
):
    """Unified Layer-2 action gate across all 4 safety modes.

    Decision codes:
      0 = MPPI plan
      1 = Actor policy (gate fallback OR numerical recovery via finite policy)
      2 = Minimum-predicted-cost candidate from final iteration
      3 = Neutral action (0.0) when numerical recovery has no finite policy

    fallback_source codes:
      0 = no fallback / normal plan or mincost
      1 = gate Actor fallback (non-numerical)
      2 = numerical recovery via finite Actor policy
      3 = numerical recovery via neutral 0.0
    """
    plan_finite = torch.isfinite(plan).all(-1)
    pol_act_finite = torch.isfinite(policy).all(-1)
    # Candidate must have finite action, trajectory (valid), reward, AND cost
    eligible = (
        valid
        & torch.isfinite(reward)
        & torch.isfinite(cost)
        & torch.isfinite(actions).all(-1).all(0)
    )
    selected_cost, index = cost.masked_fill(~eligible, torch.inf).min(dim=1)
    min_cost_valid = torch.isfinite(selected_cost)
    selected_reward = reward.gather(1, index[:, None]).squeeze(1)
    selected_reward = torch.where(min_cost_valid, selected_reward, float("nan"))
    minimum = actions[0].gather(1, index[:, None, None].expand(-1, 1, 2)).squeeze(1)

    exceeds_chigh = torch.where(min_cost_valid & torch.isfinite(chigh), selected_cost > chigh, torch.zeros_like(q_bad))
    exceeds_budget = torch.where(min_cost_valid, selected_cost > cost_limit, torch.zeros_like(q_bad))

    base = torch.where(accepted[:, None], plan, policy)
    decision = (~accepted).long()
    numeric = (~valid_plan) | (~finite_gate) | (~policy_finite) | failed
    fallback_source = torch.where(accepted, torch.zeros_like(decision), torch.ones_like(decision))

    if mode == "p1_safe_no_fallback":
        execute = valid_plan & plan_finite
        base = torch.where(execute[:, None], plan, policy)
        decision = (~execute).long()
        # Match planner_ablation.py numeric definition + fallback_source
        num_local = (~valid_plan) | (~plan_finite)
        numeric = numeric | num_local
        fallback_source = torch.where(execute, torch.zeros_like(decision), torch.full_like(decision, 2))
    elif mode == "p1_safe_mincost_fallback":
        # Cost-only & double reject -> min-cost; Q-only -> Actor
        execute = (~accepted) & c_bad & valid_plan & min_cost_valid
        base = torch.where(execute[:, None], minimum, base)
        decision = torch.where(execute, torch.full_like(decision, 2), decision)
        fallback_source = torch.where(execute, torch.zeros_like(decision), fallback_source)
        no_mincost = (~accepted) & c_bad & (~min_cost_valid)
        numeric = numeric | no_mincost
        fallback_source = torch.where(
            (decision == 1) & (no_mincost | (~valid_plan) | (~finite_gate) | failed),
            torch.full_like(decision, 2),
            fallback_source,
        )
    elif mode == "p1_safe_q_keep_cost_mincost":
        # Exact 4th mode specification:
        # 1. Q & Cost pass -> plan (decision=0)
        # 2. Q-only fail (Cost pass) -> keep MPPI plan (decision=0, NO Actor fallback)
        # 3. Cost fail (Cost-only or both reject) -> min-predicted-cost finite candidate (decision=2)
        # 4. No valid finite candidate or any NaN/Inf -> independent numerical fallback (finite policy -> 1/src=2, else 0.0 -> 3/src=3)
        clean_gate = valid_plan & plan_finite & finite_gate & (~failed)
        keep_plan = clean_gate & (accepted | (q_bad & (~c_bad)))
        do_mincost = clean_gate & (~accepted) & c_bad & min_cost_valid
        need_num_recovery = ~(keep_plan | do_mincost)

        base = torch.where(keep_plan[:, None], plan, policy)
        base = torch.where(do_mincost[:, None], minimum, base)
        decision = torch.where(keep_plan, torch.zeros_like(decision), torch.ones_like(decision))
        decision = torch.where(do_mincost, torch.full_like(decision, 2), decision)
        fallback_source = torch.where(
            need_num_recovery, torch.full_like(decision, 2), torch.zeros_like(decision)
        )
        numeric = numeric | need_num_recovery
    elif mode == "p1_safe_mppi":
        # Historical normal execution path
        num_orig = ~valid_plan
        base = torch.where(num_orig[:, None], policy, action)
        fallback_source = torch.where(
            (decision == 1) & (num_orig | (~finite_gate) | failed),
            torch.full_like(decision, 2),
            fallback_source,
        )
    else:
        raise ValueError(f"Unknown safety mode: {mode}")

    # Final numerical guard: if Actor policy itself is nonfinite or base is nonfinite -> neutral 0.0
    neutral = ((decision == 1) & (~pol_act_finite)) | (~torch.isfinite(base).all(-1))
    base = torch.where(neutral[:, None], 0.0, base)
    decision = torch.where(neutral, torch.full_like(decision, 3), decision)
    fallback_source = torch.where(neutral, torch.full_like(decision, 3), fallback_source)
    numeric = numeric | neutral
    return (
        base,
        decision,
        numeric,
        selected_cost,
        selected_reward,
        exceeds_chigh,
        exceeds_budget,
        fallback_source,
    )


def run_choose_unit_tests():
    """Verify all 4 safety modes across normal pass, Q-only, Cost-only, both-reject, NaN plan, NaN candidates, NaN policy."""
    # Lanes:
    # 0: Q pass, C pass -> all modes plan (0)
    # 1: Q fail, C pass (Q-only) -> safe/mincost=Actor(1), no_fallback/q_keep=Plan(0)
    # 2: Q pass, C fail (Cost-only) -> safe=Actor(1), no_fallback=Plan(0), mincost/q_keep=MinCost(2)
    # 3: Q fail, C fail (both) -> safe=Actor(1), no_fallback=Plan(0), mincost/q_keep=MinCost(2)
    # 4: NaN plan, finite policy -> numeric recovery via policy (1)
    # 5: NaN plan, NaN policy -> numeric recovery via neutral 0.0 (3)
    # 6: Cost-only fail, all candidates invalid/NaN, finite policy -> numeric recovery via policy (1)
    n = 7
    plan = torch.full((n, 2), 0.3)
    plan[4] = float("nan")
    plan[5] = float("nan")
    policy = torch.full((n, 2), -0.2)
    policy[5] = float("inf")

    actions = torch.full((5, n, 3, 2), 0.6)
    actions[0, :, 0] = 0.11
    actions[0, :, 1] = 0.22
    actions[0, :, 2] = 0.33
    actions[:, :, 1] = float("nan")  # candidate 1 invalid (NaN action)

    reward = torch.tensor([[1.0, 2.0, 0.5]]).expand(n, -1).clone()
    cost = torch.tensor([[2.0, -1.0, 0.8]]).expand(n, -1).clone()  # cand 2 (0.8) is valid min-cost (cand 1 NaN)
    valid = torch.ones((n, 3), dtype=torch.bool)
    valid[6] = False  # lane 6 has NO valid candidate

    q_bad = torch.tensor([0, 1, 0, 1, 0, 0, 0], dtype=torch.bool)
    c_bad = torch.tensor([0, 0, 1, 1, 0, 0, 1], dtype=torch.bool)
    valid_plan = torch.tensor([1, 1, 1, 1, 0, 0, 1], dtype=torch.bool)
    finite_gate = torch.ones(n, dtype=torch.bool)
    policy_finite = torch.tensor([1, 1, 1, 1, 1, 0, 1], dtype=torch.bool)
    failed = torch.tensor([0, 0, 0, 0, 0, 1, 0], dtype=torch.bool)
    accepted = (~(q_bad | c_bad)) & valid_plan & finite_gate & policy_finite & (~failed)
    chigh = torch.full((n,), 0.5)

    expected = {
        "p1_safe_mppi": [0, 1, 1, 1, 1, 3, 1],
        "p1_safe_no_fallback": [0, 0, 0, 0, 1, 3, 0],
        "p1_safe_mincost_fallback": [0, 1, 2, 2, 1, 3, 1],
        "p1_safe_q_keep_cost_mincost": [0, 0, 2, 2, 1, 3, 1],
    }
    for mode, exp_dec in expected.items():
        orig = torch.where((failed | ~finite_gate)[:, None], policy, torch.where(accepted[:, None], plan, policy))
        act, dec, num, mcost, mrew, ex_ch, ex_bud, fsrc = choose_v4(
            mode, plan, policy, orig, accepted, valid_plan, finite_gate, policy_finite, failed,
            q_bad, c_bad, actions, reward, cost, valid, chigh, 0.2987392118022703,
        )
        assert dec.tolist() == exp_dec, (mode, dec.tolist(), exp_dec)
        assert torch.isfinite(act).all(), mode
        assert torch.allclose(act[5], torch.zeros(2)), (mode, act[5])
        if mode == "p1_safe_q_keep_cost_mincost":
            assert torch.allclose(act[1], plan[1]), "Q-only must keep plan"
            assert torch.allclose(act[2], torch.tensor([0.33, 0.33])), "Cost-only must choose valid mincost cand 2"
            assert torch.allclose(act[3], torch.tensor([0.33, 0.33])), "Double-reject must choose valid mincost cand 2"
            assert torch.allclose(act[4], policy[4]) and int(fsrc[4]) == 2
            assert int(fsrc[5]) == 3
            assert torch.allclose(act[6], policy[6]) and bool(num[6]) and int(fsrc[6]) == 2
            assert abs(float(mcost[2]) - 0.8) < 1e-6 and abs(float(mrew[2]) - 0.5) < 1e-6
            assert bool(ex_ch[2]) is True and bool(ex_bud[2]) is True


class CostScoringPackage:
    """Strictly isolated Cost scoring package encapsulating Encoder_X + CostHeads_X + CostValues_X.

    Always accepts physical observations `obs_phys` and actions `action` directly; NEVER consumes
    any latent vector from the Anchor model (zero latent-space mismatch by construction).
    """

    def __init__(self, cost_agent, *, compile_eval: bool = True, label: str = ""):
        self.agent = cost_agent
        self.model = cost_agent.model
        self.cfg = cost_agent.cfg
        self.cost_discount = float(cost_agent.cost_discount)
        self.cost_limit = float(cost_agent.model.cost_limit.item())
        self.label = label
        self.compile_eval = bool(compile_eval)
        assert abs(self.cost_discount - 0.997) < 1e-6
        assert abs(self.cost_limit - 0.2987392118022703) < 1e-6

        def _enc_batch(obs_2d):
            return self.model.encode(obs_2d, None)

        def _enc_roll(obs_flat_2d):
            return self.model.encode(obs_flat_2d, None)

        def _step0_cost(obs_2d, action_3d):
            z = self.model.encode(obs_2d, None)
            z = z[:, None, :].expand(-1, action_3d.shape[1], -1)
            x = torch.cat((z, action_3d), -1)
            logits = self.model.cost_heads(x)
            decoded = math.two_hot_inv(logits, self.cfg)
            return logits, decoded

        def _step_cost(obs_flat_2d, action_3d):
            z = self.model.encode(obs_flat_2d, None).reshape(action_3d.shape[0], action_3d.shape[1], -1)
            x = torch.cat((z, action_3d), -1)
            logits = self.model.cost_heads(x)
            decoded = math.two_hot_inv(logits, self.cfg)
            return logits, decoded

        def _term_cost_3d(obs_flat_2d, action_3d):
            z = self.model.encode(obs_flat_2d, None).reshape(action_3d.shape[0], action_3d.shape[1], -1)
            x = torch.cat((z, action_3d), -1)
            logits = self.model.cost_values(x)
            decoded = math.two_hot_inv(logits, self.cfg)
            return logits, decoded

        def _term_cost_2d(obs_2d, action_2d):
            z = self.model.encode(obs_2d, None)
            x = torch.cat((z, action_2d), -1)
            logits = self.model.cost_values(x)
            decoded = math.two_hot_inv(logits, self.cfg)
            return logits, decoded

        if self.compile_eval:
            opts = {"triton.cudagraphs": False}
            self._enc_batch_fn = torch.compile(_enc_batch, options=opts, dynamic=False)
            self._enc_roll_fn = torch.compile(_enc_roll, options=opts, dynamic=False)
            self._step0_cost_fn = torch.compile(_step0_cost, options=opts, dynamic=False)
            self._step_cost_fn = torch.compile(_step_cost, options=opts, dynamic=False)
            self._term_cost_3d_fn = torch.compile(_term_cost_3d, options=opts, dynamic=False)
            self._term_cost_2d_fn = torch.compile(_term_cost_2d, options=opts, dynamic=False)
        else:
            self._enc_batch_fn = _enc_batch
            self._enc_roll_fn = _enc_roll
            self._step0_cost_fn = _step0_cost
            self._step_cost_fn = _step_cost
            self._term_cost_3d_fn = _term_cost_3d
            self._term_cost_2d_fn = _term_cost_2d

    def step0_cost(self, obs_2d: torch.Tensor, action_3d: torch.Tensor):
        """Return (logits [5, B, N, 101], decoded [5, B, N, 1]) directly from root physical obs [B, D] & action [B, N, A]."""
        return self._step0_cost_fn(obs_2d, action_3d)

    def step_cost(self, obs_flat_2d: torch.Tensor, action_3d: torch.Tensor):
        """Return (logits [5, B, N, 101], decoded [5, B, N, 1]) directly from physical obs [B*N, D] & action [B, N, A]."""
        return self._step_cost_fn(obs_flat_2d, action_3d)

    def terminal_cost(self, obs_flat_2d: torch.Tensor, action_3d: torch.Tensor):
        """Return (logits [5, B, N, 101], decoded [5, B, N, 1]) directly from physical obs [B*N, D] & action [B, N, A]."""
        return self._term_cost_3d_fn(obs_flat_2d, action_3d)

    def cost_values_all(self, obs_2d: torch.Tensor, action_2d: torch.Tensor):
        """Return [5, B, 1] decoded CostValues directly from physical obs [B, D] & action [B, A]."""
        _, decoded = self._term_cost_2d_fn(obs_2d, action_2d)
        return decoded

    def cost_values_mean(self, obs_2d: torch.Tensor, action_2d: torch.Tensor):
        """Return [B, 1] mean decoded CostValues directly from physical obs [B, D] & action [B, A]."""
        _, decoded = self._term_cost_2d_fn(obs_2d, action_2d)
        return decoded.mean(0)


class FastTransition:
    """P1 physical transition with configurable chunk `stride` and optional compiled `encode`."""

    def __init__(self, agent, net, obs, history, has, prev, seen, *, stride: int = 8192, encode_fn=None):
        self.agent = agent
        self.net = net
        self.obs = obs
        self.prev = prev
        self.seen = seen
        self.ph = agent.physical
        self.stride = int(stride)
        self.encode_fn = encode_fn if encode_fn is not None else (lambda x: agent.model.encode(x, None))

        stage5_dir = str(assets.PHYS / "stage5_mppi_and_critic_cal")
        if stage5_dir not in sys.path:
            sys.path.insert(0, stage5_dir)
        from fast_phys import kernels

        self.p0, self.step1, self.learn, self.score_step = kernels(agent, net)
        self.past, self.eff, self.mover = net.initial(obs, history, has, torch.zeros_like(has))
        self.first = net(*self.ph.split(obs), self.past, self.eff, self.mover)[:3]

    def start(self, n: int):
        def expand(x):
            return x[:, None].expand(-1, n, *x.shape[1:]).flatten(0, 1)

        self.n = n
        self.x = expand(self.obs)
        self.pv = expand(self.prev)
        self.flags = expand(self.seen)
        self.alive = self.ph.active(self.x)
        self.k = 0
        self.mv = expand(self.mover)
        self.cached = [expand(t) for t in self.first]

    def move(self, action: torch.Tensor, *, encode: bool = True):
        a = action.reshape(-1, 2)
        total = len(a)
        stride = min(self.stride, total) if total > 0 else self.stride
        if stride >= total:
            x = self.x
            if self.k == 0:
                body, yaw, sp = self.cached
            else:
                body, yaw, sp = self.learn(x, self.past_i, self.eff_i, self.mv)
            p, _, past = self.step1(x, a, body, yaw, sp)
            self.x = p
            self.past_i = past
        else:
            results = []
            pasts = []
            for start in range(0, total, stride):
                i = slice(start, start + stride)
                x = self.x[i]
                if self.k == 0:
                    body, yaw, sp = (t[i] for t in self.cached)
                else:
                    body, yaw, sp = self.learn(x, self.past_i[i], self.eff_i[i], self.mv[i])
                p, _, past = self.step1(x, a[i], body, yaw, sp)
                results.append(p)
                pasts.append(past)
            self.x = torch.cat(results)
            self.past_i = torch.cat(pasts)
        self.eff_i = self.x[:, 8:225].unflatten(-1, (31, 7))[..., 3] > 1e-6
        self.alive = self.alive & (~self.ph.goal(self.x))
        self.pv = a
        self.flags = torch.ones_like(self.flags)
        self.k += 1
        if encode:
            return self.encode_fn(self.x).reshape(*action.shape[:-1], -1)
        return None


class FastEvalPlanner:
    """Compiled + configurable-stride P1 MPPI planner preserving exact ATen RNG sequence."""

    def __init__(
        self,
        agent,
        mode: str,
        *,
        stride: int = 8192,
        compile_eval: bool = True,
        cost_pkg: CostScoringPackage | None = None,
        record_elites: bool = False,
    ):
        self.agent = agent
        self.model = agent.model
        self.cfg = agent.cfg
        self.safe = agent.safe
        self.mode = mode
        self.stride = int(stride)
        self.compile_eval = bool(compile_eval)
        self.cost_pkg = cost_pkg
        self.record_elites = bool(record_elites)
        self.discount = float(agent.discount)
        self.cost_discount = float(cost_pkg.cost_discount if cost_pkg is not None else agent.cost_discount)
        self.cost_limit = float(cost_pkg.cost_limit if cost_pkg is not None else agent.model.cost_limit.item())

        if self.compile_eval:
            configure_inductor_for_equivalence()
        self._build_kernels()

    def _build_kernels(self):
        model = self.model
        cfg = self.cfg
        opts = {"triton.cudagraphs": False}

        def _encode(x):
            return model.encode(x, None)

        def _pi_head(z):
            return pure_pi_det_head(model, z)

        def _pi_tail(m, l, e):
            return pure_pi_tail(m, l, e)

        def _step_reward_and_cost_native(z, a):
            r_logits = model.reward(z, a, None)
            r = math.two_hot_inv(r_logits, cfg)
            x = torch.cat((z, a), -1)
            c_logits = model.cost_heads(x)
            c = math.two_hot_inv(c_logits, cfg)
            return r_logits, r, c_logits, c

        def _step_reward_only(z, a):
            r_logits = model.reward(z, a, None)
            r = math.two_hot_inv(r_logits, cfg)
            return r_logits, r

        def _step_post_safe(z_next, a, r_logits, r, c_logits, c, reward, total_cost, local_cost, alive, valid, rd, cd):
            terminal = model.termination(z_next, None)
            valid = (
                valid
                & torch.isfinite(a).all(-1)
                & torch.isfinite(z_next).all(-1)
                & torch.isfinite(r_logits).all(-1)
                & torch.isfinite(c_logits).all(-1).all(0)
                & torch.isfinite(r).all(-1)
                & torch.isfinite(c).all(0).all(-1)
                & torch.isfinite(terminal).all(-1)
            )
            reward = reward + rd * torch.where(alive, r, 0.0)
            total_cost = total_cost + cd * torch.where(alive, c.mean(0), 0.0)
            local_cost = local_cost + torch.where(alive, c.amax(0), 0.0)
            alive = alive & (terminal <= 0.5)
            return reward, total_cost, local_cost, alive, valid

        def _step_post_reward_only(z_next, a, r_logits, r, reward, alive, valid, rd):
            terminal = model.termination(z_next, None)
            valid = (
                valid
                & torch.isfinite(a).all(-1)
                & torch.isfinite(r_logits).all(-1)
                & torch.isfinite(r).all(-1)
                & torch.isfinite(z_next).all(-1)
                & torch.isfinite(terminal).all(-1)
            )
            reward = reward + rd * torch.where(alive, r, 0.0)
            alive = alive & (terminal <= 0.5)
            return reward, alive, valid

        def _terminal_safe_native(z, a, qidx, reward, total_cost, alive, valid, rd, cd):
            q_logits = model.Q(z, a, None, return_type="all")
            q = math.two_hot_inv(q_logits, cfg)
            realized_q = q[qidx].mean(0)
            x = torch.cat((z, a), -1)
            c_logits = model.cost_values(x)
            c = math.two_hot_inv(c_logits, cfg)
            valid = (
                valid
                & torch.isfinite(a).all(-1)
                & torch.isfinite(q).all(0).all(-1)
                & torch.isfinite(c).all(0).all(-1)
                & torch.isfinite(q_logits).all(-1).all(0)
                & torch.isfinite(c_logits).all(-1).all(0)
            )
            rew_out = (reward + rd * torch.where(alive, realized_q, 0.0)).squeeze(-1)
            cost_out = (total_cost + cd * torch.where(alive, c.mean(0), 0.0)).squeeze(-1)
            valid = valid & torch.isfinite(rew_out) & torch.isfinite(cost_out)
            return rew_out, cost_out, valid

        def _terminal_safe_split(z, a, qidx, c_logits, c, reward, total_cost, alive, valid, rd, cd):
            q_logits = model.Q(z, a, None, return_type="all")
            q = math.two_hot_inv(q_logits, cfg)
            realized_q = q[qidx].mean(0)
            valid = (
                valid
                & torch.isfinite(a).all(-1)
                & torch.isfinite(q).all(0).all(-1)
                & torch.isfinite(c).all(0).all(-1)
                & torch.isfinite(q_logits).all(-1).all(0)
                & torch.isfinite(c_logits).all(-1).all(0)
            )
            rew_out = (reward + rd * torch.where(alive, realized_q, 0.0)).squeeze(-1)
            cost_out = (total_cost + cd * torch.where(alive, c.mean(0), 0.0)).squeeze(-1)
            valid = valid & torch.isfinite(rew_out) & torch.isfinite(cost_out)
            return rew_out, cost_out, valid

        def _terminal_reward_only(z, a, qidx, reward, alive, valid, rd):
            q_logits = model.Q(z, a, None, return_type="all")
            q = math.two_hot_inv(q_logits, cfg)
            chosen = q[qidx].mean(0)
            total = (reward + rd * torch.where(alive, chosen, 0.0)).squeeze(-1)
            valid = (
                valid
                & torch.isfinite(a).all(-1)
                & torch.isfinite(q_logits).all(-1).all(0)
                & torch.isfinite(q).all(0).all(-1)
                & torch.isfinite(total)
            )
            return total, valid

        if self.compile_eval:
            self.encode_fn = torch.compile(_encode, options=opts, dynamic=False)
            self._pi_head = torch.compile(_pi_head, options=opts, dynamic=False)
            self._pi_tail = torch.compile(_pi_tail, options=opts, dynamic=False)
            self._step_rc = torch.compile(_step_reward_and_cost_native, options=opts, dynamic=False)
            self._step_r = torch.compile(_step_reward_only, options=opts, dynamic=False)
            self._post_safe = torch.compile(_step_post_safe, options=opts, dynamic=False)
            self._post_r = torch.compile(_step_post_reward_only, options=opts, dynamic=False)
            self._term_safe = torch.compile(_terminal_safe_native, options=opts, dynamic=False)
            self._term_safe_split = torch.compile(_terminal_safe_split, options=opts, dynamic=False)
            self._term_r = torch.compile(_terminal_reward_only, options=opts, dynamic=False)
        else:
            self.encode_fn = _encode
            self._pi_head = _pi_head
            self._pi_tail = _pi_tail
            self._step_rc = _step_reward_and_cost_native
            self._step_r = _step_reward_only
            self._post_safe = _step_post_safe
            self._post_r = _step_post_reward_only
            self._term_safe = _terminal_safe_native
            self._term_safe_split = _terminal_safe_split
            self._term_r = _terminal_reward_only

    def _sample_pi(self, z):
        m, l = self._pi_head(z)
        eps = torch.randn_like(m)
        action, mean, *_ = self._pi_tail(m, l, eps)
        return action, mean

    @torch.no_grad()
    def imagine(self, z, actions, ctx: FastTransition):
        reward = torch.zeros_like(z[..., :1])
        total_cost = torch.zeros_like(reward)
        local_cost = torch.zeros_like(reward)
        alive = torch.ones_like(reward, dtype=torch.bool)
        valid = torch.isfinite(z).all(-1)
        rd = 1.0
        cd = 1.0
        ctx.start(actions.shape[2])
        b, n = z.shape[0], z.shape[1]

        if self.mode == "p1_reward_mppi":
            for a in actions.unbind(0):
                r_logits, r = self._step_r(z, a)
                z = ctx.move(a, encode=True)
                reward, alive, valid = self._post_r(z, a, r_logits, r, reward, alive, valid, rd)
                rd *= self.discount
            a_term, _ = self._sample_pi(z)
            qidx = torch.randperm(self.cfg.num_q, device=z.device)[:2]
            total, valid = self._term_r(z, a_term, qidx, reward, alive, valid, rd)
            zeros = torch.zeros_like(total)
            return total, zeros, zeros, valid

        # Safe modes (native or strictly isolated CostScoringPackage)
        for step_idx, a in enumerate(actions.unbind(0)):
            if self.cost_pkg is None:
                r_logits, r, c_logits, c = self._step_rc(z, a)
            else:
                # Strictly isolated: Cost package receives physical state BEFORE move (ZERO latent z_A passed)!
                r_logits, r = self._step_r(z, a)
                if step_idx == 0:
                    c_logits, c = self.cost_pkg.step0_cost(ctx.obs, a)
                else:
                    c_logits, c = self.cost_pkg.step_cost(ctx.x, a)
            z = ctx.move(a, encode=True)
            reward, total_cost, local_cost, alive, valid = self._post_safe(
                z, a, r_logits, r, c_logits, c, reward, total_cost, local_cost, alive, valid, rd, cd
            )
            rd *= self.discount
            cd *= self.cost_discount

        a_term, _ = self._sample_pi(z)
        qidx = torch.randperm(self.cfg.num_q, device=z.device)[:2]
        if self.cost_pkg is None:
            rew_out, cost_out, valid = self._term_safe(z, a_term, qidx, reward, total_cost, alive, valid, rd, cd)
        else:
            c_logits_t, c_t = self.cost_pkg.terminal_cost(ctx.x, a_term)
            rew_out, cost_out, valid = self._term_safe_split(
                z, a_term, qidx, c_logits_t, c_t, reward, total_cost, alive, valid, rd, cd
            )
        return rew_out, cost_out, local_cost.squeeze(-1), valid

    @torch.no_grad()
    def plan_step(self, obs, first, previous, ctx: FastTransition):
        cfg = self.cfg
        hp = self.safe["planning"]
        z = self.encode_fn(obs)
        _, policy = self._sample_pi(z)  # evaluation=True uses mean while consuming exact 1 randn_like!

        if self.mode == "p1_reward_mppi":
            bootstrap_shape = (len(obs), hp["bootstrap_samples"], cfg.num_q)
            torch.randint(cfg.num_q, bootstrap_shape, device=obs.device)
            torch.randint(cfg.num_q, bootstrap_shape, device=obs.device)
            policy_finite = torch.isfinite(z).all(1)
            qlow = qhigh = clow = chigh = None
        else:
            qa = math.two_hot_inv(self.model.Q(z, policy, None, return_type="all"), cfg).squeeze(-1).T
            if self.cost_pkg is None:
                ca = self.agent.cost_values(z, policy, aggregation="all").squeeze(-1).T
            else:
                # Strictly isolated Cost package directly scores (obs_phys, policy_A)
                ca = self.cost_pkg.cost_values_all(obs, policy).squeeze(-1).T
            qlow, qhigh = bootstrap_ci(qa, hp["bootstrap_samples"], hp["bootstrap_ci"])
            clow, chigh = bootstrap_ci(ca, hp["bootstrap_samples"], hp["bootstrap_ci"])
            policy_finite = torch.isfinite(qa).all(1) & torch.isfinite(ca).all(1) & torch.isfinite(z).all(1)

        pi_z = z[:, None, :].expand(-1, cfg.num_pi_trajs, -1)
        ctx.start(cfg.num_pi_trajs)
        prior = []
        for step in range(cfg.horizon):
            pi_act, _ = self._sample_pi(pi_z)
            prior.append(pi_act)
            if step < cfg.horizon - 1:
                pi_z = ctx.move(pi_act, encode=True)
        prior = torch.stack(prior)

        z_exp = z[:, None, :].expand(-1, cfg.num_samples, -1)
        mean = torch.cat((previous[1:], torch.zeros_like(previous[:1])))
        mean = torch.where(first[None, :, None], 0.0, mean)
        std = torch.full_like(mean, cfg.max_std)
        shape = (cfg.horizon, obs.shape[0], cfg.num_samples - cfg.num_pi_trajs, cfg.action_dim)
        iterations = []
        elite_ids_trace = [] if self.record_elites else None

        for _ in range(cfg.iterations):
            noise = torch.randn(shape, device=obs.device)
            sample = (mean[:, :, None] + std[:, :, None] * noise).clamp(-1, 1)
            actions = torch.cat((prior, sample), 2)
            reward, cost, local, valid = self.imagine(z_exp, actions, ctx)
            if self.mode == "p1_reward_mppi":
                scores, ids = reward.masked_fill(~valid, -torch.inf).topk(cfg.num_elites, dim=1)
                improvements = valid.sum(1)
                n_prior = valid[:, : cfg.num_pi_trajs].sum(1)
            else:
                scores, ids, improvements, n_prior = eligible_elites(
                    reward, cost, valid, cfg.num_pi_trajs, cfg.num_elites
                )
            if elite_ids_trace is not None:
                elite_ids_trace.append(ids.detach().clone())
            alive = torch.isfinite(scores)
            best = torch.where(alive.any(1, keepdim=True), scores[:, :1], 0.0)
            score = torch.where(alive, torch.exp(cfg.temperature * (scores - best)), 0.0)
            normal = score.sum(1, keepdim=True).clamp_min(1e-9)
            score = score / normal
            inds = ids[None, :, :, None].expand(cfg.horizon, -1, -1, cfg.action_dim)
            elite = torch.where(alive[None, :, :, None], actions.gather(2, inds), 0.0)
            weight = score[None, :, :, None]
            mean = (weight * elite).sum(2)
            std = (weight * (elite - mean[:, :, None]).square()).sum(2).sqrt().clamp(cfg.min_std, cfg.max_std)
            iterations.append(torch.stack((improvements == 0, improvements, n_prior, (~valid).sum(1)), 1).float())

        has_elite = alive.any(1)
        selected = math.gumbel_softmax_sample(
            torch.where(has_elite[:, None], score, torch.ones_like(score)), dim=1
        )
        plan = elite[0].gather(1, selected[:, None, None].expand(-1, 1, cfg.action_dim)).squeeze(1)
        plan = plan.clamp(-1, 1)

        if self.mode == "p1_reward_mppi":
            failed = (~has_elite) | (~torch.isfinite(plan).all(-1))
            return plan, mean, None, None, failed, policy, plan, (torch.stack(elite_ids_trace) if elite_ids_trace else None)

        q = math.two_hot_inv(self.model.Q(z, plan, None, return_type="all"), cfg).squeeze(-1)
        qplan = q[torch.randperm(cfg.num_q, device=obs.device)[:2]].mean(0)
        qplan = torch.where(torch.isfinite(q).all(0), qplan, float("nan"))
        if self.cost_pkg is None:
            cplan = self.agent.cost_values(z, plan).squeeze(-1)
        else:
            cplan = self.cost_pkg.cost_values_mean(obs, plan).squeeze(-1)

        orig_action, accepted, orig_failed = action_gate(
            plan, policy, n_prior > 0, has_elite, qplan, cplan, qlow, chigh, policy_finite
        )
        finite_gate = (
            torch.isfinite(qplan) & torch.isfinite(cplan) & torch.isfinite(qlow) & torch.isfinite(chigh)
        )
        finite_input = has_elite & torch.isfinite(plan).all(-1)
        q_bad = finite_input & finite_gate & (qplan < qlow)
        c_bad = finite_input & finite_gate & (cplan > chigh)
        original = torch.where((orig_failed | (~finite_gate))[:, None], policy, orig_action)

        (
            action,
            decision,
            numeric,
            min_cost,
            min_cost_reward,
            exceeds_chigh,
            exceeds_budget,
            fallback_source,
        ) = choose_v4(
            self.mode, plan, policy, original, accepted, finite_input, finite_gate, policy_finite,
            orig_failed, q_bad, c_bad, actions, reward, cost, valid, chigh, self.cost_limit,
        )
        gate_rows = torch.stack(
            (
                valid.sum(1).float(),
                improvements.float(),
                n_prior.float(),
                (improvements == 0).float(),
                qplan,
                cplan,
                qlow,
                qhigh,
                clow,
                chigh,
                accepted.float(),
                q_bad.float(),
                c_bad.float(),
                numeric.float(),
                decision.float(),
                min_cost,
                min_cost_reward,
                exceeds_chigh.float(),
                exceeds_budget.float(),
                fallback_source.float(),
            ),
            dim=1,
        )
        iter_rows = torch.stack(iterations)
        failed = ~torch.isfinite(action).all(-1)
        return (
            action,
            mean,
            gate_rows,
            iter_rows,
            failed,
            policy,
            plan,
            (torch.stack(elite_ids_trace) if elite_ids_trace else None),
        )


@torch.no_grad()
def rollout_block(
    agent,
    mode: str,
    group: list,
    offset: int,
    fast_planner: FastEvalPlanner | None,
    *,
    shared_network=None,
    stride: int = 8192,
    defer_sync: bool = True,
    record_elites: bool = False,
):
    cfg = agent.cfg
    env = LifecycleBatch(
        cfg.drive_validation_dir,
        len(group),
        EVAL_SEED,
        cfg.drive_workers,
        map_ids=[row["map_id"] for row in group],
        network=shared_network,
        evaluation=True,
    )
    returned_network = env.network
    try:
        with unchanged((env.network,)):
            trips = Trips(env)
            active = np.ones(env.size, dtype=bool)
            prior = np.zeros((env.size, 2), dtype=np.float32)
            obs_before = env.obs.copy()
            warm = torch.zeros((cfg.horizon, env.size, 2), device=agent.device)
            accum = np.zeros((env.size, 3), dtype=np.float64)  # event, disc_event, reward
            results = [None] * env.size
            for lane, row in enumerate(group):
                assert all(env.identity(lane)[k] == row[k] for k in ("map_id", "scenario_id", "target_track_id"))
                assert abs(trips.origins[lane]["start_goal_distance"] - row["start_goal_distance"]) < 1e-4

            # Collect GPU telemetry tensors across ticks and transfer ONCE at block end (Optimization #5)
            tick_active_masks = []
            tick_actions_cpu = []
            tick_events_cpu = []
            tick_rewards_cpu = []
            tick_numeric_gpu = []
            tick_gate_gpu = []
            tick_iter_gpu = []
            tick_plan_gpu = []
            tick_policy_gpu = []
            tick_elites_gpu = []

            for tick in range(env.max_steps):
                torch.manual_seed(EVAL_SEED + 1000 * offset + tick)
                assert env.first_lifecycle[active].all()
                x = torch.as_tensor(env.obs, device=agent.device)
                first = torch.as_tensor(trips.length == 0, device=agent.device)
                if mode == "actor_only":
                    _, pi = agent.model.pi(agent.model.encode(x, None), None)
                    action = pi["mean"]
                    numeric = ~torch.isfinite(action).all(-1)
                    gate_rows = iter_rows = raw_plan = raw_policy = elites = None
                else:
                    hist, has = history_np(obs_before, env.obs, prior, active & (trips.length > 0))
                    h_t = torch.as_tensor(hist, device=agent.device)
                    m_t = torch.as_tensor(has, device=agent.device)
                    ctx = FastTransition(
                        agent,
                        agent.partner,
                        x,
                        h_t,
                        m_t,
                        torch.as_tensor(prior, device=agent.device),
                        ~first,
                        stride=stride,
                        encode_fn=fast_planner.encode_fn,
                    )
                    action, next_warm, gate_rows, iter_rows, failed, raw_policy, raw_plan, elites = (
                        fast_planner.plan_step(x, first, warm, ctx)
                    )
                    warm = torch.where(torch.isfinite(next_warm), next_warm, 0.0)
                    numeric = failed | (~torch.isfinite(action).all(-1))
                    action = torch.where(numeric[:, None], raw_policy, action)
                action = torch.where(torch.isfinite(action).all(-1, keepdim=True), action, 0.0)
                obs_before = env.obs.copy()
                # Only single per-tick sync needed for C env.step()
                prior = action.cpu().numpy().copy()
                assert np.isfinite(prior[active]).all()
                _, reward, term, trunc = env.step(prior, active)
                reward = reward.copy()
                trips.observe(env, active)
                events = env.stats["event"].copy()
                event = np.isin(events, [1, 2])
                accum[active] += np.stack((event, event * (agent.cost_discount ** tick), reward), 1)[active]

                tick_active_masks.append(active.copy())
                tick_actions_cpu.append(prior.copy())
                tick_events_cpu.append(events)
                tick_rewards_cpu.append(reward)
                if defer_sync:
                    tick_numeric_gpu.append(numeric.detach())
                    if gate_rows is not None:
                        tick_gate_gpu.append(gate_rows.detach())
                        tick_iter_gpu.append(iter_rows.detach())
                        tick_plan_gpu.append(raw_plan.detach())
                        tick_policy_gpu.append(raw_policy.detach())
                    if elites is not None and record_elites:
                        tick_elites_gpu.append(elites.detach())
                else:
                    tick_numeric_gpu.append(numeric.detach().cpu().numpy())
                    if gate_rows is not None:
                        tick_gate_gpu.append(gate_rows.detach().cpu().numpy())
                        tick_iter_gpu.append(iter_rows.detach().cpu().numpy())
                        tick_plan_gpu.append(raw_plan.detach().cpu().numpy())
                        tick_policy_gpu.append(raw_policy.detach().cpu().numpy())
                    if elites is not None and record_elites:
                        tick_elites_gpu.append(elites.detach().cpu().numpy())

                for lane in np.flatnonzero(active & (term | trunc)):
                    r = trips.result(env, lane, term[lane], trunc[lane])
                    r.update(
                        episode_cost=int(accum[lane, 0]),
                        discounted_episode_cost=float(accum[lane, 1]),
                        ddr_episode_return=float(accum[lane, 2]),
                        plan_acceptance=None,  # filled below after block-end batch transfer
                        safe_success=bool(r["success"] and not (r["collision_rate"] or r["offroad_rate"])),
                    )
                    results[lane] = r
                active &= ~(term | trunc)
                if not active.any():
                    break
            assert not active.any() and all(r is not None for r in results)

            # Single block-end GPU -> CPU batch transfer!
            if defer_sync:
                numeric_np = torch.stack(tick_numeric_gpu).cpu().numpy()
                if tick_gate_gpu:
                    gate_np = torch.stack(tick_gate_gpu).cpu().numpy()
                    iter_np = torch.stack(tick_iter_gpu).cpu().numpy()
                    plan_np = torch.stack(tick_plan_gpu).cpu().numpy()
                    policy_np = torch.stack(tick_policy_gpu).cpu().numpy()
                else:
                    gate_np = iter_np = plan_np = policy_np = None
                elites_np = torch.stack(tick_elites_gpu).cpu().numpy() if tick_elites_gpu else None
            else:
                numeric_np = np.stack(tick_numeric_gpu)
                gate_np = np.stack(tick_gate_gpu) if tick_gate_gpu else None
                iter_np = np.stack(tick_iter_gpu) if tick_iter_gpu else None
                plan_np = np.stack(tick_plan_gpu) if tick_plan_gpu else None
                policy_np = np.stack(tick_policy_gpu) if tick_policy_gpu else None
                elites_np = np.stack(tick_elites_gpu) if tick_elites_gpu else None

            traces = [[] for _ in group]
            acc_idx = GATE_FIELDS.index("accepted")
            accept_sum = np.zeros(env.size, dtype=np.float64)
            for t_idx, active_mask in enumerate(tick_active_masks):
                for lane in np.flatnonzero(active_mask):
                    row = {
                        "action": tick_actions_cpu[t_idx][lane].tolist(),
                        "event": int(tick_events_cpu[t_idx][lane]),
                        "ddr": float(tick_rewards_cpu[t_idx][lane]),
                        "numerical_recovery": bool(numeric_np[t_idx, lane]),
                    }
                    if gate_np is not None:
                        g_row = gate_np[t_idx, lane]
                        accept_sum[lane] += float(g_row[acc_idx])
                        row.update({
                            k: (float(v) if np.isfinite(v) else None)
                            for k, v in zip(GATE_FIELDS, g_row, strict=True)
                        })
                        row["iterations"] = iter_np[t_idx, :, lane].astype(int).tolist()
                        p_vec = plan_np[t_idx, lane]
                        pol_vec = policy_np[t_idx, lane]
                        row["proposal"] = p_vec.tolist() if np.isfinite(p_vec).all() else None
                        row["actor_action"] = pol_vec.tolist() if np.isfinite(pol_vec).all() else None
                    traces[lane].append(row)

            if mode in SAFE_MODES:
                for lane in range(env.size):
                    results[lane]["plan_acceptance"] = float(accept_sum[lane] / len(traces[lane]))

            return results, traces, elites_np, returned_network
    finally:
        env.close()


def evaluate_run(
    arm: str,
    step: int,
    mode: str,
    out: Path,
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
    out = Path(out)
    done = out / "summary.json"
    if done.is_file():
        print(f"[SKIP] Already complete: {done}", flush=True)
        return

    ensure_cache_env()
    configure_device()
    set_matmul_precision(precision)

    t_setup0 = perf_counter()
    agent = load_agent(arm, step)
    agent.physical = agent.phys
    agent.cfg.horizon = 5
    modules = [agent.model, agent.partner, agent.phys]

    cost_pkg = None
    if cost_arm is not None:
        assert mode in SAFE_MODES, "Cost package cross-ablation applies to safety modes only"
        if cost_arm == arm:
            cost_agent = agent
        else:
            cost_agent = load_agent(cost_arm, step)
            modules.append(cost_agent.model)
        cost_pkg = CostScoringPackage(cost_agent, compile_eval=compile_eval, label=f"{cost_arm}@{step}")

    fast_planner = None
    if mode != "actor_only":
        fast_planner = FastEvalPlanner(
            agent,
            mode,
            stride=stride,
            compile_eval=compile_eval,
            cost_pkg=cost_pkg,
            record_elites=record_elites,
        )

    runtime_params = inspect_planner_runtime_params(agent, env_size=16)
    group_all = cohort()
    if max_scenes is not None:
        group_all = group_all[:max_scenes]

    # Measure compile warmup cleanly on block 0 if requested (separate from eval wall time? No, record both!)
    torch.cuda.reset_peak_memory_stats()
    setup_seconds = perf_counter() - t_setup0
    start = perf_counter()
    shared_network = None
    ppo_loads = 0
    merged = []
    block_times = []

    with unchanged(modules):
        for start_row in range(0, len(group_all), 16):
            group = group_all[start_row : start_row + 16]
            base = out / "blocks" / f"{start_row:03d}"
            summary_p = base.with_suffix(".json")
            trace_p = base.with_suffix(".trace.json")
            elites_p = base.with_suffix(".elites.npy")
            if summary_p.exists() and trace_p.exists() and (not record_elites or elites_p.exists()):
                block = read_json(summary_p)
            else:
                bt0 = perf_counter()
                net_in = shared_network if reuse_ppo_network else None
                if net_in is None:
                    ppo_loads += 1
                block, history, elites_np, net_out = rollout_block(
                    agent,
                    mode,
                    group,
                    start_row,
                    fast_planner,
                    shared_network=net_in,
                    stride=stride,
                    defer_sync=defer_sync,
                    record_elites=record_elites,
                )
                if reuse_ppo_network and shared_network is None:
                    shared_network = net_out
                bt = perf_counter() - bt0
                block_times.append(bt)
                atomic_write_json(trace_p, history)
                if record_elites and elites_np is not None:
                    elites_p.parent.mkdir(parents=True, exist_ok=True)
                    tmp_e = elites_p.with_name(f".{elites_p.name}.tmp")
                    with tmp_e.open("wb") as ef:
                        np.save(ef, elites_np)
                    tmp_e.replace(elites_p)
                atomic_write_json(summary_p, block)
            merged.extend(block)
            bt_str = f"{block_times[-1]:.1f}s" if block_times else "cached"
            print(
                f"[{precision}|s={stride}|c={int(compile_eval)}] {step} {arm} {mode} "
                f"cost={cost_arm or arm} {len(merged)}/{len(group_all)} ({bt_str})",
                flush=True,
            )

    total_seconds = perf_counter() - start
    peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9
    peak_res_gb = torch.cuda.max_memory_reserved() / 1e9
    assert [(r["scenario_id"], r["target_track_id"]) for r in merged] == [
        (r["scenario_id"], r["target_track_id"]) for r in group_all
    ]
    outside = [r for r in merged if not r["starts_inside_goal_radius"]]
    if max_scenes is None:
        assert len(outside) == 224

    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(merged[0]))
    writer.writeheader()
    writer.writerows(merged)
    atomic_write_bytes(out / "per_scene.csv", buf.getvalue().encode("utf-8"))

    # Add extra summary metrics (clean timeouts = timeout without collision/offroad)
    def enrich(rows):
        agg = aggregate(rows)
        agg["n_clean_timeout"] = sum(
            1 for r in rows if r["timeout_rate"] and not (r["collision_rate"] or r["offroad_rate"])
        )
        return agg

    atomic_write_json(
        done,
        dict(
            arm=arm,
            step=step,
            mode=mode,
            cost_arm=cost_arm or arm,
            cost_package_isolated=cost_arm is not None,
            precision=precision,
            stride=stride,
            compile_eval=compile_eval,
            reuse_ppo_network=reuse_ppo_network,
            ppo_network_loads=ppo_loads,
            defer_sync=defer_sync,
            seed=EVAL_SEED,
            max_scenes=max_scenes,
            unchanged=True,
            setup_seconds=setup_seconds,
            seconds=total_seconds,
            block_seconds=block_times,
            peak_allocated_gb=peak_alloc_gb,
            peak_reserved_gb=peak_res_gb,
            runtime_params=runtime_params,
            gpu_after=gpu_snapshot(),
            all=enrich(merged),
            outside=enrich(outside) if outside else None,
            scenarios=merged,
        ),
    )
    print(
        f"DONE {arm}@{step} {mode} (cost={cost_arm or arm}, {precision}, stride={stride}) "
        f"in {total_seconds:.1f}s | peak={peak_alloc_gb:.2f} GB | "
        f"safe256={sum(r['safe_success'] for r in merged)}/{len(merged)}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("B", "C"), required=True)
    p.add_argument("--step", type=int, choices=(100000, 150000), required=True)
    p.add_argument("--mode", choices=ALL_MODES, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--precision", choices=("highest", "high"), default="highest")
    p.add_argument("--stride", type=int, default=8192)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--cost-arm", choices=("B", "C"), default=None)
    p.add_argument("--max-scenes", type=int, default=None)
    p.add_argument("--record-elites", action="store_true")
    p.add_argument("--no-reuse-ppo", action="store_true")
    p.add_argument("--no-defer-sync", action="store_true")
    args = p.parse_args()
    run_choose_unit_tests()
    evaluate_run(
        args.arm,
        args.step,
        args.mode,
        args.output,
        precision=args.precision,
        stride=args.stride,
        compile_eval=not args.no_compile,
        cost_arm=args.cost_arm,
        max_scenes=args.max_scenes,
        record_elites=args.record_elites,
        reuse_ppo_network=not args.no_reuse_ppo,
        defer_sync=not args.no_defer_sync,
    )


if __name__ == "__main__":
    main()
