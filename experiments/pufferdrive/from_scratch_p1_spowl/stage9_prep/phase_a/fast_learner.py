"""Optimizations #2 & #3: Compiled Critic/Encoder/Actor updates + CapturedUpdate + Compiled Online Planner.

Supports all three arms (A: same-source structured SPOWL without P1 physical training gradients,
B: P1 Detached, C: P1 BPTT), FP32 ('highest') default and TF32 ('high') benchmark comparison.
Strictly zero changes to algorithm math; built on verified-safe two_hot05.
"""
import copy
import gc
from time import perf_counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch._inductor.config as inductor_config

from common_prep import add_stage8_sys_path, ensure_cache_env

ensure_cache_env()
add_stage8_sys_path()

from common import math
from common_v2 import FROZEN_MASTER, assets
from learner05 import Learner, configuration, layout_for_loading, safe_ensemble_ce
from learner_v2 import LearnerV2, settings, cut_config
from objective05 import absorb
from objective_v2 import ObjectiveV2, check_bounds, install_policy, sat
from runtime import StrictCapture, actor_weight, pack, seed_master_rng
from spowl_agent import StructuredSPOWL, lagrangian
from spowl_planning import SafePlanning, action_gate, bootstrap_ci, eligible_elites
from check03 import Planner


def set_matmul_precision(precision: str):
    if precision not in ("highest", "high"):
        raise ValueError(f"Unsupported precision: {precision}")
    torch.set_float32_matmul_precision(precision)
    # Also ensure cuBLAS TF32 flags stay strictly aligned with requested precision
    allow_tf32 = (precision == "high")
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32


def configure_inductor_for_equivalence():
    """Keep ATen CUDA RNG exact while fusing all deterministic tensor ops into Triton kernels."""
    inductor_config.fallback_random = True
    torch._dynamo.config.cache_size_limit = 64


def pure_pi(model, z):
    """Exact pure-tensor equivalent of WorldModel.pi + install_policy (0 side effects, compile-safe)."""
    mean_raw, log_std = model._pi(z).chunk(2, dim=-1)
    log_std = math.log_std(log_std, model.log_std_min, model.log_std_dif)
    eps = torch.randn_like(mean_raw)
    log_prob = math.gaussian_logprob(eps, log_std)
    size = eps.shape[-1]
    scaled_log_prob = log_prob * size
    u_raw = mean_raw + eps * log_std.exp()
    mean, action, log_prob = math.squash(mean_raw, u_raw, log_prob)
    entropy_scale = scaled_log_prob / (log_prob + 1e-8)
    info = {
        "mean": mean,
        "log_std": log_std,
        "entropy": -log_prob,
        "scaled_entropy": -log_prob * entropy_scale,
        "mu_raw": mean_raw,
        "u_raw": u_raw,
    }
    return action, info


def pure_pi_det_head(model, z):
    """Deterministic prefix of pi (before RNG) for exact RNG isolation."""
    mean_raw, log_std = model._pi(z).chunk(2, dim=-1)
    log_std = math.log_std(log_std, model.log_std_min, model.log_std_dif)
    return mean_raw, log_std


def pure_pi_tail(mean_raw, log_std, eps):
    """Deterministic suffix of pi (after RNG)."""
    log_prob = math.gaussian_logprob(eps, log_std)
    size = eps.shape[-1]
    scaled_log_prob = log_prob * size
    u_raw = mean_raw + eps * log_std.exp()
    mean, action, log_prob = math.squash(mean_raw, u_raw, log_prob)
    entropy_scale = scaled_log_prob / (log_prob + 1e-8)
    return action, mean, log_std, -log_prob, -log_prob * entropy_scale, u_raw


class Stage9LearnerV2(LearnerV2):
    """Unified V2 learner supporting arms A, B, and C, with optional torch.compile fusion.

    - Arm A: same-source Structured SPOWL initialized from FROZEN_MASTER with v2 log_std bounds
      (-5.0, -0.5), without P1 physical training gradients (latent rollout actor update).
    - Arm B: P1 Detached (ObjectiveV2 rollout_v2 with detached=True).
    - Arm C: P1 BPTT (ObjectiveV2 rollout_v2 with detached=False).
    """

    def __init__(self, cfg, layout, safety, arm, coef, *, fused_phys=True, compile_update=False):
        # When compile_update=True, _c_bc_step compiles the physical step directly, so skip redundant fused_step compile.
        super().__init__(cfg, layout, safety, arm, coef, fused=(fused_phys and not compile_update))
        self.compile_update = bool(compile_update)
        self._compiled_ready = False
        if self.compile_update:
            configure_inductor_for_equivalence()
            self._build_compiled_subgraphs()

    def _build_compiled_subgraphs(self):
        opts = {"triton.cudagraphs": False}
        model = self.model
        cfg = self.cfg
        safe = self.safe
        discount = self.discount
        cost_discount = self.cost_discount

        # --- 1. Target computation (no_grad, eval mode) ---
        # Split around RNG calls (randn_like, randperm) so RNG stream order is 100% ATen-exact!
        def _target_encode_and_pi_head(obs_next):
            next_z = model.encode(obs_next, None)
            mean_raw, log_std = pure_pi_det_head(model, next_z)
            return next_z, mean_raw, log_std

        def _target_values(next_z, mean_raw, log_std, eps, qidx, reward, terminated, cost):
            future_action, *_ = pure_pi_tail(mean_raw, log_std, eps)
            q_all = model.Q(next_z, future_action, None, return_type="all", target=True)
            q_min = math.two_hot_inv(q_all[qidx], cfg).min(0).values
            y = reward + discount * (1.0 - terminated) * q_min
            c_logits = model.target_cost_values(torch.cat((next_z, future_action), -1))
            c_val = math.two_hot_inv(c_logits, cfg).mean(0)
            yc = cost + cost_discount * (1.0 - terminated) * c_val
            return y, yc

        self._c_target_head = torch.compile(_target_encode_and_pi_head, options=opts, dynamic=False)
        self._c_target_vals = torch.compile(_target_values, options=opts, dynamic=False)

        # --- 2. Critic / Encoder / Dynamics / Cost forward + loss (train mode, AOTAutograd fuses fwd+bwd!) ---
        # Note: model._Qs has dropout=0.01 in train mode; fallback_random=True ensures identical dropout mask.
        def _critic_forward_loss(obs0, action, reward, terminated, valid, cost, next_z, y, yc):
            z = model.encode(obs0, None)
            rollout = [z]
            for a in action.unbind(0):
                z = model.next(z, a, None)
                rollout.append(z)
            zs = torch.stack(rollout)
            rho = cfg.rho ** torch.arange(cfg.horizon, device=obs0.device)
            mask = valid.squeeze(-1)
            denom = mask.sum(-1).clamp_min(1)

            def weighted(l):
                per_step = torch.where(mask, l, 0.0).sum(-1) / denom
                return (rho * per_step).mean()

            consistency = weighted((zs[1:] - next_z).square().mean(-1))
            rew = weighted(safe_ensemble_ce(model.reward(zs[:-1], action, None), reward, cfg))
            value = weighted(safe_ensemble_ce(model.Q(zs[:-1], action, None, return_type="all"), y, cfg).mean(0))
            term_pred = model.termination(zs[1:], None, unnormalized=True)
            termination = (
                torch.where(valid, F.binary_cross_entropy_with_logits(term_pred, terminated, reduction="none"), 0.0).sum()
                / valid.sum().clamp_min(1)
            )
            instant_logits = model.cost_heads(torch.cat((zs[:-1], action), -1))
            instant = safe_ensemble_ce(instant_logits, cost, cfg).mean(0)
            cost_loss = weighted(
                instant * torch.where(cost.squeeze(-1) > safe["minimal_cost"], safe["cost_imb_weight"], 1.0)
            )
            cost_value = weighted(safe_ensemble_ce(model.cost_values(torch.cat((zs[:-1], action), -1)), yc, cfg).mean(0))
            total_loss = (
                cfg.consistency_coef * consistency
                + cfg.reward_coef * rew
                + cfg.value_coef * value
                + cfg.termination_coef * termination
                + safe["cost_coef"] * cost_loss
                + safe["cvalue_coef"] * cost_value
            )
            pred_cost = math.two_hot_inv(instant_logits.detach(), cfg).mean()
            term_probs = term_pred[-1].sigmoid()
            return (
                total_loss, zs, consistency, rew, value, termination,
                cost_loss, cost_value, pred_cost, term_probs,
            )

        self._c_critic_loss = torch.compile(_critic_forward_loss, options=opts, dynamic=False)

        # --- 3. Actor forward + loss ---
        if not self.physical:
            # Arm A: latent-rollout SPOWL Actor update (exact StructuredSPOWL.update_pi)
            # CRITICAL RNG ORDER:
            #   1. pi() draws eps = randn_like(mean_raw)
            #   2. _detach_Qs(zs, action) runs in train() mode -> consumes dropout RNG
            #   3. randperm(num_q)[:2] runs AFTER _detach_Qs dropout!
            def _actor_a_pi_head(zs):
                return pure_pi_det_head(model, zs)

            def _actor_a_q_all_and_cost(zs, mean_raw, log_std, eps):
                action, _, _, entropy, scaled_entropy, _ = pure_pi_tail(mean_raw, log_std, eps)
                q_all = model.Q(zs, action, None, return_type="all", detach=True)
                cv_mod = model.cost_values
                x_flat = torch.cat((zs.flatten(0, 1), action.flatten(0, 1)), -1)
                c_logits = torch.vmap(cv_mod._call, (0, None), randomness="different")(cv_mod.params.data, x_flat)
                cost = math.two_hot_inv(c_logits, cfg).mean(0).mean()
                return q_all, cost, entropy, scaled_entropy

            def _actor_a_decode_q(q_all, qidx):
                return math.two_hot_inv(q_all[qidx], cfg).sum(0) / 2.0

            def _actor_a_loss(qs, cost, scaled_entropy, scale_val):
                rho = cfg.rho ** torch.arange(len(qs), device=qs.device)
                base = (-(cfg.entropy_coef * scaled_entropy + qs / scale_val).mean((1, 2)) * rho).mean()
                g = cost - model.cost_limit
                psi, lam, mu = lagrangian(
                    g, model.lagrange_multiplier, model.penalty_multiplier,
                    safe["lagrange_max"], safe["penalty_rate"],
                )
                return base + psi, base, psi, g, lam, mu

            self._c_actor_a_head = torch.compile(_actor_a_pi_head, options=opts, dynamic=False)
            self._c_actor_a_qall_cost = torch.compile(_actor_a_q_all_and_cost, options=opts, dynamic=False)
            self._c_actor_a_decode_q = torch.compile(_actor_a_decode_q, options=opts, dynamic=False)
            self._c_actor_a_loss = torch.compile(_actor_a_loss, options=opts, dynamic=False)
        else:
            # Arm B (detached) & Arm C (BPTT): compile per-step & terminal blocks (fast ~8s compile,
            # zero unroll explosion, 100% fused into 1 CUDA Graph via StrictCapture!).
            horizon = cfg.horizon
            entropy_coef = cfg.entropy_coef
            sat_coef = self.sat_coefficient
            partner_net = self.partner
            phys = self.phys
            enc_mod = model._encoder["state"]
            qs_mod = model._Qs
            ch_mod = model.cost_heads
            cv_mod = model.cost_values
            from graybox import assemble, history_next
            from objective05 import W_GEO

            def _bc_step_compiled(
                x, past, eff, mover, previous, has_prev, alive, can_absorb, eps,
                gr_pow, gc_pow, enc_params, enc_buffers, p1_params, p1_buffers, ch_params,
            ):
                z = torch.func.functional_call(enc_mod, (enc_params, enc_buffers), (x,), strict=True)
                mean_raw, log_std = pure_pi_det_head(model, z)
                a, _, log_std_out, _, scaled_ent, u_raw = pure_pi_tail(mean_raw, log_std, eps)
                entropy = -entropy_coef * scaled_ent.squeeze(-1) / (horizon + 1)
                presat = torch.where(alive, sat(mean_raw), 0.0) / (horizon + 1)

                ego, partner_obs, road = phys.split(x)
                body, yaw, speed, *_ = torch.func.functional_call(
                    partner_net, (p1_params, p1_buffers), (ego, partner_obs, road, past, eff, mover), strict=True
                )
                post, velocity, _ = assemble(phys, x, a, body, yaw, speed)
                next_eff = (phys.split(post)[1][..., 3] > 1e-6).detach()
                next_state = history_next(body, yaw, speed, partner_obs[..., 6])
                hist2 = torch.where(next_eff.unsqueeze(-1), next_state, 0.0)
                reward_step, geo_step = phys.costs(x, post, a, previous, has_prev, velocity)

                za = torch.cat((z, a), -1)
                ch_logits = torch.vmap(ch_mod._call, (0, None), randomness="error")(ch_params, za)
                cost_step = math.two_hot_inv(ch_logits, cfg).mean(0).squeeze(-1)
                row = torch.stack((
                    gr_pow * torch.where(alive, reward_step, 0.0),
                    gc_pow * torch.where(alive, geo_step, 0.0),
                    gc_pow * torch.where(alive, cost_step, 0.0),
                    entropy,
                    presat,
                ))
                alive_next, can_absorb_next = absorb(alive, can_absorb, phys.goal(post))
                return (
                    row, post, hist2, next_eff, alive_next, can_absorb_next,
                    a, mean_raw, u_raw, log_std_out.exp(),
                )

            def _bc_terminal_compiled(
                x, alive, eps, gr_pow, gc_pow, enc_params, enc_buffers, qs_params, cv_params,
            ):
                z = torch.func.functional_call(enc_mod, (enc_params, enc_buffers), (x,), strict=True)
                mean_raw, log_std = pure_pi_det_head(model, z)
                a, _, log_std_out, _, scaled_ent, u_raw = pure_pi_tail(mean_raw, log_std, eps)
                entropy = -entropy_coef * scaled_ent.squeeze(-1) / (horizon + 1)
                presat = torch.where(alive, sat(mean_raw), 0.0) / (horizon + 1)
                za = torch.cat((z, a), -1)
                q_logits = torch.vmap(qs_mod._call, (0, None), randomness="error")(qs_params, za)
                q_val = math.two_hot_inv(q_logits, cfg).mean(0).squeeze(-1)
                cv_logits = torch.vmap(cv_mod._call, (0, None), randomness="error")(cv_params, za)
                cv_val = math.two_hot_inv(cv_logits, cfg).mean(0).squeeze(-1)
                q_term = gr_pow * torch.where(alive, q_val, 0.0)
                c_term = gc_pow * torch.where(alive, cv_val, 0.0)
                row = torch.stack((q_term, torch.zeros_like(q_term), c_term, entropy, presat))
                return row, a, mean_raw, u_raw, log_std_out.exp()

            def _actor_bc_loss_compiled(terms, scale_val, weight):
                means = terms[:, :4].mean(-1)
                q_path, geo_path, cost_path, entropy_path = means.unbind(dim=-1)
                reward_l = torch.cat((-q_path[:-1] / scale_val, (-weight * q_path[-1] / scale_val).reshape(1)))
                geo_l = W_GEO * geo_path / scale_val
                g = cost_path.sum() - model.cost_limit.detach()
                lam_cur = model.lagrange_multiplier.detach()
                mu_cur = model.penalty_multiplier.detach()
                psi, lam, mu = lagrangian(g, lam_cur, mu_cur, safe["lagrange_max"], safe["penalty_rate"])
                fifth = sat_coef * terms[:, 4].mean(-1)
                total = reward_l.sum() + geo_l.sum() + weight * psi + entropy_path.sum() + fifth.sum()
                return total, fifth.sum(), psi, g, lam, mu

            self._c_bc_step = torch.compile(_bc_step_compiled, options=opts, dynamic=False)
            self._c_bc_terminal = torch.compile(_bc_terminal_compiled, options=opts, dynamic=False)
            self._c_actor_bc_loss = torch.compile(_actor_bc_loss_compiled, options=opts, dynamic=False)
            self._gr_pows = [torch.tensor(discount ** t, device=self.device, dtype=torch.float32) for t in range(horizon + 1)]
            self._gc_pows = [torch.tensor(cost_discount ** t, device=self.device, dtype=torch.float32) for t in range(horizon + 1)]
            self._p1_params = {k: v.detach() for k, v in partner_net.named_parameters()}
            self._p1_buffers = {k: v.detach() for k, v in partner_net.named_buffers()}

        self._compiled_ready = True

    def update_pi(self, zs, task):
        if not self.compile_update:
            if not self.physical:
                return StructuredSPOWL.update_pi(self, zs, task)
            return super().update_pi(zs, task)

        if not self.physical:
            # Arm A compiled Actor update (model is in train() mode here, matching StructuredSPOWL._update)
            mean_raw, log_std = self._c_actor_a_head(zs)
            eps = torch.randn_like(mean_raw)
            q_all, cost, entropy, scaled_entropy = self._c_actor_a_qall_cost(zs, mean_raw, log_std, eps)
            qidx = torch.randperm(self.cfg.num_q, device=zs.device)[:2]
            qs = self._c_actor_a_decode_q(q_all, qidx)
            self.scale.update(qs[0])
            loss, base, psi, g, lam, mu = self._c_actor_a_loss(qs, cost, scaled_entropy, self.scale.value)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(self.model._pi.parameters(), self.cfg.grad_clip_norm)
            self.pi_optim.step()
            self.pi_optim.zero_grad(set_to_none=True)
            with torch.no_grad():
                self.model.lagrange_multiplier.copy_(lam)
                self.model.penalty_multiplier.copy_(mu)
                self.model.actor_update_count.add_(1)
            return dict(
                pi_loss=loss, pi_unconstrained_loss=base, pi_grad_norm=grad, pi_entropy=entropy,
                pi_scaled_entropy=scaled_entropy, pi_scale=self.scale.value, psi=psi,
                augmented_lagrangian_loss=psi, constraint_violation=g, policy_predicted_cost=cost,
                lagrange_multiplier=self.model.lagrange_multiplier.clone(),
                penalty_multiplier=self.model.penalty_multiplier.clone(),
                actor_update_count=self.model.actor_update_count.float(),
            )

        # Arm B / C compiled physical Actor update (per-step compiled + CUDA Graph captured)
        enc_mod = self.model._encoder["state"]
        enc_mod.eval()
        self.model._Qs.eval()
        self.model.cost_heads.eval()
        self.model.cost_values.eval()
        self.partner.eval()

        x0, hist0, has0, prev0, has_prev0, first0 = self.history_payload
        past, eff, mover = self.partner.initial(x0, hist0, has0, torch.zeros_like(has0))
        alive = torch.ones_like(first0)
        can_absorb = first0
        x = x0
        previous = prev0
        has_prev = has_prev0
        b = x0.shape[0]
        detached_flag = (self.arm == "B")

        enc_params = {k: v.detach() for k, v in enc_mod.named_parameters()}
        enc_buffers = {k: v.detach() for k, v in enc_mod.named_buffers()}
        qs_params = self.model._Qs.params.data
        ch_params = self.model.cost_heads.params.data
        cv_params = self.model.cost_values.params.data

        rows = []
        actions_l = []
        means_l = []
        preacts_l = []
        stds_l = []
        masks_l = []
        ones_prev = torch.ones_like(has_prev0)

        for t in range(self.cfg.horizon):
            eps_t = torch.randn((b, self.cfg.action_dim), device=x0.device, dtype=x0.dtype)
            masks_l.append(alive)
            (
                row, post, hist2, next_eff, alive_next, can_absorb_next,
                a_t, mu_t, u_t, std_t,
            ) = self._c_bc_step(
                x, past, eff, mover, previous, has_prev, alive, can_absorb, eps_t,
                self._gr_pows[t], self._gc_pows[t],
                enc_params, enc_buffers, self._p1_params, self._p1_buffers, ch_params,
            )
            rows.append(row)
            actions_l.append(a_t)
            means_l.append(mu_t)
            preacts_l.append(u_t)
            stds_l.append(std_t)
            alive, can_absorb = alive_next, can_absorb_next
            if detached_flag:
                x, past, previous = post.detach(), hist2.detach(), a_t.detach()
            else:
                x, past, previous = post, hist2, a_t
            eff = next_eff
            has_prev = ones_prev

        eps_h = torch.randn((b, self.cfg.action_dim), device=x0.device, dtype=x0.dtype)
        masks_l.append(alive)
        row_h, a_h, mu_h, u_h, std_h = self._c_bc_terminal(
            x, alive, eps_h, self._gr_pows[self.cfg.horizon], self._gc_pows[self.cfg.horizon],
            enc_params, enc_buffers, qs_params, cv_params,
        )
        rows.append(row_h)
        actions_l.append(a_h)
        means_l.append(mu_h)
        preacts_l.append(u_h)
        stds_l.append(std_h)
        terms = torch.stack(rows)
        tr_act = torch.stack(actions_l).detach()
        tr_mu = torch.stack(means_l).detach()
        tr_u = torch.stack(preacts_l).detach()
        tr_std = torch.stack(stds_l).detach()
        tr_alive = torch.stack(masks_l).detach()
        weight = self.terminal_weight
        returns = terms[:-1, 0].sum(0) + weight * terms[-1, 0]
        with torch.no_grad():
            self.scale.update(returns.detach().unsqueeze(-1))
        scale_val = self.scale.value.detach().clone().squeeze()
        total, presat_sum, psi, violation, lam, mu = self._c_actor_bc_loss(terms, scale_val, weight)
        params = tuple(self.model._pi.parameters())
        for p, g in zip(params, torch.autograd.grad(total, params), strict=True):
            p.grad = g
        grad = nn.utils.clip_grad_norm_(params, self.cfg.grad_clip_norm)
        self.pi_optim.step()
        self.pi_optim.zero_grad(set_to_none=True)
        with torch.no_grad():
            lam_cur = self.model.lagrange_multiplier.detach()
            mu_cur = self.model.penalty_multiplier.detach()
            self.model.lagrange_multiplier.copy_(torch.where(weight > 0, lam, lam_cur))
            self.model.penalty_multiplier.copy_(torch.where(weight > 0, mu, mu_cur))
            self.model.actor_update_count.add_(1)
            self.last_sample = {
                "actions": tr_act, "mu": tr_mu, "u": tr_u, "std": tr_std, "alive": tr_alive,
            }
        return dict(
            pi_loss=total, pi_grad_norm=grad, pi_scale=self.scale.value,
            phi_AL=weight * psi, loss_presat=presat_sum, w_term=weight,
            constraint_violation=violation, window_cost=terms[:-1, 2].sum(0).mean(),
            tail_cost=terms[-1, 2].mean(),
            frac_psi_active=((weight > 0) & (lam_cur + mu_cur * violation > 0)).float(),
            lagrange_multiplier=self.model.lagrange_multiplier,
            penalty_multiplier=self.model.penalty_multiplier,
        )

    def _update(self, obs, action, reward, packed, task=None):
        if not self.compile_update:
            return super()._update(obs, action, reward, packed, task)

        terminated, truncated, cost = packed.split(1, dim=-1)
        done = terminated.bool() | truncated.bool()
        valid = torch.cat((torch.ones_like(done[:1]), ~done[:-1]), 0)
        with torch.no_grad():
            next_z, mean_raw, log_std = self._c_target_head(obs[1:])
            eps = torch.randn_like(mean_raw)
            qidx = torch.randperm(self.cfg.num_q, device=obs.device)[:2]
            y, yc = self._c_target_vals(next_z, mean_raw, log_std, eps, qidx, reward, terminated, cost)

        self.model.train()
        (
            loss, zs, consistency, rew, value, termination,
            cost_loss, cost_value, pred_cost, term_probs,
        ) = self._c_critic_loss(obs[0], action, reward, terminated, valid, cost, next_z, y, yc)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
        self.optim.step()
        self.optim.zero_grad(set_to_none=True)

        pi = self.update_pi(zs.detach(), task)
        self.model.soft_update_target_Q()
        self.soft_update_cost()
        self.model.eval()
        stats = dict(
            consistency_loss=consistency, reward_loss=rew, value_loss=value, termination_loss=termination,
            cost_loss=cost_loss, cost_value_loss=cost_value, total_loss=loss, grad_norm=grad,
            actual_cost=cost.mean(), cvalue_target=yc.mean(), predicted_cost=pred_cost,
            **math.termination_statistics(term_probs, terminated[-1]), **pi,
        )
        return {k: v.detach().mean() for k, v in stats.items()}


def make_stage9_v2(arm: str, *, fused_phys: bool = True, compile_update: bool = False, capacity=None):
    assert arm in ("A", "B", "C")
    d = settings()
    master = torch.load(FROZEN_MASTER, map_location="cpu", weights_only=False, mmap=True)
    cfg, safety = configuration()
    cfg.horizon = 5
    cfg.compile = False
    cfg.log_std_min = -5.0
    cfg.log_std_max = -0.5
    if capacity is not None:
        cfg.buffer_size = capacity
    assert (cfg.seed, cfg.drive_envs, cfg.batch_size, cfg.seed_steps) == (1, 16, 256, 1000)
    agent = Stage9LearnerV2(
        cfg, layout_for_loading(master["native_layout"]), safety, arm, d["lambda_sat"],
        fused_phys=fused_phys, compile_update=compile_update,
    )
    agent.model.load_state_dict(master["model"], strict=True)
    agent.optim.load_state_dict(master["optimizer"])
    agent.pi_optim.load_state_dict(master["pi_optimizer"])
    agent.scale.load_state_dict(master["scale"])
    check_bounds(agent.model)
    assert agent.discount == 0.95 and agent.cost_discount == 0.997
    seed_master_rng(master)
    return agent, master["native_layout"]


class FastOnlinePlanner(Planner):
    """Compiled H=3 implicit online collector Planner._plan_spowl with exact RNG stream parity."""

    def __init__(self, agent, n: int, *, compile_planner: bool = True):
        super().__init__(agent, n)
        self.compile_planner = bool(compile_planner)
        if self.compile_planner:
            configure_inductor_for_equivalence()
            self._build_compiled_plan()

    def _build_compiled_plan(self):
        opts = {"triton.cudagraphs": False}
        model = self.model
        cfg = self.cfg
        discount = self.discount
        cost_discount = self.cost_discount
        hp = self.safe["planning"]

        def _encode_and_pi_head(obs):
            z = model.encode(obs, None)
            mean_raw, log_std = pure_pi_det_head(model, z)
            return z, mean_raw, log_std

        def _init_qa_ca(z, mean_raw, log_std, eps, evaluation_flag):
            init_pol, mean_pol, *_ = pure_pi_tail(mean_raw, log_std, eps)
            policy = mean_pol if evaluation_flag else init_pol
            qa = math.two_hot_inv(model.Q(z, policy, None, return_type="all"), cfg).squeeze(-1).T
            ca = math.two_hot_inv(model.cost_values(torch.cat((z, policy), -1)), cfg).squeeze(-1).T
            policy_finite = torch.isfinite(qa).all(1) & torch.isfinite(ca).all(1) & torch.isfinite(z).all(1)
            return policy, qa, ca, policy_finite

        def _prior_step_head(pi_z):
            return pure_pi_det_head(model, pi_z)

        def _prior_step_tail(pi_z, mean_raw, log_std, eps, do_next: bool):
            pi_act, *_ = pure_pi_tail(mean_raw, log_std, eps)
            pi_z_next = model.next(pi_z, pi_act, None) if do_next else pi_z
            return pi_act, pi_z_next

        def _imagine_window(z, actions):
            reward = torch.zeros_like(z[..., :1])
            total_cost = torch.zeros_like(reward)
            local_cost = torch.zeros_like(reward)
            alive = torch.ones_like(reward, dtype=torch.bool)
            valid = torch.isfinite(z).all(-1)
            rd = cd = 1.0
            for a in actions.unbind(0):
                r_logits = model.reward(z, a, None)
                c_logits = model.cost_heads(torch.cat((z, a), -1))
                r = math.two_hot_inv(r_logits, cfg)
                c = math.two_hot_inv(c_logits, cfg)
                z = model.next(z, a, None)
                terminal = model.termination(z, None)
                valid = (
                    valid & torch.isfinite(a).all(-1) & torch.isfinite(z).all(-1)
                    & torch.isfinite(r_logits).all(-1) & torch.isfinite(c_logits).all(-1).all(0)
                    & torch.isfinite(r).all(-1) & torch.isfinite(c).all(0).all(-1)
                    & torch.isfinite(terminal).all(-1)
                )
                reward = reward + rd * torch.where(alive, r, 0.0)
                total_cost = total_cost + cd * torch.where(alive, c.mean(0), 0.0)
                local_cost = local_cost + torch.where(alive, c.amax(0), 0.0)
                alive = alive & (terminal <= 0.5)
                rd *= discount
                cd *= cost_discount
            mean_raw, log_std = pure_pi_det_head(model, z)
            return z, mean_raw, log_std, reward, total_cost, local_cost, alive, valid, rd, cd

        def _imagine_terminal_and_elites(
            z, mean_raw, log_std, eps, qidx, reward, total_cost, local_cost, alive, valid, rd, cd, actions
        ):
            a, *_ = pure_pi_tail(mean_raw, log_std, eps)
            q_logits = model.Q(z, a, None, return_type="all")
            q = math.two_hot_inv(q_logits, cfg)
            realized_q = q[qidx].mean(0)
            c_logits = model.cost_values(torch.cat((z, a), -1))
            c = math.two_hot_inv(c_logits, cfg)
            valid = (
                valid & torch.isfinite(a).all(-1) & torch.isfinite(q).all(0).all(-1)
                & torch.isfinite(c).all(0).all(-1)
                & torch.isfinite(q_logits).all(-1).all(0) & torch.isfinite(c_logits).all(-1).all(0)
            )
            reward_out = (reward + rd * torch.where(alive, realized_q, 0.0)).squeeze(-1)
            total_cost_out = (total_cost + cd * torch.where(alive, c.mean(0), 0.0)).squeeze(-1)
            local_out = local_cost.squeeze(-1)
            valid = valid & torch.isfinite(reward_out) & torch.isfinite(total_cost_out)
            scores, ids, improvements, n_prior = eligible_elites(
                reward_out, total_cost_out, valid, cfg.num_pi_trajs, cfg.num_elites
            )
            alive_e = torch.isfinite(scores)
            best = torch.where(alive_e.any(1, keepdim=True), scores[:, :1], 0.0)
            score = torch.where(alive_e, torch.exp(cfg.temperature * (scores - best)), 0.0)
            normal = score.sum(1, keepdim=True).clamp_min(1e-9)
            score = score / normal
            inds = ids[None, :, :, None].expand(cfg.horizon, -1, -1, cfg.action_dim)
            elite = torch.where(alive_e[None, :, :, None], actions.gather(2, inds), 0.0)
            weight = score[None, :, :, None]
            mean = (weight * elite).sum(2)
            std = (weight * (elite - mean[:, :, None]).square()).sum(2).sqrt().clamp(cfg.min_std, cfg.max_std)
            iter_row = torch.stack((improvements == 0, improvements, n_prior, (~valid).sum(1)), 1).float()
            return score, ids, elite, mean, std, alive_e, n_prior, local_out, iter_row

        def _final_gate(z0, plan, qidx, policy, n_prior, has_elite, qlow, qhigh, clow, chigh, policy_finite, local, ids, selected):
            q = math.two_hot_inv(model.Q(z0, plan, None, return_type="all"), cfg).squeeze(-1)
            qplan = q[qidx].mean(0)
            qplan = torch.where(torch.isfinite(q).all(0), qplan, float("nan"))
            cplan = math.two_hot_inv(model.cost_values(torch.cat((z0, plan), -1)), cfg).mean(0).squeeze(-1)
            action, accepted, failed = action_gate(
                plan, policy, n_prior > 0, has_elite, qplan, cplan, qlow, chigh, policy_finite
            )
            loc = local.gather(1, ids.gather(1, selected[:, None])).squeeze(1)
            extra = torch.stack(
                (qlow, qhigh, clow, chigh, accepted, ~accepted & ~failed, ~accepted & ~failed, failed, loc), 1
            )
            return action, failed, extra

        self._c_enc_pi = torch.compile(_encode_and_pi_head, options=opts, dynamic=False)
        self._c_init_qaca = torch.compile(_init_qa_ca, options=opts, dynamic=False)
        self._c_prior_head = torch.compile(_prior_step_head, options=opts, dynamic=False)
        self._c_prior_tail_next = torch.compile(lambda pz, m, l, e: _prior_step_tail(pz, m, l, e, True), options=opts, dynamic=False)
        self._c_prior_tail_last = torch.compile(lambda pz, m, l, e: _prior_step_tail(pz, m, l, e, False), options=opts, dynamic=False)
        self._c_imagine_win = torch.compile(_imagine_window, options=opts, dynamic=False)
        self._c_imagine_term = torch.compile(_imagine_terminal_and_elites, options=opts, dynamic=False)
        self._c_final_gate = torch.compile(_final_gate, options=opts, dynamic=False)

    @torch.no_grad()
    def _plan_spowl(self, obs, first, previous, evaluation):
        if not self.compile_planner:
            return super()._plan_spowl(obs, first, previous, evaluation)
        cfg = self.cfg
        hp = self.safe["planning"]
        z, mean_raw, log_std = self._c_enc_pi(obs)
        eps0 = torch.randn_like(mean_raw)
        policy, qa, ca, policy_finite = self._c_init_qaca(z, mean_raw, log_std, eps0, bool(evaluation))
        qlow, qhigh = bootstrap_ci(qa, hp["bootstrap_samples"], hp["bootstrap_ci"])
        clow, chigh = bootstrap_ci(ca, hp["bootstrap_samples"], hp["bootstrap_ci"])
        pi_z = z[:, None, :].expand(-1, cfg.num_pi_trajs, -1)
        prior = []
        for step in range(cfg.horizon):
            pm, pl = self._c_prior_head(pi_z)
            pe = torch.randn_like(pm)
            if step < cfg.horizon - 1:
                pi_act, pi_z = self._c_prior_tail_next(pi_z, pm, pl, pe)
            else:
                pi_act, _ = self._c_prior_tail_last(pi_z, pm, pl, pe)
            prior.append(pi_act)
        prior = torch.stack(prior)
        z_exp = z[:, None, :].expand(-1, cfg.num_samples, -1)
        mean = torch.cat((previous[1:], torch.zeros_like(previous[:1])))
        mean = torch.where(first[None, :, None], 0.0, mean)
        std = torch.full_like(mean, cfg.max_std)
        shape = (cfg.horizon, obs.shape[0], cfg.num_samples - cfg.num_pi_trajs, cfg.action_dim)
        iterations = []
        for _ in range(cfg.iterations):
            noise = torch.randn(shape, device=obs.device)
            sample = (mean[:, :, None] + std[:, :, None] * noise).clamp(-1, 1)
            actions = torch.cat((prior, sample), 2)
            z_end, tm, tl, rew, tcost, lcost, alive_m, valid_m, rd, cd = self._c_imagine_win(z_exp, actions)
            te = torch.randn_like(tm)
            qidx = torch.randperm(cfg.num_q, device=obs.device)[:2]
            score, ids, elite, mean, std, alive_e, n_prior, local, iter_row = self._c_imagine_term(
                z_end, tm, tl, te, qidx, rew, tcost, lcost, alive_m, valid_m, rd, cd, actions
            )
            iterations.append(iter_row)
        has_elite = alive_e.any(1)
        selected = math.gumbel_softmax_sample(
            torch.where(has_elite[:, None], score, torch.ones_like(score)), dim=1
        )
        plan = elite[0].gather(1, selected[:, None, None].expand(-1, 1, cfg.action_dim)).squeeze(1)
        if not evaluation:
            plan = plan + std[0] * torch.randn_like(plan)
        plan = plan.clamp(-1, 1)
        qidx_final = torch.randperm(cfg.num_q, device=obs.device)[:2]
        action, failed, extra = self._c_final_gate(
            z, plan, qidx_final, policy, n_prior, has_elite, qlow, qhigh, clow, chigh, policy_finite, local, ids, selected
        )
        return action, mean, torch.cat((torch.stack(iterations).mean(0), extra), dim=1), failed, policy, plan


class FastRollout:
    """Drop-in replacement for runtime.Rollout preserving exact 16-update sequential semantics."""

    def __init__(self, agent, env, collector, replay, planner, *, capture=True, use_batched_indices=True):
        self.agent = agent
        self.env = env
        self.coll = collector
        self.replay = replay
        self.planner = planner
        self.use_batched_indices = bool(use_batched_indices)
        self.update = StrictCapture(agent.update_batch, agent.device) if capture else agent.update_batch
        self.keys = None
        self.last_plan_ms = 0.0
        self.last_env_ms = 0.0
        self.last_update_ms = 0.0

    def warmup_compile_and_capture(self, sample_batch, *, reset_state_after: bool = False):
        """Run warmup passes to trigger Inductor compilation and CUDA Graph capture cleanly."""
        saved = None
        if reset_state_after:
            saved = {
                "model": copy.deepcopy(self.agent.model.state_dict()),
                "optim": copy.deepcopy(self.agent.optim.state_dict()),
                "pi": copy.deepcopy(self.agent.pi_optim.state_dict()),
                "scale": copy.deepcopy(self.agent.scale.state_dict()),
            }
        # Warmup planner (no env step!)
        first = np.ones(self.env.size, dtype=bool)
        self.planner.step_actions(self.env.obs, first, mode="full_spowl", evaluation=False)
        # Warmup update (3 warmups + 1 capture if StrictCapture)
        n_warm = 4 if isinstance(self.update, StrictCapture) else 2
        for _ in range(n_warm):
            self.update(*sample_batch)
        torch.cuda.synchronize()
        if reset_state_after and saved is not None:
            self.agent.model.load_state_dict(saved["model"], strict=True)
            self.agent.optim.load_state_dict(saved["optim"])
            self.agent.pi_optim.load_state_dict(saved["pi"])
            self.agent.scale.load_state_dict(saved["scale"])
            self.planner.plan_mean.zero_()

    def run_tick(self, step, count, episode_log):
        active = np.arange(self.env.size) < count
        first = self.coll.trips.length == 0
        t0 = perf_counter()
        action, warm, _, failed, _ = self.planner.step_actions(
            self.env.obs, first, mode="full_spowl", evaluation=False
        )
        torch.cuda.synchronize()
        t1 = perf_counter()
        if failed[active].any() or not np.isfinite(action[active]).all():
            raise FloatingPointError("Native implicit H=3 SPOWL collector returned a nonfinite action")
        ids = np.flatnonzero(active)
        self.planner.plan_mean[:, ids] = warm[:, ids]
        # 1. Replay write count=16 steps -> freeze Replay snapshot for this tick
        self.coll.append(self.env, action, active, self.replay, episode_log, step + count)
        t2 = perf_counter()
        # 2. Batch pre-generate `count` independent sampling index sets (NOT merging updates!)
        if self.use_batched_indices and hasattr(self.replay, "pregenerate_update_indices"):
            all_indices = self.replay.pregenerate_update_indices(count)
        else:
            all_indices = None
        values = []
        # 3. Execute Update 1 .. Update count strictly sequentially
        for i in range(count):
            if all_indices is not None:
                sample = self.replay.gather_packed_window(all_indices[i])
            else:
                sample = pack(self.replay)
            self.agent.terminal_weight.fill_(actor_weight(step + i + 1))
            metrics = self.update(*sample)
            if self.keys is None:
                self.keys = tuple(metrics.keys())
            values.append(torch.stack([metrics[k].detach() for k in self.keys]))
        block = torch.stack(values).cpu().numpy()
        t3 = perf_counter()
        self.last_plan_ms = (t1 - t0) * 1000.0
        self.last_env_ms = (t2 - t1) * 1000.0
        self.last_update_ms = (t3 - t2) * 1000.0
        if not np.isfinite(block).all():
            raise FloatingPointError(
                f"Nonfinite update telemetry at step {step + count}, "
                f"counts={dict(zip(self.keys, (~np.isfinite(block)).sum(0).tolist()))}"
            )
        return block
