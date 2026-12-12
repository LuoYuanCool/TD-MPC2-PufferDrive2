"""C_v6: C_v4's structured self-play model with a finite episode clock."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import os
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

# The inherited trainer initializes its CUDA cache at import. Honor the job's
# external cache root without changing the settings of any historical run.
import common_sp
if os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
    common_sp.CACHE_DIR = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"])
from C_v4 import model as cv4
from C_v4.model import (EMBED, PHYSICAL, BUDGET_END, SAFETY_START, SAFETY_FULL, SafetyCourse,
                        StructuredSPOWL, base, beta, cost_network, ensemble_ce, init, layers,
                        layout_for_loading, load_spowl_cfg_and_safety, math, policy_actions)

STATIC = EMBED - 1
REWARD_DISCOUNT = .95
COST_DISCOUNT = .997


def time_expired(tau, total_steps):
    # Half a native tick avoids a false extra simulated transition after FP32 subtraction.
    return tau <= 0.5 / total_steps


def tick(tau, total_steps):
    tau_next = (tau - 1. / total_steps).clamp_min(0.)
    return torch.where(time_expired(tau_next, total_steps), 0., tau_next)


class TaskEncoder(nn.Module):
    def __init__(self, physical, native_width):
        super().__init__()
        self.physical = physical
        self.native_width = native_width
        self.behavior = nn.Sequential(nn.Linear(4, EMBED), nn.Mish(), nn.Linear(EMBED, STATIC))
        self.behavior.apply(init.weight_init)
        self.register_buffer("half_range", torch.tensor([.3, .5, .3]))

    def forward(self, observation):
        obs, prefs, tau, b = observation.split((self.native_width, 3, 1, 1), dim=-1)
        condition = torch.cat(((prefs - 1.) / self.half_range, b), dim=-1)
        return torch.cat((self.physical(obs), self.behavior(condition), tau), dim=-1)


class ClockDynamics(nn.Module):
    def __init__(self, physical, total_steps):
        super().__init__()
        self.physical = physical
        self.total_steps = total_steps

    def forward(self, latent_action):
        # Input [z_physical, static, tau, action]. Only z_physical is a learned prediction.
        static = latent_action[..., PHYSICAL:PHYSICAL+STATIC]
        tau = latent_action[..., PHYSICAL+STATIC:PHYSICAL+EMBED]
        return torch.cat((self.physical(latent_action), static, tick(tau, self.total_steps)), dim=-1)


class FiniteHorizonSPOWL(StructuredSPOWL):
    """Use C_v4's planners and acceptance rule. Both scoring paths stop after the last action."""

    def before_deadline(self, z):
        return ~time_expired(z[..., -1:], self.cfg.episode_length)

    @torch.no_grad()
    def _estimate_value(self, z, actions, task):
        alive = self.before_deadline(z)
        value = torch.zeros_like(z[..., -1:])
        discount = 1.
        for a in actions.unbind(0):
            r = math.two_hot_inv(self.model.reward(z, a, task), self.cfg)
            value = value + discount * torch.where(alive, r, 0.)
            z = self.model.next(z, a, task)
            alive = alive & self.before_deadline(z) & (self.model.termination(z, task) <= .5)
            discount *= self.discount
        action, _ = self.model.pi(z, task)
        terminal = self.model.Q(z, action, task, return_type="avg")
        return value + discount * torch.where(alive, terminal, 0.)

    def imagine(self,z,actions):
        cfg = self.cfg
        reward = torch.zeros_like(z[...,:1])
        total_cost = torch.zeros_like(reward)
        local_cost = torch.zeros_like(reward)
        alive = self.before_deadline(z)
        valid = torch.isfinite(z).all(-1)
        rd = cd = 1.
        for a in actions.unbind(0):
            r_logits = self.model.reward(z,a,None)
            c_logits = self.predictions(z,a,"cost_heads")
            r = math.two_hot_inv(r_logits,cfg)
            c = math.two_hot_inv(c_logits,cfg)
            z = self.model.next(z,a,None)
            terminal = self.model.termination(z,None)
            valid = (valid & torch.isfinite(a).all(-1) & torch.isfinite(z).all(-1)
                     & torch.isfinite(r_logits).all(-1) & torch.isfinite(c_logits).all(-1).all(0)
                     & torch.isfinite(r).all(-1) & torch.isfinite(c).all(0).all(-1)
                     & torch.isfinite(terminal).all(-1))
            reward = reward+rd*torch.where(alive,r,0)
            total_cost = total_cost+cd*torch.where(alive,c.mean(0),0)
            local_cost = local_cost+torch.where(alive,c.amax(0),0)
            alive = alive & self.before_deadline(z) & (terminal<=.5)
            rd *= self.discount
            cd *= self.cost_discount
        a,_ = self.model.pi(z,None)
        q_logits = self.model.Q(z,a,None,return_type="all")
        q = math.two_hot_inv(q_logits,cfg)
        # As in the original TD-MPC2 planning path, reward uses two of five
        # Qs. The cost aggregate uses all five (the configured sample size).
        realized_q = q[torch.randperm(cfg.num_q,device=z.device)[:2]].mean(0)
        c_logits = self.predictions(z,a,"cost_values")
        c = math.two_hot_inv(c_logits,cfg)
        valid = (valid & torch.isfinite(a).all(-1) & torch.isfinite(q).all(0).all(-1)
                 & torch.isfinite(c).all(0).all(-1)
                 & torch.isfinite(q_logits).all(-1).all(0) & torch.isfinite(c_logits).all(-1).all(0))
        reward = (reward+rd*torch.where(alive,realized_q,0)).squeeze(-1)
        total_cost = (total_cost+cd*torch.where(alive,c.mean(0),0)).squeeze(-1)
        valid = valid & torch.isfinite(reward)&torch.isfinite(total_cost)
        return reward,total_cost,local_cost.squeeze(-1),valid


def create_agent(driver_or_layout, *, seed=1, compile_flag=True,
                 reward_discount=REWARD_DISCOUNT, cost_discount=COST_DISCOUNT):
    if (reward_discount, cost_discount) != (REWARD_DISCOUNT, COST_DISCOUNT):
        raise ValueError("C_v6 requires gamma_R=0.95 and gamma_C=0.997")
    cfg, safety = load_spowl_cfg_and_safety(lr=3e-4, compile_flag=compile_flag, seed=seed)
    cfg = replace(cfg, task_dim=EMBED, steps=BUDGET_END, work_dir=str(HERE), drive_output=str(HERE),
                  discount_min=reward_discount, discount_max=reward_discount)
    if cfg.multitask or cfg.latent_dim != PHYSICAL or cfg.episode_length != 90 or not cfg.episodic:
        raise ValueError("Expected the native single-task 512-wide episodic model and 90-step clock")
    driver = layout_for_loading(driver_or_layout) if isinstance(driver_or_layout, dict) else driver_or_layout
    native_width = int(driver.single_observation_space.shape[0])
    if native_width != 1121:
        raise ValueError("The physical encoder must receive the native 1121-dimensional layout")
    ag = FiniteHorizonSPOWL(cfg, driver, safety)
    ag.discount = REWARD_DISCOUNT
    assert ag.cost_discount == COST_DISCOUNT
    model = ag.model
    enc = TaskEncoder(model._encoder["state"], native_width).to(ag.device)
    model._encoder["state"] = enc
    ag.optim.param_groups[0]["params"] = list(enc.parameters())
    model._dynamics = ClockDynamics(model._dynamics, cfg.episode_length)
    # Exactly the input widths and initialization used by the two C_v4 ensembles.
    ccfg = replace(cfg, latent_dim=PHYSICAL + EMBED)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(910000 + seed)
        for name in ("cost_heads", "cost_values"):
            net = layers.Ensemble([cost_network(ccfg) for _ in range(safety["num_c"])]).to(ag.device)
            setattr(model, name, net)
    model.target_cost_values = deepcopy(model.cost_values).requires_grad_(False)
    ag.optim.param_groups[-1]["params"] = list(model.cost_heads.parameters()) + list(model.cost_values.parameters())
    model.lagrange_multiplier.zero_()
    model.eval()
    params = [p for opt in (ag.optim, ag.pi_optim) for group in opt.param_groups for p in group["params"]]
    ids = set(map(id, params))
    if len(ids) != len(params) or ids != {id(p) for p in model.parameters() if p.requires_grad and p.device.type != "meta"}:
        raise RuntimeError("Missing or duplicate optimizer parameters in conditioned model")
    return ag, cfg, safety


def valid_actor_states(done_value):
    """(H,B,1) boundaries -> (H+1,B,1) validity. zs[0] always has a legal action."""
    return torch.cat((torch.ones_like(done_value[:1]), done_value.cumsum(0) == 0), 0)


def masked_mean(x, mask, dim=None):
    return torch.where(mask, x, 0.).sum(dim=dim) / mask.sum(dim=dim).clamp_min(1)


def bellman_targets(reward, cost, done_value, reward_q, cost_q, discount, cost_discount):
    return (reward + discount * torch.where(done_value, 0., reward_q),
            cost + cost_discount * torch.where(done_value, 0., cost_q))


class Learner(cv4.CV4Learner):
    """C_v4 PID and losses with matched finite-horizon Critic and H+1 Actor masks."""

    def _update_world_model_only(self, obs, action, reward, packed, task=None):
        ag = self.agent
        reached, _truncated, cost, time_limit = packed.split(1, dim=-1)
        done_value = reached.bool() | time_limit.bool()
        valid = valid_actor_states(done_value)[:-1]
        with torch.no_grad():
            next_z = ag.model.encode(obs[1:], task)
            next_a, _ = ag.model.pi(next_z, task)
            y, yc = bellman_targets(
                reward, cost, done_value, ag.model.Q(next_z, next_a, task, return_type="min", target=True),
                ag.cost_values(next_z, next_a, "target_cost_values"), ag.discount, ag.cost_discount)
        ag.model.train()
        ag.model.target_cost_values.eval()
        z = ag.model.encode(obs[0], task)
        path = [z]
        for a in action.unbind(0):
            z = ag.model.next(z, a, task)
            path.append(z)
        zs = torch.stack(path)
        rho = ag.cfg.rho ** torch.arange(ag.cfg.horizon, device=ag.device)
        mask = valid.squeeze(-1)

        def weighted(err):
            per_step = torch.where(mask, err, 0).sum(-1) / mask.sum(-1).clamp_min(1)
            return (rho * per_step).mean()

        consistency = weighted((zs[1:, ..., :PHYSICAL] - next_z[..., :PHYSICAL]).square().mean(-1))
        rew = weighted(ensemble_ce(ag.model.reward(zs[:-1], action, task), reward, ag.cfg))
        value = weighted(ensemble_ce(ag.model.Q(zs[:-1], action, task, return_type="all"), y, ag.cfg).mean(0))
        term_pred = ag.model.termination(zs[1:], task, unnormalized=True)
        termination = (torch.where(valid, F.binary_cross_entropy_with_logits(term_pred, reached, reduction="none"), 0).sum()
                       / valid.sum().clamp_min(1))
        instant_logits = ag.predictions(zs[:-1], action, "cost_heads")
        instant = ensemble_ce(instant_logits, cost, ag.cfg).mean(0)
        cost_loss = weighted(instant * torch.where(cost.squeeze(-1) > ag.safe["minimal_cost"], ag.safe["cost_imb_weight"], 1.))
        cost_value = weighted(ensemble_ce(ag.predictions(zs[:-1], action, "cost_values"), yc, ag.cfg).mean(0))
        loss = (ag.cfg.consistency_coef * consistency + ag.cfg.reward_coef * rew + ag.cfg.value_coef * value
                + ag.cfg.termination_coef * termination + ag.safe["cost_coef"] * cost_loss
                + ag.safe["cvalue_coef"] * cost_value)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(ag.model.parameters(), ag.cfg.grad_clip_norm)
        ag.optim.step()
        ag.optim.zero_grad(set_to_none=True)
        ag.model.eval()
        stats = dict(consistency_loss=consistency.detach(), reward_loss=rew.detach(), value_loss=value.detach(),
                     termination_loss=termination.detach(), cost_loss=cost_loss.detach(), cost_value_loss=cost_value.detach(),
                     total_loss=loss.detach(), grad_norm=grad.detach(), actual_cost=cost.mean().detach(),
                     cvalue_target=yc.mean().detach(), predicted_cost=math.two_hot_inv(instant_logits.detach(), ag.cfg).mean(),
                     **{k: v.detach().mean() for k, v in math.termination_statistics(term_pred[-1].sigmoid(), reached[-1]).items()})
        return zs.detach(), stats


    def update(self, batch_tuple, k, *, compute_grad_diag=False):
        ag = self.agent
        obs, action_b, reward_b, packed, task = batch_tuple
        torch.compiler.cudagraph_mark_step_begin()
        zs_det, wm_stats = self._wm_update_captured(obs, action_b, reward_b, packed, task)

        # Real labels, not the learned goal probability or the H=3 sampling boundary.
        valid_pi = valid_actor_states(packed[..., :1].bool() | packed[..., 3:4].bool())
        assert valid_pi.shape == zs_det.shape[:-1] + (1,)
        ag.model.train()
        ag.model.target_cost_values.eval()
        act_pi, info = ag.model.pi(zs_det, task)
        qs = ag.model.Q(zs_det, act_pi, task, return_type="avg", detach=True)
        ag.scale.update(qs[0])
        objective = ag.cfg.entropy_coef * info["scaled_entropy"] + ag.scale(qs)
        base = -(masked_mean(objective, valid_pi, (1, 2)) * self._rho_pi).mean()
        cost_pi = ag.cost_values(zs_det.flatten(0, 1), act_pi.flatten(0, 1), detach=True).reshape_as(qs)
        cost_batch = masked_mean(cost_pi, valid_pi)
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
            pi_entropy=masked_mean(info["entropy"].detach(), valid_pi),
            pi_scaled_entropy=masked_mean(info["scaled_entropy"].detach(), valid_pi),
            pi_scale=ag.scale.value.detach().mean(),
            policy_predicted_cost=cost_batch.detach(),
            actor_update_count=ag.model.actor_update_count.float().detach(),
            **pid_info,
        )
        if compute_grad_diag:
            q = qs[0].detach().flatten()
            p05, p50, p95 = torch.quantile(q, q.new_tensor([.05, .50, .95])).unbind()
            stats.update(reward_q_mean=q.mean(), reward_q_p05=p05, reward_q_p50=p50,
                         reward_q_p95=p95, reward_q_p95_minus_p05=p95-p05,
                         valid_pi_fraction=valid_pi.float().mean(),
                         reached_count=packed[..., 0].sum(), true_time_limit_count=packed[..., 3].sum())
        if self.post_update_check is None:
            with torch.random.fork_rng(devices=[ag.device]):
                self.post_update_check = self.verify_actor_safety_gradient(obs[0])
            self.post_update_check["after_optimizer_updates"] = k + 1
        return stats, grad_diag


@torch.no_grad()
def check_model(agent, native_obs):
    """Run on a newly initialized agent, before loading experimental weights."""
    m, cfg = agent.model, agent.cfg
    o = torch.as_tensor(native_obs, dtype=torch.float32, device=agent.device)
    conditions = o.new_tensor([[1.3, .7, .8, 1., 1./3], [1.3, .7, .8, 1., 1.]])
    obs = torch.cat((o[:1].expand(2, -1), conditions), dim=-1)
    z0 = m.encode(obs, None)
    assert z0.shape == (2, PHYSICAL + EMBED)
    assert torch.equal(z0[0, :PHYSICAL], z0[1, :PHYSICAL])
    assert not torch.equal(z0[0, PHYSICAL:-1], z0[1, PHYSICAL:-1])
    assert torch.equal(z0[:, -1], obs[:, -2])
    z = z0
    a = o.new_zeros(2, cfg.action_dim)
    for t in range(cfg.episode_length):
        z = m.next(z, a, None)
        assert torch.equal(z[..., PHYSICAL:-1], z0[..., PHYSICAL:-1])
        expected = (cfg.episode_length - t - 1) / cfg.episode_length
        assert torch.allclose(z[:, -1], torch.full_like(z[:, -1], expected), atol=2e-6, rtol=0.)
    assert (z[:, -1] == 0).all()
    assert torch.equal(m.Q(z,a,None,return_type="all"), m.Q(z,a,None,return_type="all",target=True))
    assert torch.equal(agent.predictions(z,a,"cost_values"), agent.predictions(z,a,"target_cost_values"))
    previous = a.new_zeros(cfg.horizon,2,cfg.action_dim)
    first = torch.ones(2,device=a.device,dtype=torch.bool)
    planner_outputs = {}
    obs[1, -2] = 1./cfg.episode_length
    for mode, action in (("reward_mppi", agent._plan_batch(obs,first,previous,True)[0]),
                         ("full_spowl", agent._plan_spowl(obs,first,previous,True)[0])):
        if action.shape != a.shape or not torch.isfinite(action).all():
            raise RuntimeError(f"Invalid {mode} on conditioned initial states")
        planner_outputs[mode] = list(action.shape)
    return dict(physical_latent_size=PHYSICAL, static_condition_size=STATIC, analytic_clock_size=1,
                horizon=cfg.horizon, total_steps=cfg.episode_length, final_tau=z[0, -1].item(),
                plans=planner_outputs, targets_equal_at_initialization=True,
                reward_discount=agent.discount, cost_discount=agent.cost_discount)
