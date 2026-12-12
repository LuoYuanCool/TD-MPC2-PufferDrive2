"""Scratch Structured SPOWL with an immutable 32-feature behavior side channel."""
import dataclasses
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE.parent / "C_v2_pid_curriculum"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
import train_cv2 as base
from common_sp import load_spowl_cfg_and_safety
from spowl_agent import StructuredSPOWL, cost_network, ensemble_ce, init, layers, math
from structured_agent import layout_for_loading

EMBED = 32
PHYSICAL = 512
SAFETY_START = 100_000
SAFETY_FULL = 500_000
BUDGET_END = 5_000_000


class BehaviorEncoder(nn.Module):
    def __init__(self, physical, native_width):
        super().__init__()
        self.physical = physical
        self.native_width = native_width
        self.behavior = nn.Sequential(nn.Linear(3, EMBED), nn.Mish(), nn.Linear(EMBED, EMBED))
        self.behavior.apply(init.weight_init)
        self.register_buffer("half_range", torch.tensor([0.3, 0.5, 0.3]))

    def forward(self, observation):
        if observation.shape[-1] != self.native_width + 3:
            raise ValueError("Expected a native observation followed by the vehicle's three preferences")
        obs, condition = observation.split((self.native_width, 3), dim=-1)
        return torch.cat((self.physical(obs), self.behavior((condition - 1.) / self.half_range)), dim=-1)


class StaticConditionDynamics(nn.Module):
    def __init__(self, dynamics):
        super().__init__()
        self.physical = dynamics

    def forward(self, latent_action):
        # The native model concatenates [physical_state, static_condition, action].
        pred = self.physical(latent_action)
        return torch.cat((pred, latent_action[..., PHYSICAL:PHYSICAL + EMBED]), dim=-1)


def create_agent(driver_or_layout, *, seed=1, compile_flag=True):
    cfg, safety = load_spowl_cfg_and_safety(lr=3e-4, compile_flag=compile_flag, seed=seed)
    # Native heads reserve task_dim input columns. A continuous side channel supplies these
    # directly; the discrete multitask embedding and task-index action masks remain disabled.
    cfg = dataclasses.replace(cfg, task_dim=EMBED, steps=BUDGET_END, work_dir=str(HERE), drive_output=str(HERE))
    if cfg.multitask or cfg.latent_dim != PHYSICAL:
        raise ValueError("Expected the native single-task 512-wide world model")
    driver = layout_for_loading(driver_or_layout) if isinstance(driver_or_layout, dict) else driver_or_layout
    ag = StructuredSPOWL(cfg, driver, safety)
    model = ag.model
    enc = BehaviorEncoder(model._encoder["state"], int(driver.single_observation_space.shape[0])).to(ag.device)
    model._encoder["state"] = enc
    ag.optim.param_groups[0]["params"] = list(enc.parameters())
    model._dynamics = StaticConditionDynamics(model._dynamics)
    # The two SPOWL cost ensemble constructors predate conditioning. Keep their original
    # initializer, including zero final weights, with the same expanded input as Reward Q.
    ccfg = dataclasses.replace(cfg, latent_dim=PHYSICAL + EMBED)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(910000 + seed)
        for name in ("cost_heads", "cost_values"):
            setattr(model, name, layers.Ensemble([cost_network(ccfg) for _ in range(safety["num_c"])]).to(ag.device))
    model.target_cost_values = deepcopy(model.cost_values).requires_grad_(False)
    ag.optim.param_groups[-1]["params"] = list(model.cost_heads.parameters()) + list(model.cost_values.parameters())
    model.lagrange_multiplier.zero_()
    model.eval()
    params = [p for opt in (ag.optim, ag.pi_optim) for group in opt.param_groups for p in group["params"]]
    ids = set(map(id, params))
    if len(ids) != len(params) or ids != {id(p) for p in model.parameters() if p.requires_grad and p.device.type != "meta"}:
        raise RuntimeError("Missing or duplicate optimizer parameters in conditioned model")
    return ag, cfg, safety


@torch.no_grad()
def policy_actions(agent, packed_obs, deterministic=False):
    obs = torch.as_tensor(packed_obs, dtype=torch.float32, device=agent.device)
    action, info = agent.model.pi(agent.model.encode(obs, None), None)
    return (info["mean"] if deterministic else action).clamp(-1, 1).cpu().numpy()


def beta(k):
    return min(1., max(0., (k - SAFETY_START) / (SAFETY_FULL - SAFETY_START)))


class SafetyCourse:
    def __init__(self):
        self.controller = None
        self.pre_ema = 0.

    def calibrate(self, empirical):
        value = float(empirical)
        if self.controller is not None or not np.isfinite(value) or value < 0:
            raise ValueError("Safety calibration requires one finite nonnegative empirical cost")
        # Original PID computes d_start * (1 - 0.5 * i/(T-1)). Its historical
        # lower-bound option is disabled so this schedule applies for any measured cost.
        self.controller = base.PIDLagrangianState(value, -1., BUDGET_END - SAFETY_START + 1)

    def step(self, cost, completed):
        k = completed + 1
        if self.controller is None:
            if k > SAFETY_START:
                raise RuntimeError("100K first-life calibration must be saved before update 100001")
            self.pre_ema += base.ALPHA_EMA * (cost - self.pre_ema)
            return dict(d_k=0., ema_cost=self.pre_ema, cost_batch=cost, e=0., I=0., D=0., lam_k=0.,
                        beta=0., lambda_pid=0., lambda_eff=0., empirical_cost=0., budget_active=False)
        if k < SAFETY_START:
            raise RuntimeError("Safety calibration cannot precede the 100K boundary")
        i = min(BUDGET_END, k) - SAFETY_START
        state = self.controller.step(cost, i)
        raw = state["lam_k"]
        eff = beta(k) * raw
        return {**state, "lam_k": eff, "lambda_pid": raw, "lambda_eff": eff, "beta": beta(k),
                "empirical_cost": self.controller.c_emp, "budget_active": True}

    def state_dict(self):
        return dict(pre_ema=self.pre_ema, controller=self.controller.state_dict() if self.controller else None)

    def load_state_dict(self, state):
        self.pre_ema = state["pre_ema"]
        self.controller = None
        p = state["controller"]
        if p is not None:
            self.calibrate(p["c_emp"])
            self.controller.load_state_dict(p)


class CV4Learner(base.CV2PIDLearner):
    def __init__(self, agent):
        super().__init__(agent, SafetyCourse())
        self.post_update_check = None

    def calibrate(self, empirical):
        self.pid.calibrate(empirical)

    def state_dict(self):
        return dict(safety_course=self.pid.state_dict(), post_update_check=self.post_update_check)

    def load_state_dict(self, state):
        self.pid.load_state_dict(state["safety_course"])
        self.post_update_check = state["post_update_check"]

    def update(self, batch_tuple, k, *, compute_grad_diag=False):
        if compute_grad_diag:
            q_values = []
            update_scale = self.agent.scale.update

            def observe_scale(q):
                q_values.append(q.detach())
                return update_scale(q)

            with patch.object(self.agent.scale, "update", observe_scale):
                stats, grad = super().update(batch_tuple, k, compute_grad_diag=True)
            q = q_values[0].flatten()
            p05, p50, p95 = torch.quantile(q, q.new_tensor([.05, .50, .95])).unbind()
            stats.update(reward_q_mean=q.mean(), reward_q_p05=p05, reward_q_p50=p50,
                         reward_q_p95=p95, reward_q_p95_minus_p05=p95-p05)
        else:
            stats, grad = super().update(batch_tuple, k, compute_grad_diag=False)
        if self.post_update_check is None:
            with torch.random.fork_rng(devices=[self.agent.device]):
                self.post_update_check = self.verify_actor_safety_gradient(batch_tuple[0][0])
            self.post_update_check["after_optimizer_updates"] = k + 1
        return stats, grad

    def _update_world_model_only(self, obs, action, reward, packed, task=None):
        # Match the native C_v2 update exactly on the learned 512 dynamics coordinates.
        # The carried preference embedding has no dynamics target or consistency loss.
        ag = self.agent
        terminated, truncated, cost = packed.split(1, dim=-1)
        done = terminated.bool() | truncated.bool()
        valid = torch.cat((torch.ones_like(done[:1]), ~done[:-1]), 0)
        with torch.no_grad():
            next_z = ag.model.encode(obs[1:], task)
            next_a, _ = ag.model.pi(next_z, task)
            y = reward + ag.discount * (1 - terminated) * ag.model.Q(next_z, next_a, task, return_type="min", target=True)
            yc = cost + ag.cost_discount * (1 - terminated) * ag.cost_values(next_z, next_a, "target_cost_values")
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
        termination = (torch.where(valid, F.binary_cross_entropy_with_logits(term_pred, terminated, reduction="none"), 0).sum()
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
                     **{k: v.detach().mean() for k, v in math.termination_statistics(term_pred[-1].sigmoid(), terminated[-1]).items()})
        return zs.detach(), stats


@torch.no_grad()
def check_model(agent, native_obs):
    """Smoke checks on actual initialization, static H-step carrier and both native planners."""
    m = agent.model
    cfg = agent.cfg
    o = torch.as_tensor(native_obs, dtype=torch.float32, device=agent.device)[:2]
    condition = o.new_tensor([[1.3, 0.7, 0.8], [0.8, 1.3, 1.3]])
    inp = torch.cat((o[:1].expand(2,-1), condition),dim=-1)
    z0 = m.encode(inp, None)
    a = o.new_zeros(2, cfg.action_dim)
    if z0.shape != (2, PHYSICAL+EMBED) or not torch.equal(z0[0,:PHYSICAL], z0[1,:PHYSICAL]):
        raise RuntimeError("Unexpected conditional encoding")
    if torch.equal(z0[0,PHYSICAL:], z0[1,PHYSICAL:]):
        raise RuntimeError("Preference encoder returned identical context")
    z = z0
    for _ in range(cfg.horizon):
        z = m.next(z, a, None)
        if not torch.equal(z[...,PHYSICAL:], z0[...,PHYSICAL:]):
            raise RuntimeError("A dynamics step changed the vehicle's static conditions")
    if not torch.equal(m.Q(z,a,None,return_type="all"), m.Q(z,a,None,return_type="all",target=True)):
        raise RuntimeError("Target reward Q does not match the online scratch Q")
    if not torch.equal(agent.predictions(z,a,"cost_values"), agent.predictions(z,a,"target_cost_values")):
        raise RuntimeError("Target cost network does not match the online scratch network")
    previous = a.new_zeros(cfg.horizon,2,cfg.action_dim)
    first = torch.ones(2,device=a.device,dtype=torch.bool)
    planner_outputs = {}
    for mode, action in (("reward_mppi", agent._plan_batch(inp,first,previous,True)[0]),
                         ("full_spowl", agent._plan_spowl(inp,first,previous,True)[0])):
        if action.shape != a.shape or not torch.isfinite(action).all():
            raise RuntimeError(f"Invalid {mode} on conditioned initial states")
        planner_outputs[mode] = list(action.shape)
    pid = SafetyCourse()
    if pid.step(5.,99_999)["I"] != 0 or beta(99_999) or beta(100_000) or beta(500_000) != 1.:
        raise RuntimeError("Unexpected safety onset or pre-start PID integral")
    pid.calibrate(2.)
    c100 = pid.step(2.,99_999)
    c500 = pid.step(2.,499_999)
    c5m = pid.step(2.,4_999_999)
    cafter = pid.step(2.,5_000_000)
    assert c100["d_k"] == 2. and c500["beta"] == 1. and c5m["d_k"] == cafter["d_k"] == 1.
    return dict(physical_latent_size=PHYSICAL, carried_condition_size=EMBED, static_horizon=cfg.horizon,
                plans=planner_outputs, targets_equal_at_initialization=True, initial_running_scale=agent.scale.value.item(),
                test_budget_start=c100["d_k"], test_budget_500k=c500["d_k"], test_budget_5m=c5m["d_k"])
