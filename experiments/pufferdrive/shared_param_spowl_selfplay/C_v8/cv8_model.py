"""CV8 task-critic ablations on the CV7-D learner."""
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent/'C_v6'), str(ROOT.parent)]
import cv6_model as v6
from cv6_model import (PHYSICAL, EMBED, cv4, layers, init, math, policy_actions, ensemble_ce,
                       valid_actor_states, masked_mean, bellman_targets)


MODES = dict(json.loads((ROOT/'configs/experiment.json').read_text())['modes'],D0="joint")

def create_agent(layout, group, seed=1, compile_flag=True):
    ag, cfg, safety = v6.create_agent(layout, seed=seed, compile_flag=compile_flag)
    ag.cfg = cfg = replace(cfg, work_dir=str(ROOT), drive_output=str(ROOT))
    ag.group = group
    ag.mode = MODES[group]
    ag.gamma_goal = .99
    ag.bins = torch.arange(93, device=ag.device)
    ag.goal_weights = ag.gamma_goal ** ag.bins[:90].float()
    # Per-member streams also keep hidden initializations identical across output widths.
    members = []
    with torch.random.fork_rng(devices=[]):
        for i in range(cfg.num_q):
            torch.random.default_generator.manual_seed(970000 + 10*seed + i)
            net = layers.mlp(PHYSICAL+EMBED+cfg.action_dim, [cfg.mlp_dim]*2, 94 if ag.mode=='conditional' else 93)
            torch.random.default_generator.manual_seed(980000 + 10*seed + i)
            net.apply(init.weight_init)
            members.append(net)
    ag.model.task_values = layers.Ensemble(members).to(ag.device)
    ag.model.target_task_values = deepcopy(ag.model.task_values).requires_grad_(False)
    ag.optim.add_param_group(dict(params=list(ag.model.task_values.parameters()), lr=cfg.lr))
    ag.model.eval()
    return ag, cfg, safety


def legal(ag, z):
    remaining = (z[..., -1:] * 90).round()
    return (ag.bins < remaining) | (ag.bins >= 90)


def conditional_logs(ag,z,logits):
    # The dummy first slot on exhausted rows is never scored.
    n = (z[..., -1:] * 90).round()
    allowed = ag.bins[:90] < n.clamp_min(1)
    event = logits[..., :4].log_softmax(-1)
    when = logits[..., 4:].masked_fill(~allowed,-torch.inf).log_softmax(-1)
    return event, when, n>0

def joint_members(ag,z,logits):
    if ag.mode!='conditional':
        return logits.masked_fill(~legal(ag,z),-torch.inf).softmax(-1)
    event,when,valid=conditional_logs(ag,z,logits)
    p=event.exp()
    return torch.cat((p[..., :1]*when.exp(),p[..., 1:]),-1)*valid

def decode(ag, z, logits):
    p = joint_members(ag,z,logits).mean(0)
    safe=p[..., :90]
    return (safe*ag.goal_weights).sum(-1,keepdim=True),safe.sum(-1,keepdim=True),p


def task_scores(agent, z, a):
    # Only the parameters are detached. Actor gradients pass through a.
    return decode(agent, z, agent.predictions(z,a,'task_values',detach=True))


def shift(p):
    return torch.cat((torch.zeros_like(p[..., :1]), p[..., :89], p[..., 90:]), -1)


def task_target(ag, next_z, next_a, packed):
    reached, limit, clean, event = (packed[...,i:i+1] for i in (0,3,5,7))
    end = reached.bool() | limit.bool() | (event > 0)
    use_next = (~end) & clean.bool()
    # Fixed CUDA graph shape. Substitute a legal dummy for every unqueried state.
    z = torch.where(use_next, next_z, 0.)
    z[..., -1:] = torch.where(use_next, next_z[..., -1:], 1.)
    a = torch.where(use_next, next_a, 0.)
    _, _, p = decode(ag, z, ag.predictions(z,a,'target_task_values'))
    label = torch.where(event>0, 89+event, torch.where(reached.bool(), 0., 92.))
    return torch.where(use_next, shift(p), (ag.bins == label).float())


def member_errors(ag,z,logits,target):
    if ag.mode=='conditional':
        event,when,valid=conditional_logs(ag,z,logits)
        qt=target[..., :90]
        qe=torch.cat((qt.sum(-1,keepdim=True),target[...,90:]),-1)
        loss=-(event*qe).sum(-1)-(when.masked_fill(when.isneginf(),0.)*qt).sum(-1)
        return loss*valid.squeeze(-1)
    invalid = ~legal(ag,z)
    logp=logits.masked_fill(invalid,-torch.inf).log_softmax(-1).masked_fill(invalid,0.)
    return -(logp*target).sum(-1)

def task_error(ag,z,a,target):
    return member_errors(ag,z,ag.predictions(z,a,'task_values'),target).mean(0)

def actor_score(drive,goal,clean,mode):
    total=drive+goal
    return total-.5*clean*(drive-drive.detach()) if mode=="half_clean_drive" else total

def outcome_loss(ag, outcome):
    obs, a, labels, weights = (x.to(ag.device, non_blocking=True) for x in outcome)
    z = ag.model.encode(obs,None)
    target = (labels[:,None] == ag.bins).float()
    return (weights * task_error(ag,z,a,target)).sum()


def gradients(left, right, params):
    a, b = [torch.autograd.grad(obj,params,retain_graph=True) for obj in (left,right)]
    u, v = (torch.linalg.vector_norm(torch.stack([x.norm() for x in g])) for g in (a,b))
    dot = sum((x*y).sum() for x,y in zip(a,b))
    return float(u), float(v), float(dot/(u*v).clamp_min(1e-16))


class Learner(v6.Learner):
    def __init__(self, agent):
        super().__init__(agent)
        self.joint_count = 0

    def state_dict(self):
        return dict(**super().state_dict(), joint_count=self.joint_count)

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.joint_count = state['joint_count']

    def _update_world_model_only(self, obs, action, reward, packed, task=None, outcome=None, probe=False):
        ag = self.agent
        reached, _truncated, cost, time_limit = packed[..., :4].split(1, dim=-1)
        done_value = reached.bool() | time_limit.bool()
        valid = valid_actor_states(done_value)[:-1]
        with torch.no_grad():
            next_z = ag.model.encode(obs[1:], task)
            next_a, _ = ag.model.pi(next_z, task)
            y, yc = bellman_targets(
                reward-packed[...,4:5], cost, done_value, ag.model.Q(next_z, next_a, task, return_type="min", target=True),
                ag.cost_values(next_z, next_a, "target_cost_values"), ag.discount, ag.cost_discount)
            task_y = task_target(ag,next_z,next_a,packed)
        ag.model.train()
        ag.model.target_task_values.eval()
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
        keep = mask & packed[...,5].bool()
        current = ag.model.encode(obs[:-1], task) if ag.mode=="real_current" else zs[:-1]
        errs = task_error(ag,current,action,task_y)
        td = (rho * ((errs*keep).sum(-1)/keep.sum(-1).clamp_min(1))).mean()
        outcome_loss_value = td.new_zeros(())
        combined = td
        if outcome is not None:
            outcome_loss_value = outcome_loss(ag,outcome)
            combined = .5*(td + outcome_loss_value)
        coef = ag.cfg.value_coef
        if probe:
            params = list(ag.model._encoder.parameters()) + list(ag.model.task_values.parameters())
            if outcome is not None:
                gtd,gout,cos = gradients(.5*coef*td,.5*coef*outcome_loss_value,params)
            else:
                gs = torch.autograd.grad(coef*td,params,retain_graph=True)
                gtd,gout,cos = float(torch.stack([g.norm() for g in gs]).norm()),0.,None
            self.task_diag = dict(grad_td=gtd,grad_outcome=gout,cos=cos,weighted_td=float(td.detach())*coef*(.5 if outcome is not None else 1.),
                                  weighted_outcome=float(outcome_loss_value.detach())*.5*coef, joint=outcome is not None)
        loss = loss + coef*combined
        loss.backward()
        grad = nn.utils.clip_grad_norm_(ag.model.parameters(), ag.cfg.grad_clip_norm)
        track = outcome is not None and ag.mode=="fixed_length"
        if track:
            before=[(p,p.detach().clone()) for group in ag.optim.param_groups for p in group["params"] if p.grad is not None]
        ag.optim.step()
        if track:
            self.task_diag.update(grad_preclip=float(grad),clipped=bool(grad>ag.cfg.grad_clip_norm),
                                  delta_world=float(torch.stack([(p.detach()-q).norm() for p,q in before]).norm()))
        ag.optim.zero_grad(set_to_none=True)
        ag.model.eval()
        stats = dict(task_td=td.detach(), task_outcome=outcome_loss_value.detach(), task_loss=combined.detach(),
                     consistency_loss=consistency.detach(), reward_loss=rew.detach(), value_loss=value.detach(),
                     termination_loss=termination.detach(), cost_loss=cost_loss.detach(), cost_value_loss=cost_value.detach(),
                     total_loss=loss.detach(), grad_norm=grad.detach(), actual_cost=cost.mean().detach(),
                     cvalue_target=yc.mean().detach(), predicted_cost=math.two_hot_inv(instant_logits.detach(), ag.cfg).mean(),
                     **{k: v.detach().mean() for k, v in math.termination_statistics(term_pred[-1].sigmoid(), reached[-1]).items()})
        return zs.detach(), stats


    def update(self, batch_tuple, k, *, outcome=None, compute_grad_diag=False):
        ag = self.agent
        obs, action_b, reward_b, packed, task = batch_tuple
        torch.compiler.cudagraph_mark_step_begin()
        self.task_diag = None
        if outcome is not None:
            self.joint_count += 1
        probe = (ag.mode=="fixed_length" or self.joint_count % 100 == 1) if outcome is not None else compute_grad_diag
        if probe or outcome is not None:
            zs_det, wm_stats = self._update_world_model_only(obs,action_b,reward_b,packed,task,outcome,probe)
        else:
            zs_det, wm_stats = self._wm_update_captured(obs, action_b, reward_b, packed, task)

        # Real labels, not the learned goal probability or the H=3 sampling boundary.
        valid_pi = valid_actor_states(packed[..., :1].bool() | packed[..., 3:4].bool())
        assert valid_pi.shape == zs_det.shape[:-1] + (1,)
        ag.model.train()
        ag.model.target_task_values.eval()
        ag.model.target_cost_values.eval()
        act_pi, info = ag.model.pi(zs_det, task)
        drive = ag.model.Q(zs_det, act_pi, task, return_type="avg", detach=True)
        sg, p_safe, _ = task_scores(ag,zs_det,act_pi)
        clean = torch.cat((packed[...,5:6],packed[-1:,:,8:9]),0)
        amplitude = packed[:1,:,6:7]
        goal = clean * amplitude * sg
        qs = drive + goal
        ag.scale.update(qs[0])
        objective = ag.cfg.entropy_coef * info["scaled_entropy"] + ag.scale(actor_score(drive,goal,clean,ag.mode))
        base = -(masked_mean(objective, valid_pi, (1, 2)) * self._rho_pi).mean()
        cost_pi = ag.cost_values(zs_det.flatten(0, 1), act_pi.flatten(0, 1), detach=True).reshape_as(qs)
        cost_batch = masked_mean(cost_pi, valid_pi)
        pid_info = self.pid.step(float(cost_batch.detach().item()), k)
        lam_k = pid_info["lam_k"]
        d_k = pid_info["d_k"]

        # Optional low-overhead every-2000-updates gradient decomposition (Section IV.5)
        grad_diag = None
        if compute_grad_diag:
            drive_obj,goal_obj = [-(masked_mean(ag.scale(t),valid_pi,(1,2))*self._rho_pi).mean() for t in (drive,goal)]
            effective = actor_score(drive,0.,clean,ag.mode)
            eff_obj=-(masked_mean(ag.scale(effective),valid_pi,(1,2))*self._rho_pi).mean()
            gd,gt,cos = gradients(eff_obj,goal_obj,self.pi_params)
            raw = float(torch.stack([g.norm() for g in torch.autograd.grad(drive_obj,self.pi_params,retain_graph=True)]).norm()) if ag.mode=="half_clean_drive" else gd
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
                "g_drive":gd,"g_drive_raw":raw,"g_drive_effective":gd,"g_task":gt,"cos_drive_task":cos,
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
        with torch.no_grad():
            ag.model.target_task_values.params.lerp_(ag.model.task_values.params.data,ag.cfg.tau)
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
            stats.update(q_drive=masked_mean(drive.detach(),valid_pi), m_sg=masked_mean(amplitude*sg.detach(),valid_pi),
                         clean_m_sg=masked_mean(goal.detach(),valid_pi), q_total=masked_mean(qs.detach(),valid_pi))
            stats['p_safe'] = masked_mean(p_safe.detach(),valid_pi & clean.bool())
            stats['actor_saturation'] = masked_mean((act_pi.detach().abs()>.95).float().mean(-1,keepdim=True),valid_pi)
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

