"""Pilot16. Same scratch Pilot12-D rule. B changes only the MC probability weights."""
from collections import deque
from math import atan2, degrees
import torch
from torch import nn
from torch.nn import functional as F
from learner12 import Learner12
from model11 import cv12_model
from C_v9.cv9_model import (PHYSICAL, valid_actor_states, safety_members, targets, task_target,
                           ensemble_ce, errors, mc_targets, options, task_error, outcome_loss,
                           gradients, math)


def prefix_weights(lives, w, h, mix):
    """Mix full-life MC with the first H+1 at-risk states, including the first event.
    Denominator H+1 is fixed. Never upweight an incident because it ended a life early.
    Each tuple holds (short_large, full length, clean prefix length).
    """
    weights = torch.full((sum(n for _, n, _ in lives),), w)
    start = 0
    for focus, n, clean in lives:
        if focus:
            weights[start:start+n] *= 1. - mix
            weights[start:start+min(clean, h+1)] += mix / (len(lives)*(h+1))
        start += n
    return weights


class Replay16(cv12_model.Replay):
    def __init__(self, cfg, spec, steps):
        super().__init__(cfg, spec['recent_replay_rows'], steps, spec['mode'])
        self.spec = spec
        self.lives = deque()

    def add(self, td):
        old = len(self.full)
        super().add(td)
        if len(self.full) > old:
            x, y = td['obs'][0, :2].tolist()
            d = float(td['initial_goal_distance'][0])
            focus = 2. <= d < self.spec['distance_cut'] and abs(degrees(atan2(y, x))) >= self.spec['angle_cut']
            self.lives.append((focus, len(self.full[-1][2]), len(self.queue[-1][2])))

    def pop_outcome(self, world_steps, remaining_updates):
        result = super().pop_outcome(world_steps, remaining_updates)
        if result is None:
            return None
        task, (x, a, g, w) = result
        lives = [self.lives.popleft() for _ in self.joint['lengths']]
        assert len(self.lives) == len(self.full) and sum(n for _, n, _ in lives) == len(g)
        focus = sum(f for f, _, _ in lives)
        self.joint.update(short_large=focus, prefix_rows=sum(min(c, 4) for f, _, c in lives if f))
        pw = None
        if focus and self.spec['group'] == 'B':
            pw = prefix_weights(lives, w, self.spec['imagine_h'], self.spec['prefix_mix'])
        return task, (x, a, g, w, pw)

    def save_state(self):
        # The vector tick drains both queues before every checkpoint.
        assert not self.lives and not self.full
        return super().save_state()


class Learner16(Learner12):
    def __init__(self, ag, cal, spec, readout):
        super().__init__(ag, cal, dict(spec, group='D'), readout)

    # C_v9.cv9_model WM step, with only p_mc reweighted. x_mc and TD are unchanged.
    def _update_world_model_only(self, obs, action, reward, packed, task=None, outcome=None, probe=False):
        ag = self.agent
        reached, _truncated, cost, time_limit = packed[..., :4].split(1, dim=-1)
        done_value = reached.bool() | time_limit.bool()
        valid = valid_actor_states(done_value)[:-1]
        with torch.no_grad():
            next_z = ag.model.encode(obs[1:], task)
            next_a, _ = ag.model.pi(next_z, task)
            rq=ag.model.Q(next_z,next_a,task,return_type="min",target=True)
            y=reward-packed[...,4:5]+ag.discount*torch.where(done_value,0.,rq)
            p,x,q=safety_members(ag,next_z,next_a,target=True)
            target=targets(ag,cost,done_value,p,x,q)
            yc=cost+.997*torch.where(done_value,0.,q.mean(0))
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
        p_error,x_error=errors(ag.predictions(zs[:-1],action,'cost_values'),target)
        p_td,x_td=weighted(p_error),weighted(x_error)
        p_mc=x_mc=p_td.new_zeros(())
        if outcome is not None:
            task_out,(xo,ao,go,w,pw)=outcome
            zo=ag.model.encode(xo.to(ag.device),None)
            out=ag.predictions(zo,ao.to(ag.device),'cost_values')
            ep,ex=errors(out,mc_targets(ag,go.to(ag.device)[:,None]))
            p_mc = w*ep.sum() if pw is None else (pw.to(ag.device)*ep).sum()
            x_mc = w*ex.sum()
        td_cost=options['td']*(options['probability_coef']*p_td+options['cost_coef']*x_td)
        mc_cost=options['mc']*(options['probability_coef']*p_mc+options['cost_coef']*x_mc)
        cost_value=td_cost+mc_cost
        loss=(ag.cfg.consistency_coef*consistency+ag.cfg.reward_coef*rew+ag.cfg.value_coef*value+
              ag.cfg.termination_coef*termination+ag.safe['cost_coef']*cost_loss+cost_value)
        keep=mask & packed[...,5].bool()
        errs=task_error(ag,zs[:-1],action,task_y)
        td=(rho*((errs*keep).sum(-1)/keep.sum(-1).clamp_min(1))).mean()
        outcome_loss_value=td.new_zeros(())
        combined=td
        if outcome is not None:
            outcome_loss_value=outcome_loss(ag,task_out)
            combined=.5*(td+outcome_loss_value)
        if probe:
            params=list(ag.model.cost_values.parameters())
            if outcome is not None:
                gt,gm,cs=gradients(td_cost,mc_cost,params)
            else:
                gs=torch.autograd.grad(td_cost,params,retain_graph=True)
                gt,gm,cs=float(torch.stack([v.norm() for v in gs]).norm()),0.,None
            self.task_diag=dict(grad_td=gt,grad_mc=gm,cos=cs,has_mc=outcome is not None)
        if outcome is not None or probe:
            self.loss_record=torch.stack([v.detach() for v in (p_td,x_td,p_mc,x_mc,td_cost,mc_cost)])
        loss=loss+ag.cfg.value_coef*combined
        loss.backward()
        grad=nn.utils.clip_grad_norm_(ag.model.parameters(),ag.cfg.grad_clip_norm)
        ag.optim.step()
        ag.optim.zero_grad(set_to_none=True)
        ag.model.eval()
        stats = dict(p_td=p_td.detach(),x_td=x_td.detach(),p_mc=p_mc.detach(),x_mc=x_mc.detach(),td_safety=td_cost.detach(),mc_safety=mc_cost.detach(),task_td=td.detach(), task_outcome=outcome_loss_value.detach(), task_loss=combined.detach(),
                     consistency_loss=consistency.detach(), reward_loss=rew.detach(), value_loss=value.detach(),
                     termination_loss=termination.detach(), cost_loss=cost_loss.detach(), cost_value_loss=cost_value.detach(),
                     total_loss=loss.detach(), grad_norm=grad.detach(), actual_cost=cost.mean().detach(),
                     cvalue_target=yc.mean().detach(), predicted_cost=math.two_hot_inv(instant_logits.detach(), ag.cfg).mean(),
                     **{k: v.detach().mean() for k, v in math.termination_statistics(term_pred[-1].sigmoid(), reached[-1]).items()})
        return zs.detach(), stats
