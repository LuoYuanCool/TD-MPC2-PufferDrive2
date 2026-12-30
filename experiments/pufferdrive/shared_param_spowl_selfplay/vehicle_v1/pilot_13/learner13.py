"""Pilot12-D returns, with causal ASCVE inputs on both TD and completed lives."""
import torch
from torch import nn
from torch.nn import functional as F
from model13 import tail_action
from learner12 import integrate12
from C_v9.cv9_model import (PHYSICAL, targets, task_target, ensemble_ce, errors,
                            mc_targets, options, task_error, gradients, math)
from model11 import Learner
from C_v11.imagination import (sampled_action, fixed_dynamics, masked_mean, valid_actor_states,
                              task_scores, safety_members)



def condition(ag, history, a):
    # History is a real, detached feature. It must not open an encoder gradient
    # for the safety loss. Zero means no complete, still-clean prefix exists.
    with torch.no_grad():
        z0 = ag.model.encode(history[..., :1126], None)
        z0 = torch.where(history[...,1124:1125] > 0, z0, 0.)
        return torch.cat((a, z0, history[...,1126:]), -1)


def life_inputs(ag, x, a):
    x = x.to(ag.device, non_blocking=True)
    z = ag.model.encode(x[:, :1126], None)
    return z, condition(ag, x[:,1126:], a.to(ag.device, non_blocking=True))


def rollout13(ag, read, z0, a0, noise, clean, valid, full, stop_direct=False):
    z, a = z0, a0
    prefix = []
    def steps():
        nonlocal z, a
        for eps in noise:
            prefix.append(a.detach() if stop_direct else a)
            r, event = read(z, a)
            nxt = ag.model.next(z, a, None)
            z = nxt if full else nxt.detach()
            alive = ag.before_deadline(z)
            z = torch.where(alive, z, 0.)
            a = sampled_action(ag.model, z, eps)
            yield r, event, alive

    def tail():
        q = ag.model.Q(z, a, None, return_type='avg', detach=True)
        va = tail_action(ag, z0, prefix, a)
        scores = task_scores(ag, z, va)
        risk = safety_members(ag, z, va, detach=True)[0].mean(0)
        return q, scores[1], risk

    return integrate12(steps(), valid & ag.before_deadline(z0), clean, tail, 'D')


class Learner13(Learner):
    def objectives(self, z, packed, *, both=False, update_scale=True, horizon=3, stop_direct=False):
        assert horizon == 3
        ag = self.agent
        valid = valid_actor_states(packed[..., :1].bool() | packed[..., 3:4].bool())
        clean = torch.cat([packed[..., 5:6], packed[-1:, :, 8:9]], 0)
        amplitude = packed[:1, :, 6:7]
        z = torch.where(valid, z.detach(), 0.)
        a, info = ag.model.pi(z, None)
        with torch.no_grad():
            drive = ag.model.Q(z, a, None, return_type='avg', detach=True)
            _, ps, _ = task_scores(ag, z, a)
            goal = clean * amplitude * ps
            if update_scale:
                ag.scale.update((drive + goal)[0])
        self.saturation = masked_mean((a.detach().abs()>.95).float(), valid, (0,1))
        eps = [torch.randn_like(a) for _ in range(horizon)]

        def path(full):
            return rollout13(ag, self.online.read, z, a, eps, clean, valid, full, stop_direct)

        def losses(d, t, p):
            obj = ag.cfg.entropy_coef * info['scaled_entropy'] + ag.scale(d + amplitude*t)
            return -(masked_mean(obj, valid, (1, 2)) * self._rho_pi).mean(), masked_mean(p, valid) / self.pid.scale

        with fixed_dynamics(ag.model):
            if both:
                with torch.random.fork_rng(devices=[ag.device]):
                    stop = path(False)
                full = path(True)
                pairs = {False: losses(*stop), True: losses(*full)}
                selected = pairs[True]
            else:
                pairs = None
                full = path(True)
                selected = losses(*full)
        return selected, pairs, full, (valid, a, info, drive, goal, ps), ((stop, full) if both else None)


    def _update_world_model_only(self, obs, action, reward, packed, task=None, outcome=None, probe=False):
        ag = self.agent
        reached, _truncated, cost, time_limit = packed[..., :4].split(1, dim=-1)
        done_value = reached.bool() | time_limit.bool()
        valid = valid_actor_states(done_value)[:-1]
        with torch.no_grad():
            # Rows 0..2 supervise a_j. At row 3 bootstrap using the sampled
            # policy action and all three actual preceding actions.
            ctx = condition(ag, packed[..., 9:], action)
            last = torch.cat((ag.model.encode(obs[0], None), *action.unbind(0)), -1)
            hist = torch.cat((ctx[1:,...,2:], (last * packed[-1,:,8:9])[None]), 0)
            next_z = ag.model.encode(obs[1:], task)
            next_a, _ = ag.model.pi(next_z, task)
            rq=ag.model.Q(next_z,next_a,task,return_type="min",target=True)
            y=reward-packed[...,4:5]+ag.discount*torch.where(done_value,0.,rq)
            nctx = torch.cat((next_a, hist), -1)
            p,x,q=safety_members(ag,next_z,nctx,target=True)
            target=targets(ag,cost,done_value,p,x,q)
            yc=cost+.997*torch.where(done_value,0.,q.mean(0))
            task_y = task_target(ag,next_z,nctx,packed)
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
        p_error,x_error=errors(ag.predictions(zs[:-1],ctx,'cost_values'),target)
        p_td,x_td=weighted(p_error),weighted(x_error)
        p_mc=x_mc=p_td.new_zeros(())
        if outcome is not None:
            task_out,(xo,ao,go,w)=outcome
            zo, ac = life_inputs(ag, xo, ao)
            out=ag.predictions(zo,ac,'cost_values')
            ep,ex=errors(out,mc_targets(ag,go.to(ag.device)[:,None]))
            p_mc,x_mc=w*ep.sum(),w*ex.sum()
        td_cost=options['td']*(options['probability_coef']*p_td+options['cost_coef']*x_td)
        mc_cost=options['mc']*(options['probability_coef']*p_mc+options['cost_coef']*x_mc)
        cost_value=td_cost+mc_cost
        loss=(ag.cfg.consistency_coef*consistency+ag.cfg.reward_coef*rew+ag.cfg.value_coef*value+
              ag.cfg.termination_coef*termination+ag.safe['cost_coef']*cost_loss+cost_value)
        keep=mask & packed[...,5].bool()
        errs=task_error(ag,zs[:-1],ctx,task_y)
        td=(rho*((errs*keep).sum(-1)/keep.sum(-1).clamp_min(1))).mean()
        outcome_loss_value=td.new_zeros(())
        combined=td
        if outcome is not None:
            xt, at, labels, weights = task_out
            zt, ac = life_inputs(ag, xt, at)
            label = (labels.to(ag.device)[:,None] == ag.bins).float()
            outcome_loss_value = (weights.to(ag.device) * task_error(ag, zt, ac, label)).sum()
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



