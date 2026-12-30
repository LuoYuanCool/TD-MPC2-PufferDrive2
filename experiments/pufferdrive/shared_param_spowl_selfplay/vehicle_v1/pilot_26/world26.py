"""P26B training only. The world step is the native C_v9 body except the TD policy input."""
from pilot_model import *
from cv12_model import v9,VehiclePID
from C_v9.cv9_model import (safety_members,valid_actor_states,targets,task_target,PHYSICAL,ensemble_ce,errors,
 mc_targets,options,task_error,outcome_loss,gradients,math)
from C_v11.imagination import Learner as V11
from coordinate import BranchLearner
from unittest.mock import patch
import torch.nn.functional as F
from torch import nn
class Dual(Learner):
    def __init__(self,ag,spec,read):
        with patch.object(v9,'VehiclePID',VehiclePID):
            BranchLearner.__init__(self,ag,dict(b_P=B_P),[])
        self.online=read
        self.h=spec['imagine_h']
        self.which=True,spec['risk_bptt']
        assert self.h==1 and spec['horizon']==3 and self.route=='I' and self.pid.scale==B_P
        self.first_risk=None
        self.imagination_rng=torch.Generator(device=ag.device).manual_seed(spec['imagination_seed_base']+1).get_state()
        self.ec_params=tuple(p for p in ag.ec.parameters() if p.requires_grad)
        self.head_params=self.pi_params
        ag.pi_optim.add_param_group(dict(params=self.ec_params,lr=1.e-5))
        self.pi_params=self.head_params+self.ec_params
        assert len(set(self.pi_params))==len(self.pi_params)
        assert set(self.pi_params).isdisjoint(p for g in ag.optim.param_groups for p in g['params'])
        assert [g['lr'] for g in ag.pi_optim.param_groups]==[.0003,.00001]
    def _update_world_model_only(self, obs, action, reward, packed, task=None, outcome=None, probe=False):
        ag = self.agent
        reached, _truncated, cost, time_limit = packed[..., :4].split(1, dim=-1)
        done_value = reached.bool() | time_limit.bool()
        valid = valid_actor_states(done_value)[:-1]
        with torch.no_grad():
            next_z = ag.model.encode(obs[1:], task)
            next_a, _ = ag.model.pi(ag.ec['state'](obs[1:]), task)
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
            task_out,(xo,ao,go,w)=outcome
            zo=ag.model.encode(xo.to(ag.device),None)
            out=ag.predictions(zo,ao.to(ag.device),'cost_values')
            ep,ex=errors(out,mc_targets(ag,go.to(ag.device)[:,None]))
            p_mc,x_mc=w*ep.sum(),w*ex.sum()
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
