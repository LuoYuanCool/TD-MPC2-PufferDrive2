"""Safety decomposition and vehicle-level feedback on the unchanged V8-A task."""
from collections import deque
from dataclasses import replace
from pathlib import Path
from copy import deepcopy
import json, sys
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from C_v8 import cv8_model as old
from C_v8.cv8_model import (cv4,v6,PHYSICAL,EMBED,task_scores,task_target,task_error,outcome_loss,
    policy_actions,gradients,masked_mean,valid_actor_states,ensemble_ce,math,layers)
spec=json.loads((ROOT/'configs/experiment.json').read_text())
options=spec['safety']
PARENT=ROOT.parent/'C_v7/D/checkpoints/resume_200k.pt'


def create_agent(layout,group,seed=1,compile_flag=True):
    ag,cfg,safety=old.create_agent(layout,'A',seed,compile_flag)
    ag.cfg=cfg=replace(cfg,work_dir=str(ROOT),drive_output=str(ROOT))
    ag.group=group
    design=spec['design'][group]
    ag.factor=design['factorized']
    ag.constrain_p=design['constraint']=='P'
    ag.support=torch.linspace(0.,options['max'],options['bins'],device=ag.device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(options['init_seed'])
        nets=[layers.mlp(PHYSICAL+EMBED+2,[cfg.mlp_dim]*2,102) for _ in range(safety['num_c'])]
        for net in nets:
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
        ag.model.cost_values=layers.Ensemble(nets).to(ag.device)
    ag.model.target_cost_values=deepcopy(ag.model.cost_values).requires_grad_(False)
    ag.optim.param_groups[-2]['params']=list(ag.model.cost_heads.parameters())+list(ag.model.cost_values.parameters())
    ag.model.eval()
    return ag,cfg,safety


def decode_safety(ag,logits):
    p=logits[...,:1].sigmoid()
    x=(logits[...,1:].softmax(-1)*ag.support).sum(-1,keepdim=True)
    return p,x,p*x if ag.factor else x


def safety_members(ag,z,a,target=False,detach=False):
    return decode_safety(ag,ag.predictions(z,a,'target_cost_values' if target else 'cost_values',detach=detach))


def two_hot(y,support):
    pos=(y*(100./80.)).clamp(0.,100.)
    return (1.-(pos-torch.arange(101,device=y.device,dtype=y.dtype)).abs()).clamp_min_(0.)


def targets(ag,c,d,p,x,q):
    cont=(~d).float()
    yp=c+(1.-c)*cont*p
    if ag.factor:
        value=torch.where(c.bool(),1.+.997*cont*q,.997*cont*x)
        w=yp
    else:
        value=c+.997*cont*q
        w=torch.ones_like(yp)
    # CE is linear in the target measure, including unnormalized mass.
    return yp.mean(0),(w*two_hot(value,ag.support)).mean(0)


def mc_targets(ag,y):
    p=(y>0).float()
    t=two_hot(y,ag.support)
    return p,t*p if ag.factor else t


def errors(logits,target):
    prob,hist=target
    bce=F.binary_cross_entropy_with_logits(logits[...,0],prob.squeeze(-1).expand_as(logits[...,0]),reduction='none')
    ce=-(logits[...,1:].log_softmax(-1)*hist).sum(-1)
    return bce.mean(0),ce.mean(0)


def load_parent(ag,s,fit):
    # Use trained hidden features, never reinterpret the symlog output layer.
    model=dict(s['model'])
    for side in ('cost_values','target_cost_values'):
        for key,val in fit['model'].items():
            model[side+'.'+key]=val
    ag.load({'model':model})
    ag.pi_optim.load_state_dict(s['policy_optimizer'])
    ag.scale.load_state_dict(s['scale'])
    opt=s['optimizer']
    idx=opt['param_groups'][-2]['params'][-len(fit['adam']):]
    state=dict(opt['state'])
    state.update(zip(idx,fit['adam']))
    ag.optim.load_state_dict(dict(opt,state=state))
    ag.model.lagrange_multiplier.zero_()
    return ag


class VehiclePID:
    def __init__(self,ag,cal,history):
        self.scale=cal['b_P' if ag.constrain_p else 'b_Q']
        self.use_p=ag.constrain_p
        self.window=deque(history,maxlen=options['pid_vehicles'])
        self.controller=cv4.base.PIDLagrangianState(1.,-1.,cv4.BUDGET_END-cv4.SAFETY_START+1)
        self.readings=dict(vehicles=0,refreshes=0,at=200000,q_obs=cal['b_Q'],p_obs=cal['b_P'],
            d_k=self.budget(200000),ema_cost=1.,e=0.,I=0.,D=0.,lam_k=0.,lambda_pid=0.,
            lambda_eff=0.,beta=cv4.beta(200000),feedback=1.,violation=1.-self.budget(200000))
        self.total=dict(n=0,active=0,sum_lam=0.,peak=0.,violations=0,sum_violation=0.,sum_excess=0.)
    @staticmethod
    def budget(k):
        return 1.-.5*(k-cv4.SAFETY_START)/(cv4.BUDGET_END-cv4.SAFETY_START)
    def refresh(self,fresh,k):
        if not fresh: return
        self.window.extend(fresh)
        q=sum(self.window)/len(self.window)
        p=sum(x>0 for x in self.window)/len(self.window)
        feedback=(p if self.use_p else q)/self.scale
        state=self.controller.step(feedback,k-cv4.SAFETY_START)
        raw=state['lam_k']
        eff=cv4.beta(k)*raw
        state.pop('cost_batch')
        state.update(lambda_pid=raw,lambda_eff=eff,lam_k=eff,beta=cv4.beta(k),feedback=feedback,
                     violation=feedback-state['d_k'],at=k,q_obs=q,p_obs=p,
                     refreshes=self.readings['refreshes']+1,vehicles=self.readings['vehicles']+len(fresh))
        fresh.clear()
        self.readings=state
    def step(self):
        v=self.readings
        t=self.total
        t['n']+=1
        lam=v['lambda_eff']
        t['active']+=int(lam>0)
        t['peak']=max(lam,t['peak'])
        t['sum_lam']+=lam
        t['violations']+=int(v['violation']>0)
        t['sum_violation']+=v['violation']
        t['sum_excess']+=max(v['violation'],0.)
        return v
    def state_dict(self):
        return dict(controller=self.controller.state_dict(),readings=self.readings,
                    window=list(self.window),total=self.total)
    def load_state_dict(self,s):
        self.controller.load_state_dict(s['controller'])
        self.readings=s['readings']
        self.window=deque(s['window'],maxlen=options['pid_vehicles'])
        self.total=s['total']

sys.path.insert(0,str(ROOT))


class Learner(old.Learner):
    def __init__(self,ag,cal,history):
        super().__init__(ag)
        self.pid=VehiclePID(ag,cal,history)
        self.joint_count=0
        self.post_update_check=None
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


    def update(self, batch_tuple, k, *, outcome=None, compute_grad_diag=False):
        ag = self.agent
        obs, action_b, reward_b, packed, task = batch_tuple
        torch.compiler.cudagraph_mark_step_begin()
        self.task_diag = None
        if outcome is not None:
            self.joint_count += 1
        probe = compute_grad_diag or (outcome is not None and self.joint_count%options['diag_every_joint']==1)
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
        objective=ag.cfg.entropy_coef*info["scaled_entropy"]+ag.scale(qs)
        base=-(masked_mean(objective,valid_pi,(1,2))*self._rho_pi).mean()
        p,x,q=safety_members(ag,zs_det,act_pi,detach=True)
        cp=masked_mean(p.mean(0)*clean,valid_pi)
        cq=masked_mean(q.mean(0),valid_pi)
        raw_cost=cp if ag.constrain_p else cq
        cost_batch=raw_cost/self.pid.scale
        pid_info=self.pid.step()
        lam_k=pid_info['lambda_eff']
        d_k=pid_info['d_k']
        grad_diag=None
        if compute_grad_diag:
            drive_obj,goal_obj=[-(masked_mean(ag.scale(t),valid_pi,(1,2))*self._rho_pi).mean() for t in (drive,goal)]
            def vec(y):
                return torch.cat([t.flatten() for t in torch.autograd.grad(y,self.pi_params,retain_graph=True)])
            def cos(x,y):
                return float(F.cosine_similarity(x,y,dim=0))
            gd,gt,gr,gc=map(vec,(drive_obj,goal_obj,base,cost_batch))
            weighted=lam_k*gc
            normed=weighted/(1.+lam_k)
            grad_diag=dict(g_drive=float(gd.norm()),g_task=float(gt.norm()),cos_drive_task=cos(gd,gt),
                g_R=float(gr.norm()),g_C_raw=float(gc.norm()*self.pid.scale),g_C_normalized=float(gc.norm()),
                g_C_weighted=float(weighted.norm()),g_C_actor=float(normed.norm()),
                grad_ratio_rho_g=float(weighted.norm()/(gr.norm()+1e-8)),
                ratio_to_task=float(weighted.norm()/(gt.norm()+1e-8)),cos_gR_gC=cos(gr,gc),cos_task_cost=cos(gt,gc))
            if ag.factor:
                gp=vec(masked_mean((p*x.detach()).mean(0),valid_pi))
                gm=vec(masked_mean((p.detach()*x).mean(0),valid_pi))
                gq=vec(cq)
                err=float((gp+gm-gq).abs().max())
                grad_diag.update(g_P=float(gp.norm()),g_M=float(gm.norm()),g_Q=float(gq.norm()),cos_P_M=cos(gp,gm),
                    decomposition_error=err,cos_task_P=cos(gt,gp),cos_task_M=cos(gt,gm),
                    effective_g_P=float(lam_k*(gc if ag.constrain_p else gp/self.pid.scale).norm()/(1+lam_k)),
                    effective_g_M=0. if ag.constrain_p else float(lam_k*gm.norm()/self.pid.scale/(1+lam_k)))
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
            policy_predicted_cost=raw_cost.detach(),pred_Q=cq.detach(),pred_P_clean=cp.detach(),cost_batch=cost_batch.detach(),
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
        if outcome is not None or probe:
            self.task_diag=dict(self.task_diag or {},**dict(zip(('pTD','xTD','pMC','xMC','weighted_td','weighted_mc'),self.loss_record.tolist())))
        return stats,grad_diag
