"""Add the isolated physical objective only to the Structured SPOWL Actor update."""
import torch
from torch import nn

from experiment_io import physical
from spowl_agent import StructuredSPOWL, lagrangian
from common import math
from spowl_agent import ensemble_ce
from torch.nn import functional as F


class PhysBPTTSPOWL(StructuredSPOWL):
    def __init__(self,cfg,driver,safety,physical_params,*,channel="none",bptt_coef=0.,
                 detach_bptt_dynamics=False):
        super().__init__(cfg,driver,safety)
        if channel not in ("none","reward","cost","both"):
            raise ValueError(f"Unsupported physical gradient channel: {channel}")
        if bptt_coef and channel=="none":
            raise ValueError("A nonzero physical coefficient requires a passed channel")
        self.physical = physical(physical_params,self.device)
        self.bptt_coef = bptt_coef
        self.channel = channel
        self.detach_bptt_dynamics = detach_bptt_dynamics

    def encoder_states(self):
        encoder = self.model._encoder["state"]
        parameters = {k:v.detach() for k,v in encoder.named_parameters()}
        buffers = {k:v.detach() for k,v in encoder.named_buffers()}
        return encoder,(parameters,buffers)

    def physical_loss(self,obs,*,trace=None,latent_trace=None):
        encoder,state = self.encoder_states()

        def mean_action(observation):
            z = torch.func.functional_call(encoder,state,(observation,),strict=True)
            if latent_trace is not None:
                latent_trace.append(z)
            mean,_ = self.model._pi(z).chunk(2,dim=-1)
            return mean.tanh()

        reward, risk = self.physical.rollout(obs,self.cfg.horizon,gamma=self.discount,actor=mean_action,
                                            detach_dynamics=self.detach_bptt_dynamics,trace=trace)
        loss = -reward.mean() if self.channel in ("reward","both") else 0.
        if self.channel in ("cost","both"):
            loss = loss+self.physical.params.w_geo*risk.mean()
        return loss

    def update_pi(self,zs,obs,task):
        if not self.bptt_coef:
            lam=self.model.lagrange_multiplier.clone()
            mu=self.model.penalty_multiplier.clone()
            report=super().update_pi(zs,task)
            z=torch.zeros_like(report["pi_loss"])
            active=report["constraint_violation"]*mu+lam
            report.update(spowl_pi_grad_norm=report["pi_grad_norm"],bptt_pi_grad_norm=z,
                          grad_cosine_spowl_bptt=z,combined_pi_grad_norm=report["pi_grad_norm"],
                          bptt_loss=z,frac_psi_active=(active>0).float())
            return report

        # Keep the original stochastic policy update first, including its RNG.
        action, info = self.model.pi(zs,task)
        qs = self.model.Q(zs,action,task,return_type="avg",detach=True)
        self.scale.update(qs[0])
        rho = self.cfg.rho**torch.arange(len(qs),device=self.device)
        base = (-(self.cfg.entropy_coef*info["scaled_entropy"]+self.scale(qs)).mean((1,2))*rho).mean()
        cost = self.cost_values(zs.flatten(0,1),action.flatten(0,1),detach=True).mean()
        g = cost-self.model.cost_limit
        active=self.model.lagrange_multiplier+self.model.penalty_multiplier*g>0
        psi, lam, mu = lagrangian(g,self.model.lagrange_multiplier,self.model.penalty_multiplier,
                                  self.safe["lagrange_max"],self.safe["penalty_rate"])
        loss = base+psi
        params=tuple(self.model._pi.parameters())
        spowl=torch.autograd.grad(loss,params)
        bptt=self.physical_loss(obs)
        extra=torch.autograd.grad(bptt,params)
        spowl_norm=torch.stack([x.square().sum() for x in spowl]).sum().sqrt()
        bptt_norm=torch.stack([x.square().sum() for x in extra]).sum().sqrt()
        dot=torch.stack([(x*y).sum() for x,y in zip(spowl,extra)]).sum()
        cosine=dot/(spowl_norm*bptt_norm).clamp_min(1e-12)

        for p,s,b in zip(params,spowl,extra):
            p.grad=s+self.bptt_coef*b
        grad = nn.utils.clip_grad_norm_(params,self.cfg.grad_clip_norm)
        self.pi_optim.step()
        self.pi_optim.zero_grad(set_to_none=True)
        with torch.no_grad():
            self.model.lagrange_multiplier.copy_(lam)
            self.model.penalty_multiplier.copy_(mu)
            self.model.actor_update_count.add_(1)
        return dict(pi_loss=loss+self.bptt_coef*bptt,pi_unconstrained_loss=base,pi_grad_norm=grad,pi_entropy=info["entropy"],
                    pi_scaled_entropy=info["scaled_entropy"],pi_scale=self.scale.value,psi=psi,
                    augmented_lagrangian_loss=psi,constraint_violation=g,policy_predicted_cost=cost,
                    lagrange_multiplier=self.model.lagrange_multiplier.clone(),
                    penalty_multiplier=self.model.penalty_multiplier.clone(),
                    actor_update_count=self.model.actor_update_count.float(),spowl_pi_grad_norm=spowl_norm,
                    bptt_pi_grad_norm=bptt_norm,grad_cosine_spowl_bptt=cosine,combined_pi_grad_norm=grad,
                    bptt_loss=bptt,frac_psi_active=active.float())

    def _update(self,obs,action,reward,packed,task=None):
        terminated,truncated,cost = packed.split(1,dim=-1)
        # BatchedReplay draws within one episode, so a boundary can only occur
        # at the last transition. Truncation retains its real next observation.
        done = terminated.bool()|truncated.bool()
        valid = torch.cat((torch.ones_like(done[:1]),~done[:-1]),0)
        with torch.no_grad():
            next_z = self.model.encode(obs[1:],task)
            future_action,_ = self.model.pi(next_z,task)
            y = reward+self.discount*(1-terminated)*self.model.Q(next_z,future_action,task,return_type="min",target=True)
            yc = cost+self.cost_discount*(1-terminated)*self.cost_values(next_z,future_action,"target_cost_values")
        self.model.train()
        z = self.model.encode(obs[0],task)
        rollout = [z]
        for a in action.unbind(0):
            z = self.model.next(z,a,task)
            rollout.append(z)
        zs = torch.stack(rollout)
        rho = self.cfg.rho**torch.arange(self.cfg.horizon,device=self.device)
        mask = valid.squeeze(-1)

        def weighted(loss):
            per_step = torch.where(mask,loss,0).sum(-1)/mask.sum(-1).clamp_min(1)
            return (rho*per_step).mean()

        consistency = weighted((zs[1:]-next_z).square().mean(-1))
        rew = weighted(ensemble_ce(self.model.reward(zs[:-1],action,task),reward,self.cfg))
        value = weighted(ensemble_ce(self.model.Q(zs[:-1],action,task,return_type="all"),y,self.cfg).mean(0))
        term_pred = self.model.termination(zs[1:],task,unnormalized=True)
        termination = torch.where(valid,F.binary_cross_entropy_with_logits(term_pred,terminated,reduction="none"),0).sum()/valid.sum().clamp_min(1)
        instant_logits = self.predictions(zs[:-1],action,"cost_heads")
        instant = ensemble_ce(instant_logits,cost,self.cfg).mean(0)
        cost_loss = weighted(instant*torch.where(cost.squeeze(-1)>self.safe["minimal_cost"],self.safe["cost_imb_weight"],1.))
        cost_value = weighted(ensemble_ce(self.predictions(zs[:-1],action,"cost_values"),yc,self.cfg).mean(0))
        loss = (self.cfg.consistency_coef*consistency+self.cfg.reward_coef*rew+self.cfg.value_coef*value
                +self.cfg.termination_coef*termination+self.safe["cost_coef"]*cost_loss+self.safe["cvalue_coef"]*cost_value)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.model.parameters(),self.cfg.grad_clip_norm)
        self.optim.step()
        self.optim.zero_grad(set_to_none=True)
        pi = self.update_pi(zs.detach(),obs[0].detach(),task)
        self.model.soft_update_target_Q()
        self.soft_update_cost()
        self.model.eval()
        stats = dict(consistency_loss=consistency,reward_loss=rew,value_loss=value,termination_loss=termination,
                     cost_loss=cost_loss,cost_value_loss=cost_value,total_loss=loss,grad_norm=grad,
                     actual_cost=cost.mean(),cvalue_target=yc.mean(),
                     predicted_cost=math.two_hot_inv(instant_logits.detach(),self.cfg).mean(),
                     **math.termination_statistics(term_pred[-1].sigmoid(),terminated[-1]),**pi)
        return {k:v.detach().mean() for k,v in stats.items()}
