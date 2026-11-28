"""Structured TD-MPC2 with SPOWL's cost ensembles and constrained actor update."""
from copy import deepcopy
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent/"native_multiagent_ddr_v1_struct_enc_10m"
sys.path.insert(0, str(BASE))
from structured_agent import (BatchedTDMPC2, StructuredStateEncoder, configuration as base_configuration,
                              init, layers, OmegaConf, atomic_json, read, cfg_to_dataclass, initialize,
                              DenseBatch, MILESTONES, layout_of, layout_for_loading)
from common import math
from trainer.pufferdrive import BatchedReplay
from spowl_planning import SafePlanning

VERSION = "structured-spowl-v1"
MODES = ("actor_only", "reward_mppi", "full_spowl")
TELEMETRY = ("no_improvement", "improvement", "num_valid_policy_prior", "num_nonfinite_candidates",
             "reward_ci_low", "reward_ci_high", "cost_ci_low", "cost_ci_high", "plan_accepted",
             "plan_rejected", "policy_fallback", "numeric_failure", "local_cost")


def configuration():
    _, base = base_configuration()
    safety = OmegaConf.to_container(OmegaConf.load(ROOT/"configs/config.yaml"))
    budget = read(ROOT/"configs/cost-budget.json")
    assert (safety["cost_limit"],safety["cost_discount"]) == (budget["cost_limit"],budget["gamma_cost"])
    for k in ("horizon","num_pi_trajs","num_samples","num_elites","iterations","temperature","min_std","max_std"):
        assert base[k]==safety["planning"][k]
    assert base["vmin"]==-10 and base["vmax"]==10 and base["num_bins"]==101
    cfg = cfg_to_dataclass(OmegaConf.create(base | dict(work_dir=str(ROOT),drive_output=str(ROOT))))
    return cfg, safety


class CostReplay(BatchedReplay):
    def add(self, td):
        e, term, trunc = td["event"], td["terminated"], td["truncated"]
        if not ((e<=2).all() and e[0]==0 and term[0].isnan()
                and not (term[1:-1].bool()|trunc[1:-1]).any() and (term[-1].bool()|trunc[-1])):
            raise ValueError("Invalid native event or replay boundary")
        cost = ((e==1)|(e==2)).float()
        cost[0] = float("nan")
        td["cost"] = cost
        super().add(td)

    def _prepare_batch(self, td):
        obs, action, reward, term, _ = super()._prepare_batch(td)
        samples = td["cost"][1:].to(obs.device,non_blocking=True)
        trunc = td["truncated"][1:].to(obs.device,non_blocking=True)
        # The unchanged CUDA update wrapper transports a single label tensor.
        return obs, action, reward, torch.stack((term.squeeze(-1),trunc.float(),samples),-1), None


def cost_network(cfg):
    module = layers.mlp(cfg.latent_dim+cfg.action_dim, [cfg.mlp_dim]*2, cfg.num_bins)
    for layer in module[:-1]:
        layer.apply(init.weight_init)
    with torch.no_grad():
        module[-1].weight.zero_()
    return module


def ensemble_ce(logits, target, cfg):
    shape = target.shape
    expected = math.two_hot(target.reshape(-1,1),cfg).reshape(*shape[:-1],cfg.num_bins)
    return -(F.log_softmax(logits,dim=-1)*expected).sum(-1)


def lagrangian(g, lam, mu, maximum=10., rate=5e-6):
    eta = lam+mu*g
    psi = torch.where(eta>0,lam*g+.5*mu*g.square(),-lam.square()/(2*mu))
    return psi, eta.detach().clamp(0,maximum), (mu*(1+rate)).maximum(mu).clamp_max(1.)


class StructuredSPOWL(SafePlanning, BatchedTDMPC2):
    def __init__(self,cfg,driver,safety):
        super().__init__(cfg,cfg.drive_envs)
        self.safe = safety
        self.cost_discount = safety["cost_discount"]
        flat = self.model._encoder["state"]
        with torch.random.fork_rng(devices=[]):
            encoder = StructuredStateEncoder(driver,flat[-1]).to(self.device)
        self.model._encoder["state"] = encoder
        self.optim.param_groups[0]["params"] = list(encoder.parameters())
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(910000+cfg.seed)
            self.model.cost_heads = layers.Ensemble([cost_network(cfg) for _ in range(safety["num_c"])]).to(self.device)
            self.model.cost_values = layers.Ensemble([cost_network(cfg) for _ in range(safety["num_c"])]).to(self.device)
        self.model.target_cost_values = deepcopy(self.model.cost_values).requires_grad_(False)
        self.optim.add_param_group(dict(params=list(self.model.cost_heads.parameters())+
                                             list(self.model.cost_values.parameters())))
        for name,value in (("lagrange_multiplier",safety["lagrange_multiplier_init"]),
                           ("penalty_multiplier",safety["penalty_multiplier_init"]),
                           ("cost_limit",safety["cost_limit"]),
                           ("actor_update_count",0)):
            self.model.register_buffer(name,torch.tensor(value,device=self.device))
        self.model.eval()
        if cfg.compile:
            self.batch_plan = torch.compile(self._plan_batch,options={"triton.cudagraphs":False})
            self.imagine = torch.compile(self.imagine,options={"triton.cudagraphs":False})

    def predictions(self,z,action,kind,*,detach=False):
        net = getattr(self.model,kind)
        x = torch.cat((z,action),-1)
        if detach:
            return torch.vmap(net._call,(0,None),randomness="different")(net.params.data,x)
        return net(x)

    def cost_values(self,z,action,kind="cost_values",*,aggregation="avg",detach=False):
        values = math.two_hot_inv(self.predictions(z,action,kind,detach=detach),self.cfg)
        if aggregation=="max":
            return values.amax(0)
        if aggregation=="all":
            return values
        return values.mean(0)

    def update_pi(self,zs,task):
        action, info = self.model.pi(zs,task)
        qs = self.model.Q(zs,action,task,return_type="avg",detach=True)
        self.scale.update(qs[0])
        rho = self.cfg.rho**torch.arange(len(qs),device=self.device)
        base = (-(self.cfg.entropy_coef*info["scaled_entropy"]+self.scale(qs)).mean((1,2))*rho).mean()
        cost = self.cost_values(zs.flatten(0,1),action.flatten(0,1),detach=True).mean()
        g = cost-self.model.cost_limit
        psi, lam, mu = lagrangian(g,self.model.lagrange_multiplier,self.model.penalty_multiplier,
                                  self.safe["lagrange_max"],self.safe["penalty_rate"])
        loss = base+psi
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.model._pi.parameters(),self.cfg.grad_clip_norm)
        self.pi_optim.step()
        self.pi_optim.zero_grad(set_to_none=True)
        with torch.no_grad():
            self.model.lagrange_multiplier.copy_(lam)
            self.model.penalty_multiplier.copy_(mu)
            self.model.actor_update_count.add_(1)
        return dict(pi_loss=loss,pi_unconstrained_loss=base,pi_grad_norm=grad,pi_entropy=info["entropy"],
                    pi_scaled_entropy=info["scaled_entropy"],pi_scale=self.scale.value,psi=psi,
                    augmented_lagrangian_loss=psi,constraint_violation=g,policy_predicted_cost=cost,
                    lagrange_multiplier=self.model.lagrange_multiplier.clone(),
                    penalty_multiplier=self.model.penalty_multiplier.clone(),
                    actor_update_count=self.model.actor_update_count.float())

    @torch.no_grad()
    def soft_update_cost(self):
        self.model.target_cost_values.params.lerp_(self.model.cost_values.params.data,self.cfg.tau)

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
        pi = self.update_pi(zs.detach(),task)
        self.model.soft_update_target_Q()
        self.soft_update_cost()
        self.model.eval()
        stats = dict(consistency_loss=consistency,reward_loss=rew,value_loss=value,termination_loss=termination,
                     cost_loss=cost_loss,cost_value_loss=cost_value,total_loss=loss,grad_norm=grad,
                     actual_cost=cost.mean(),cvalue_target=yc.mean(),
                     predicted_cost=math.two_hot_inv(instant_logits.detach(),self.cfg).mean(),
                     **math.termination_statistics(term_pred[-1].sigmoid(),terminated[-1]),**pi)
        return {k:v.detach().mean() for k,v in stats.items()}
