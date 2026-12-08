"""Local learner variant with an isolated loss import and fused physical step."""
from importlib import util

import torch

from io05 import assets
from objective05 import Objective
from spowl_agent import lagrangian, layout_for_loading, configuration
from torch.nn.functional import log_softmax
from two_hot05 import two_hot


def safe_ensemble_ce(logits, target, cfg):
    shape = target.shape
    expected = two_hot(target.reshape(-1,1),cfg).reshape(*shape[:-1],cfg.num_bins)
    return -(log_softmax(logits,dim=-1)*expected).sum(-1)


def _local_base():
    # Import the original learner in a private namespace. Only its two-hot target
    # path is substituted. All other loss and update implementation stays upstream.
    spec = util.spec_from_file_location("fs_p1_spowl_learner", assets.SPOWL/"spowl_agent.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ensemble_ce = safe_ensemble_ce
    return module.StructuredSPOWL


class Learner(_local_base()):
    def __init__(self, cfg, layout, safety, arm, stage=0, fused=False):
        super().__init__(cfg, layout, safety)
        self.arm = arm
        self.terminal_weight = torch.tensor(float(stage),device=self.device)
        self.physical = arm in ("B","C")
        self.eval()
        if self.physical:
            self.partner=assets.frozen_partner(self.device)
            self.phys=assets.physical_model(self.device)
            step=Objective(self,self.partner,self.phys).tensor_step
            self.fused_step = torch.compile(step,fullgraph=True,dynamic=False,
                              options={"triton.cudagraphs":False}) if fused else step

    def eval(self):
        self.model.eval()

    def update_batch(self,data,action,reward,labels,task=None):
        if self.physical:
            if "first_lifecycle" not in data.keys():
                raise ValueError("Received legacy Replay without first_lifecycle")
            self.history_payload = tuple(data[k][0] for k in ("obs","partner_history","partner_has",
                                         "prev_action","has_prev","first_lifecycle"))
        return self._update(data["obs"],action,reward,labels,task)

    def update_pi(self,zs,task):
        if not self.physical:
            return super().update_pi(zs,task)
        obj=Objective(self,self.partner,self.phys)
        obj.tensor_step = self.fused_step
        terms,*_ = obj.terms(*self.history_payload,self.cfg.horizon,None,self.arm=="B")
        weight = self.terminal_weight
        returns = terms[:-1,0].sum(0) + weight*terms[-1,0]
        with torch.no_grad():
            self.scale.update(returns.detach().unsqueeze(-1))
        scale = self.scale.value.detach().clone().squeeze()
        loss,channels,_ = obj.loss(terms,scale,weight)
        violation = terms[:,2].sum(0).mean()-obj.d_c
        psi,lam,mu = lagrangian(violation,obj.lambda_,obj.mu,self.safe["lagrange_max"],self.safe["penalty_rate"])
        params = tuple(self.model._pi.parameters())
        for p,g in zip(params,torch.autograd.grad(loss,params),strict=True):
            p.grad=g
        grad=torch.nn.utils.clip_grad_norm_(params,self.cfg.grad_clip_norm)
        self.pi_optim.step()
        self.pi_optim.zero_grad(set_to_none=True)
        with torch.no_grad():
            self.model.lagrange_multiplier.copy_(torch.where(weight>0,lam,obj.lambda_))
            self.model.penalty_multiplier.copy_(torch.where(weight>0,mu,obj.mu))
            self.model.actor_update_count.add_(1)
        return dict(pi_loss=loss,pi_grad_norm=grad,pi_scale=scale,phi_AL=weight*psi,
                    constraint_violation=violation,window_cost=terms[:-1,2].sum(0).mean(),
                    tail_cost=terms[-1,2].mean(),frac_psi_active=(obj.lambda_+obj.mu*violation>0).float(),
                    lagrange_multiplier=self.model.lagrange_multiplier,penalty_multiplier=self.model.penalty_multiplier)
