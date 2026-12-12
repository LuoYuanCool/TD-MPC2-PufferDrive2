"""Reward-only Actor update, retaining C_v3-A's world-model and both Cost ensembles."""
import torch
from torch.nn.utils import clip_grad_norm_

from train_cv2 import CV2PIDLearner


class NoActorCostLearner(CV2PIDLearner):
    def update(self, batch_tuple, k, *, compute_grad_diag=False):
        ag = self.agent
        obs, action, reward, packed, task = batch_tuple
        torch.compiler.cudagraph_mark_step_begin()
        zs, wm_stats = self._wm_update_captured(obs, action, reward, packed, task)
        ag.model.train()
        action_pi, info = ag.model.pi(zs, task)
        qs = ag.model.Q(zs, action_pi, task, return_type="avg", detach=True)
        ag.scale.update(qs[0])
        reward_loss = (-(ag.cfg.entropy_coef * info["scaled_entropy"] + ag.scale(qs)).mean((1, 2)) * self._rho_pi).mean()

        # On ordinary steps CostValue only measures the policy's cost, outside the Actor graph.
        with torch.set_grad_enabled(compute_grad_diag):
            cost = ag.cost_values(zs.flatten(0, 1), action_pi.flatten(0, 1), detach=True).mean()
        grad_diag = None
        if compute_grad_diag:
            gr = torch.autograd.grad(reward_loss, self.pi_params, retain_graph=True)
            gc = torch.autograd.grad(cost, self.pi_params, retain_graph=True)
            gr = torch.cat([g.detach().reshape(-1).double() for g in gr])
            gc = torch.cat([g.detach().reshape(-1).double() for g in gc])
            nr, nc = gr.norm(), gc.norm()
            grad_diag = dict(g_R=nr.item(), g_C_raw=nc.item(), g_C_weighted=0., grad_ratio_rho_g=0.,
                             cos_gR_gC=(gr.dot(gc)/(nr*nc).clamp_min(1e-16)).item())
        elif cost.requires_grad:
            raise RuntimeError("B2 non-diagnostic CostValue retained an Actor graph")
        pid_info = self.pid.step(float(cost.detach()), k)
        pid_info["shadow_lam_k"] = pid_info["lam_k"]
        pid_info["lam_k"] = 0.0
        reward_loss.backward()
        pi_grad = clip_grad_norm_(self.pi_params, ag.cfg.grad_clip_norm)
        ag.pi_optim.step()
        ag.pi_optim.zero_grad(set_to_none=True)
        with torch.no_grad():
            ag.model.actor_update_count.add_(1)
            ag.model.lagrange_multiplier.zero_()
        ag.model.soft_update_target_Q()
        ag.soft_update_cost()
        ag.model.eval()
        return dict(**wm_stats, pi_loss=reward_loss.detach(), pi_unconstrained_loss=reward_loss.detach(),
                    pi_grad_norm=pi_grad.detach(), pi_entropy=info["entropy"].detach().mean(),
                    pi_scaled_entropy=info["scaled_entropy"].detach().mean(), pi_scale=ag.scale.value.detach().mean(),
                    policy_predicted_cost=cost.detach(), actor_update_count=ag.model.actor_update_count.detach().float(),
                    **pid_info), grad_diag
