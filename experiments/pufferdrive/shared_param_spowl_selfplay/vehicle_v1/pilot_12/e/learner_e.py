"""E uses the same A rollout. Change only the entropy term of the actor loss."""
import math
import torch
import torch.nn.functional as F
from model11 import Learner, cv12_model
from C_v11.imagination import fixed_dynamics, masked_mean, valid_actor_states, task_scores
from learner12 import rollout12


def action_entropy(u, gaussian_logp):
    # log(1 - tanh(u)^2), stable even when float32 tanh has rounded to +/-1.
    logdet = 2 * (math.log(2.) - u - F.softplus(-2*u))
    return logdet.sum(-1, keepdim=True) - gaussian_logp


def sample_e(model, z):
    dist = cv12_model.v9.math
    mu, raw = model._pi(z).chunk(2, dim=-1)
    logstd = dist.log_std(raw, model.log_std_min, model.log_std_dif)
    eps = torch.randn_like(mu)
    u = mu + eps * logstd.exp()
    entropy = action_entropy(u, dist.gaussian_logprob(eps, logstd))
    return u.tanh(), dict(entropy=entropy, scaled_entropy=entropy * mu.shape[-1])


class LearnerE(Learner):
    def __init__(self, ag, cal, spec, readout):
        super().__init__(ag, cal, spec, readout)
        assert self.h == 3 and self.which == (True, True) and spec['group'] == 'E'
        assert not ag.cfg.multitask

    def objectives(self, z, packed, *, both=False, update_scale=True, horizon=3):
        assert horizon == 3
        ag = self.agent
        valid = valid_actor_states(packed[..., :1].bool() | packed[..., 3:4].bool())
        clean = torch.cat([packed[..., 5:6], packed[-1:, :, 8:9]], 0)
        amplitude = packed[:1, :, 6:7]
        z = torch.where(valid, z.detach(), 0.)
        a, info = sample_e(ag.model, z)
        with torch.no_grad():
            drive = ag.model.Q(z, a, None, return_type='avg', detach=True)
            sg, ps, _ = task_scores(ag, z, a)
            goal = clean * amplitude * sg
            if update_scale:
                ag.scale.update((drive + goal)[0])
        eps = [torch.randn_like(a) for _ in range(horizon)]

        def path(full):
            return rollout12(ag, self.online.read, z, a, eps, clean, valid, full, 'A')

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
