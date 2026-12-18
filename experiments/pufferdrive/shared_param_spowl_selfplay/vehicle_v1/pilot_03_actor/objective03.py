"""Only R1 extends D. Reuse its sampled action, H3 rollout and PID/Adam update."""
import torch
from C_v11.imagination import fixed_dynamics, rollout, task_scores, valid_actor_states, masked_mean


def objectives(self, z, packed, *, both=False, update_scale=True, horizon=3):
    ag = self.agent
    assert horizon == self.h == 3 and self.which == (True, True)
    valid = valid_actor_states(packed[..., :1].bool() | packed[..., 3:4].bool())
    clean = torch.cat((packed[..., 5:6], packed[-1:, :, 8:9]), dim=0)
    amplitude = packed[:1, :, 6:7]
    z = torch.where(valid, z.detach(), 0.)
    a, info = ag.model.pi(z, None)
    with torch.no_grad():
        drive = ag.model.Q(z, a, None, return_type='avg', detach=True)
    # Same local task query as D, except the action remains connected.
    with torch.enable_grad():
        sg, p_ok, _ = task_scores(ag, z, a)
        active = valid & clean.bool() & ag.before_deadline(z)
        assert active.shape == p_ok.shape == (4, z.size(1), 1)
        aux = -torch.where(active, p_ok, 0.).sum() / active.sum().clamp_min(1)
    with torch.no_grad():
        goal = clean * amplitude * sg
        if update_scale:
            ag.scale.update((drive + goal)[0])
    if getattr(self, 'aux_probe', None) is not None:
        self.aux_probe(aux, active, a)
    eps = [torch.randn_like(a) for _ in range(horizon)]

    def path(full):
        return rollout(ag, self.online.read, z, a, eps, clean, valid, full)

    def losses(d, t, p):
        obj = ag.cfg.entropy_coef * info['scaled_entropy'] + ag.scale(d + amplitude * t)
        reward = -(masked_mean(obj, valid, (1, 2)) * self._rho_pi).mean()
        return reward + self.alpha03 * aux, masked_mean(p, valid) / self.pid.scale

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
    return selected, pairs, full, (valid, a, info, drive, goal, p_ok.detach()), ((stop, full) if both else None)
