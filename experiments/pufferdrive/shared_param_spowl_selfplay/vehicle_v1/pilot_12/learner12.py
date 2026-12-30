"""Pilot12. Only the Actor's H=3 process/arrival objective changes."""
import torch

from model11 import Learner
from C_v11.imagination import (sampled_action, fixed_dynamics, masked_mean, valid_actor_states,
                              task_scores, safety_members)


def integrate12(steps, start, clean, tail, group):
    """Original first-accident and deadline masks. Preserve the forward value for B and C."""
    u = start.float()
    w = u * clean
    jd = jt = jp = torch.zeros_like(u)
    gamma_t = 1. if group == 'D' else .99
    for h, (r, event, alive) in enumerate(steps):
        pn, pg, pc, pb = event.split(1, -1)
        jd = jd + (.95 ** h) * u * r
        jt = jt + (gamma_t ** h) * w * pg
        jp = jp + w * (pc + pb)
        u = u * (pn + pc) * alive
        w = w * pn * alive
    drive, arrival, risk = tail()
    end = (.95 ** 3) * u * drive
    if group == 'C':
        # Scale the *whole* tail gradient, including survival through all three steps.
        end = end - .5 * (end - end.detach())
    jd = jd + end
    if group == 'B':
        # The mask is fixed at the real start state, before the sampled action.
        jd = jd - .5 * clean * (jd - jd.detach())
    return jd, jt + (gamma_t ** 3) * w * arrival, jp + w * risk


def rollout12(ag, read, z0, a0, noise, clean, valid, full, group):
    z, a = z0, a0
    def steps():
        nonlocal z, a
        for eps in noise:
            r, event = read(z, a)
            nxt = ag.model.next(z, a, None)
            z = nxt if full else nxt.detach()
            alive = ag.before_deadline(z)
            z = torch.where(alive, z, 0.)
            a = sampled_action(ag.model, z, eps)
            yield r, event, alive

    def tail():
        q = ag.model.Q(z, a, None, return_type='avg', detach=True)
        scores = task_scores(ag, z, a)
        risk = safety_members(ag, z, a, detach=True)[0].mean(0)
        return q, scores[1 if group == 'D' else 0], risk

    return integrate12(steps(), valid & ag.before_deadline(z0), clean, tail, group)


class Learner12(Learner):
    """Inherit all world model, replay, entropy, optimizer, PID, and RNG handling."""
    def __init__(self, ag, cal, spec, readout):
        super().__init__(ag, cal, spec, readout)
        self.arm = spec['group']
        assert self.h == 3 and self.which == (True, True) and self.arm in ('A','B','C','D')

    def objectives(self, z, packed, *, both=False, update_scale=True, horizon=3):
        assert horizon == 3
        ag = self.agent
        valid = valid_actor_states(packed[..., :1].bool() | packed[..., 3:4].bool())
        clean = torch.cat([packed[..., 5:6], packed[-1:, :, 8:9]], 0)
        amplitude = packed[:1, :, 6:7]
        z = torch.where(valid, z.detach(), 0.)
        a, info = ag.model.pi(z, None)
        with torch.no_grad():
            drive = ag.model.Q(z, a, None, return_type='avg', detach=True)
            sg, ps, _ = task_scores(ag, z, a)
            goal = clean * amplitude * (ps if self.arm == 'D' else sg)
            if update_scale:
                ag.scale.update((drive + goal)[0])
        eps = [torch.randn_like(a) for _ in range(horizon)]

        def path(full):
            return rollout12(ag, self.online.read, z, a, eps, clean, valid, full, self.arm)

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
