"""Time-resolved physical objective with an explicit map lifecycle input."""
import torch
from segmented import Segmented, W_GEO
from spowl_agent import lagrangian


def absorb(alive, can_absorb, reaches_goal):
    hit = can_absorb & reaches_goal
    return (alive & ~hit).detach(), (can_absorb & ~reaches_goal).detach()


class Objective(Segmented):
    def tensor_step(self, x, action, past, has, mover, previous, has_prev):
        post, velocity, history, available = self.physical_step(x, action, past, has, mover)
        reward, geo = self.phys.costs(x, post, action, previous, has_prev, velocity)
        return post, history, available, reward, geo

    def terms(self, x, hist, has, previous, has_prev, first_lifecycle, horizon, eps, detached):
        if first_lifecycle is None:
            raise ValueError("Physical Actor requires an explicit first_lifecycle label")
        if first_lifecycle.shape != x.shape[:-1] or first_lifecycle.dtype != torch.bool:
            raise ValueError("Invalid shape or dtype for first_lifecycle")
        past, eff, mover = self.P1_initial(x, hist, has, torch.zeros_like(has))
        alive = torch.ones_like(first_lifecycle)
        can_absorb = first_lifecycle
        paths, masks, actions = [x], [alive], []
        rows = []
        for t in range(horizon + 1):
            z = self.Encoder_frozen_params(x)
            a, entropy, _, _ = self.policy(z, None if eps is None else eps[t])
            actions.append(a)
            reg = -self.cfg.entropy_coef * entropy / (horizon + 1)
            if t == horizon:
                q = self.gr**t * torch.where(alive, self.Q_frozen_params(z, a), 0.)
                cost = self.gc**t * torch.where(alive, self.CostValues_frozen_params(z, a), 0.)
                rows.append((q, torch.zeros_like(q), cost, reg))
                break
            post, next_past, next_eff, reward, geo = self.tensor_step(x, a, past, eff, mover, previous, has_prev)
            cost = self.CostHeads_frozen_params(z, a)
            rows.append((self.gr**t * torch.where(alive, reward, 0.),
                         self.gc**t * torch.where(alive, geo, 0.),
                         self.gc**t * torch.where(alive, cost, 0.), reg))
            alive, can_absorb = absorb(alive, can_absorb, self.phys.goal(post))
            paths.append(post)
            masks.append(alive)
            x, past, previous = (post.detach(), next_past.detach(), a.detach()) if detached else (post, next_past, a)
            eff, has_prev = next_eff, torch.ones_like(has_prev)
        return torch.stack([torch.stack(row) for row in rows]), torch.stack(paths), torch.stack(masks), torch.stack(actions)

    def loss(self, terms, scale, weight=1., kappa=None):
        means = terms.mean(-1)
        q_path, geo_path, cost_path, entropy_path = means.unbind(dim=-1)
        reward = torch.cat((-q_path[:-1] / scale, (-weight * q_path[-1] / scale).reshape(1)))
        geo = W_GEO * geo_path / scale
        g = cost_path.sum() - self.d_c
        psi, _, _ = lagrangian(g, self.lambda_, self.mu)
        if kappa is None:
            kappa = (weight * (self.lambda_ + self.mu * g).clamp_min(0)).detach()
        channels = torch.stack((reward, geo, kappa * cost_path, entropy_path), dim=-1)
        total = reward.sum() + geo.sum() + weight * psi + entropy_path.sum()
        return total, channels, kappa
