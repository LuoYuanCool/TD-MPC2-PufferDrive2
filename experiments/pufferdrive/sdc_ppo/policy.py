"""Feed-forward continuous PPO on the adapter's unmodified 1121-dimensional state."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class GaussianPolicy(nn.Module):
    def __init__(self, width, initial_log_std):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(1121, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        self.actor = nn.Linear(width, 2)
        self.critic = nn.Linear(width, 1)
        self.log_std = nn.Parameter(torch.full((2,), initial_log_std))
        for layer, gain in (
            (self.encoder[0], math.sqrt(2)),
            (self.encoder[2], math.sqrt(2)),
            (self.actor, 0.01),
            (self.critic, 1.0),
        ):
            nn.init.orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)

    def forward(self, observations):
        features = self.encoder(observations)
        return self.actor(features), self.log_std.clamp(-5, 2), self.critic(features).squeeze(-1)

    def value(self, observations):
        return self.critic(self.encoder(observations)).squeeze(-1)

    def deterministic(self, observations):
        return self.actor(self.encoder(observations)).tanh()


def draw(mean, log_std):
    return mean + torch.randn_like(mean) * log_std.exp()


def log_probability(mean, log_std, pre_tanh):
    normal = -0.5 * ((pre_tanh - mean) * (-log_std).exp()).square() - log_std - 0.5 * math.log(2 * math.pi)
    # Stable log(1 - tanh(u)^2), including actions numerically near a bound.
    jacobian = 2 * (math.log(2) - pre_tanh - F.softplus(-2 * pre_tanh))
    return (normal - jacobian).sum(dim=-1)


def update(model, optimizer, batch, cfg):
    obs, pre_tanh, old_logp, old_value, advantage, returns = batch
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    stats = torch.zeros(6, device=obs.device)
    n = len(obs)
    for _ in range(cfg["update_epochs"]):
        order = torch.randperm(n, device=obs.device)
        for idx in order.split(cfg["minibatch"]):
            mean, log_std, value = model(obs[idx])
            log_ratio = log_probability(mean, log_std, pre_tanh[idx]) - old_logp[idx]
            ratio = log_ratio.exp()
            clipped = ratio.clamp(1 - cfg["clip_ratio"], 1 + cfg["clip_ratio"])
            policy_loss = -torch.minimum(ratio * advantage[idx], clipped * advantage[idx]).mean()
            old = old_value[idx]
            value_clipped = old + (value - old).clamp(-cfg["value_clip"], cfg["value_clip"])
            target = returns[idx]
            value_loss = (
                0.5 * torch.maximum((value - target).square(), (value_clipped - target).square()).mean()
            )
            entropy = -log_probability(mean, log_std, draw(mean, log_std)).mean()
            loss = policy_loss + cfg["value_coef"] * value_loss - cfg["entropy_coef"] * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl = ((ratio - 1) - log_ratio).mean()
                clipped_fraction = (ratio != clipped).float().mean()
                stats += len(idx) * torch.stack(
                    (policy_loss, value_loss, entropy, kl, clipped_fraction, grad)
                )
    means = (stats / (cfg["update_epochs"] * n)).tolist()
    return dict(
        zip(("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "gradient_norm"), means)
    )
