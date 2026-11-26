"""Action distribution for the native Drive actor; PuffeRL still owns PPO and the LSTM."""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import pufferlib.pytorch as pt
import pufferlib.ocean.torch as ocean

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
REPO = WORKSPACE / "PufferDrive"
BASE = ROOT.parent / "ppo_baseline"
TARGET = 2_000_158_720
MILESTONES = (200_000_000, 500_000_000, 1_000_000_000, 1_500_000_000, TARGET)
DISCRETE = BASE / "checkpoints/puffer_drive_n03k555g.pt"
original_sample = pt.sample_logits
rollout_parameters = None


class Squashed:
    def __init__(self, mean, log_std):
        self.mean = mean
        self.log_std = log_std
        self.normal = torch.distributions.Normal(mean, log_std.exp(), validate_args=False)


class TanhDrive(ocean.Drive):
    def __init__(self, env, input_size=64, hidden_size=256, initial_log_std=-0.5,
                 min_log_std=-5, max_log_std=2):
        super().__init__(env, input_size=input_size, hidden_size=hidden_size)
        n = env.single_action_space.shape[0]
        self.actor = pt.layer_init(torch.nn.Linear(hidden_size, n), std=0.01)
        self.log_std = torch.nn.Parameter(torch.full((n,), initial_log_std))
        self.min_log_std, self.max_log_std = min_log_std, max_log_std

    def decode_actions(self, hidden):
        mean = self.actor(hidden)
        log_std = self.log_std.clamp(self.min_log_std, self.max_log_std)
        return Squashed(mean, log_std), self.value_fn(hidden)


# Distribution-only functions from the prior continuous PPO. No environment or trainer imports.
def draw(mean, log_std):
    return mean + torch.randn_like(mean) * log_std.exp()


def log_probability(mean, log_std, pre_tanh):
    normal = -0.5 * ((pre_tanh - mean) * (-log_std).exp()).square() - log_std - 0.5 * math.log(2 * math.pi)
    jacobian = 2 * (math.log(2) - pre_tanh - F.softplus(-2 * pre_tanh))
    return (normal - jacobian).sum(dim=-1)


def sample(logits, action=None):
    if not isinstance(logits, Squashed):
        return original_sample(logits, action)
    mean, log_std = logits.mean, logits.log_std
    if action is None:
        u = draw(mean, log_std)
    else:
        u = action.reshape_as(mean)
    logp = log_probability(mean, log_std, u)
    if action is not None:
        entropy = -log_probability(mean, log_std, draw(mean, log_std))
        return u, logp, entropy
    if rollout_parameters is not None:
        rollout_parameters.append((mean.detach(), logits.normal.scale.detach()))
        return u, logp, -logp
    return u.tanh(), logp, -logp


def install():
    ocean.TanhDrive = TanhDrive
    pt.sample_logits = sample


def config(continuous=True):
    args = json.loads((BASE / "logs/resolved-config.json").read_text())
    if continuous:
        args["env"]["action_type"] = "continuous"
        args["policy_name"] = "TanhDrive"
        args["policy"].update(initial_log_std=-0.5, min_log_std=-5, max_log_std=2)
        args["train"]["data_dir"] = str(ROOT / "checkpoints")
        args["wandb_group"] = "womd-ppo-continuous-baseline"
    return args
