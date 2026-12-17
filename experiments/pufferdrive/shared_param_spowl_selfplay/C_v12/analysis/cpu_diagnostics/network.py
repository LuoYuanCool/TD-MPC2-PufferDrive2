"""Frozen online C_v12 modules. No agent/trainer or environment imports.

The historical agent and RunningScale constructors allocate CUDA resources.
Use the original TD-MPC2 layer implementations, policy, dynamics call, Q draw
and C_v11 readouts on CPU. Only the structured input and clock wrappers and
head decoders need local equivalents. All state copies are small online tensors.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(_ROOT.parents[2] / 'tdmpc2'), str(_ROOT)]
try:
    from common import layers, math
    from common.world_model import WorldModel
    from C_v11.readout import load_for_eval
finally:
    del sys.path[:2]


PHYSICAL = 512
EMBED = 32
LATENT = PHYSICAL + EMBED


class PhysicalEncoder(nn.Module):
    """StructuredStateEncoder with ocean.torch.Drive.encode_observations."""

    def __init__(self, cfg, layout):
        super().__init__()
        self.layout = layout

        def entity(n):
            return nn.Sequential(nn.Linear(n, 64), nn.LayerNorm(64), nn.Linear(64, 64))

        self.ego_encoder = entity(layout.ego_features)
        self.road_encoder = entity(layout.road_features + 6)
        self.partner_encoder = entity(layout.partner_features)
        self.shared_embedding = nn.Sequential(nn.GELU(), nn.Linear(192, 256))
        self.projection = layers.NormedLinear(256, PHYSICAL, act=layers.SimNorm(cfg))

    def forward(self, obs):
        m = self.layout
        ego, partner, road = obs.reshape(-1, m.obs_dim).split(
            (m.ego_features, m.max_partner_objects * m.partner_features,
             m.max_road_objects * m.road_features), -1)
        partner = partner.view(-1, m.max_partner_objects, m.partner_features)
        road = road.view(-1, m.max_road_objects, m.road_features)
        road = torch.cat((road[..., :-1], F.one_hot(road[..., -1].long(), 7)), -1)
        # The deployed encoder pools over every slot, including padded ones.
        h = torch.cat((self.ego_encoder(ego), self.road_encoder(road).max(1).values,
                       self.partner_encoder(partner).max(1).values), -1)
        return self.projection(F.relu(self.shared_embedding(h))).view(*obs.shape[:-1], PHYSICAL)


class TaskEncoder(nn.Module):
    """C_v6.cv6_model.TaskEncoder with analytic remaining time in the final slot."""

    def __init__(self, cfg, layout):
        super().__init__()
        self.physical = PhysicalEncoder(cfg, layout)
        self.behavior = nn.Sequential(nn.Linear(4, EMBED), nn.Mish(), nn.Linear(EMBED, EMBED - 1))
        self.register_buffer('half_range', torch.empty(3))

    def forward(self, obs):
        native, prefs, tau, b = obs.split((self.physical.layout.obs_dim, 3, 1, 1), -1)
        cond = torch.cat(((prefs - 1.) / self.half_range, b), -1)
        return torch.cat((self.physical(native), self.behavior(cond), tau), -1)


class ClockDynamics(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.physical = layers.mlp(LATENT + 2, [cfg.mlp_dim] * 2, PHYSICAL, act=layers.SimNorm(cfg))
        self.steps = cfg.episode_length

    def forward(self, x):
        static = x[..., PHYSICAL:LATENT-1]
        tau = (x[..., LATENT-1:LATENT] - 1. / self.steps).clamp_min(0.)
        tau = torch.where(tau <= .5 / self.steps, 0., tau)
        return torch.cat((self.physical(x), static, tau), -1)


class Ensemble(nn.ModuleList):
    """Load each real member from the stacked params, excluding meta placeholders."""

    def __init__(self, state, name, cfg, nout):
        super().__init__()
        for i in range(cfg.num_q):
            member = layers.mlp(LATENT + 2, [cfg.mlp_dim] * 2, nout)
            member.load_state_dict({k: state[f'{name}.params.{k}'][i] for k in member.state_dict()})
            self.append(member)

    def forward(self, x):
        return torch.stack([member(x) for member in self], 0)


class OnlineModel(nn.Module):
    # Frozen parameters let both detach paths use the same Q ensemble.
    encode, next, pi, Q = WorldModel.encode, WorldModel.next, WorldModel.pi, WorldModel.Q

    @property
    def _detach_Qs(self):
        return self._Qs

    def __init__(self, state, cfg, layout):
        super().__init__()
        self.cfg = cfg
        self._encoder = nn.ModuleDict({'state': TaskEncoder(cfg, layout)})
        self._dynamics = ClockDynamics(cfg)
        self._pi = layers.mlp(LATENT, [cfg.mlp_dim] * 2, 2 * cfg.action_dim)
        for name in ('log_std_min', 'log_std_dif', 'lagrange_multiplier'):
            self.register_buffer(name, torch.empty_like(state[name]))
        self.load_state_dict({k: state[k] for k in self.state_dict()})
        self.task_values = Ensemble(state, 'task_values', cfg, 93)
        self.cost_values = Ensemble(state, 'cost_values', cfg, 102)
        self._Qs = Ensemble(state, '_Qs', cfg, cfg.num_bins)


class ReadOnlyScale(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.register_buffer('value', state['value'].detach().clone())

    def forward(self, x):
        return x / self.value


class FrozenAgent:
    def __init__(self, saved):
        spec = saved['spec']
        cfg = self.cfg = SimpleNamespace(**saved['runtime']['algorithm'])
        layout = SimpleNamespace(**saved['native_layout'])
        assert (layout.obs_dim, layout.action_dim, cfg.multitask) == (1121, 2, False)
        assert (cfg.latent_dim, cfg.task_dim, cfg.episode_length, cfg.num_q) == (512, 32, 90, 5)
        assert (spec['output_classes'], spec['mode'], spec['safety']['members']) == (93, 'fixed_length', 5)
        self.device = torch.device('cpu')
        self.mode = spec['mode']
        self.factor = spec['factorized']
        self.bins = torch.arange(93)
        self.goal_weights = spec['gamma_goal'] ** self.bins[:90].float()
        self.support = torch.linspace(0., spec['safety']['max'], spec['safety']['bins'])
        self.scale = ReadOnlyScale(saved['scale']).eval()
        self.model = OnlineModel(saved['model'], cfg, layout).eval().requires_grad_(False)

    def predictions(self, z, action, kind, *, detach=False):
        # Members are always frozen. Preserve derivatives through both inputs.
        return getattr(self.model, kind)(torch.cat((z, action), -1))

    def before_deadline(self, z):
        return z[..., -1:] > .5 / self.cfg.episode_length


def task_scores(ag, z, a):
    """C_v8 fixed-length decoding. Classes 90/91 are incidents, 92 is timeout."""
    logits = ag.predictions(z, a, 'task_values', detach=True)
    remaining = (z[..., -1:] * 90).round()
    legal = (ag.bins < remaining) | (ag.bins >= 90)
    p = logits.masked_fill(~legal, -torch.inf).softmax(-1).mean(0)
    safe = p[..., :90]
    return (safe * ag.goal_weights).sum(-1, keepdim=True), safe.sum(-1, keepdim=True), p


def safety_members(ag, z, a, target=False, detach=False):
    """C_v9 probability and conditional magnitude, member dimension first."""
    assert not target
    logits = ag.predictions(z, a, 'cost_values', detach=detach)
    p = logits[..., :1].sigmoid()
    x = (logits[..., 1:].softmax(-1) * ag.support).sum(-1, keepdim=True)
    return p, x, p * x if ag.factor else x


def risks(ag, z, a):
    p_task = task_scores(ag, z, a)[2][..., 90:92].sum(-1)
    logits = ag.predictions(z, a, 'cost_values', detach=True)
    p_cost = logits[..., :1].sigmoid().mean(0).squeeze(-1)
    return p_task, p_cost


def actor(ag, z):
    """Default tanh mean, without sampling any noise."""
    return ag.model._pi(z).chunk(2, -1)[0].tanh()


def build(saved):
    """Input must be CPU-mapped. Constructions never advance the caller's RNG."""
    assert saved['model']['_pi.0.weight'].device.type == 'cpu'
    with torch.random.fork_rng(devices=[]):
        ag = FrozenAgent(saved)
        state = saved.get('readout')
        if state is not None:
            assert state['updates'] == saved['gradient_updates']
        read = load_for_eval(state, ag.device) if state is not None else None
    return ag, read
