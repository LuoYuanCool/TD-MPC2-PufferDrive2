"""Pilot11. Load the existing native bindings read-only, one traffic mode per process."""
from dataclasses import replace
import os
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
SELFPLAY = ROOT.parents[1]
sys.path.insert(0, str(SELFPLAY))
import common_sp
# run.sh sets all cache directories inside this experiment.
common_sp.ensure_cache_env = lambda: {}
if os.environ.get('P11_WOMD') == '1':
    sys.path.insert(0, str(ROOT.parent / 'pilot_05_ego'))
    import build05
    build05.compile_native = lambda: None
    import env05 as env
else:
    from vehicle_v1 import build_vehicle
    build_vehicle.compile_native = lambda: None
    from vehicle_v1 import env

VehicleEnv = env.VehicleEnv
bridge = env.BUILD / 'ddr_bridge_all.so'
assert bridge.is_file()
env._private_bridge.__globals__.update(BUILD=ROOT/'cache', _compile=lambda: bridge)
sys.path.insert(0, str(SELFPLAY / 'C_v12'))
import cv12_model
from cv12_model import cv4, B_P, Collector, policy_actions
from C_v12.learner import Learner
env.install()
sys.path.insert(0, str(ROOT))
from memory11 import History, K


class TemporalEncoder(nn.Module):
    """Recompute the same causal K-frame hidden state online and in replay."""
    def __init__(self, spatial):
        super().__init__()
        self.spatial = spatial
        self.cell = nn.GRUCell(256 + 2, 128)
        self.delta = nn.Linear(128, 256, bias=False)

    def forward(self, observation):
        seq = observation.reshape(-1, K, 1129)
        enc = self.spatial
        feat = enc.physical.encode_observations(seq[..., :1121].reshape(-1, 1121))
        feat = feat.reshape(-1, K, 256)
        x = torch.cat((feat, seq[..., 1126:1128]), -1)
        h = x.new_zeros(x.shape[0], 128)
        for j in range(K):
            h = self.cell(x[:, j], h) * seq[:, j, -1:]
        physical = enc.physical.projection(feat[:, -1] + self.delta(h))
        prefs, tau, b = seq[:, -1, 1121:1126].split((3, 1, 1), -1)
        condition = torch.cat(((prefs - 1.) / enc.half_range, b), -1)
        return torch.cat((physical, enc.behavior(condition), tau), -1).reshape(*observation.shape[:-1], 544)


def create_agent(layout, spec, compile_flag=True):
    seed = spec['seed']
    ag, cfg, safety = cv12_model.create_agent(layout, 'D', seed, compile_flag)
    ag.cfg = cfg = replace(cfg, work_dir=str(ROOT), drive_output=str(ROOT))
    ag.awm = spec['awm']
    # Isolate initialization from policy sampling and from the other factor.
    with torch.random.fork_rng(devices=[]):
        if spec['gru']:
            torch.random.default_generator.manual_seed(210000 + seed)
            enc = TemporalEncoder(ag.model._encoder['state']).to(ag.device)
            ag.model._encoder['state'] = enc
            ag.optim.param_groups[0]['params'] = list(enc.parameters())
        if ag.awm:
            torch.random.default_generator.manual_seed(220000 + seed)
            # Keep the original 546 columns; add two action slots and a horizon code.
            layer = ag.model._dynamics.physical[0]
            old = layer.weight
            assert old.size(1) == 546
            extra = torch.randn(old.size(0), 7) * old.detach().std().item()
            layer.weight = nn.Parameter(torch.cat([old.detach(), extra.to(old)], dim=1))
            layer.in_features += 7
            for group in ag.optim.param_groups:
                group['params'] = [layer.weight if p is old else p for p in group['params']]
    ag.model.eval()
    params = [id(p) for opt in (ag.optim, ag.pi_optim) for g in opt.param_groups for p in g['params']]
    assert len(params) == len(set(params)) and set(params) == {
        id(p) for p in ag.model.parameters() if p.requires_grad and not p.is_meta}
    return ag, cfg, safety


def predict(ag, z0, prefix):
    """Direct k-step physical prediction. Zero actions are distinct from padding."""
    if not ag.awm:
        z = z0
        for a in prefix:
            z = ag.model.next(z, a, None)
        return z
    k = len(prefix)
    pad = torch.zeros_like(prefix[0])
    flag = pad[..., :1]
    code = [torch.ones_like(flag) if j == k else flag for j in (1, 2, 3)]
    features = torch.cat([z0, *prefix, *([pad] * (3-k)), *code], -1)
    dyn = ag.model._dynamics
    tau = z0[..., -1:]
    for _ in prefix:
        tau = cv12_model.v9.v6.tick(tau, dyn.total_steps)
    return torch.cat((dyn.physical(features), z0[..., 512:543], tau), -1)


def load_model(path):
    saved = torch.load(path, weights_only=False, mmap=True, map_location='cpu')
    cv4.base.enforce_strict_fp32(saved['spec']['eval_seed'], label='pilot11/eval')
    ag, _, _ = create_agent(saved['native_layout'], saved['spec'], compile_flag=False)
    ag.load(saved)
    ag.scale.load_state_dict(saved['scale'])
    ag.model.eval()
    return ag, saved
