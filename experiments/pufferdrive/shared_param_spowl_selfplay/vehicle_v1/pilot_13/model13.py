"""Pilot13-C. Widen only the first task and safety value layers, including EMA targets."""
from pathlib import Path
import torch
from torch.nn.functional import pad
import model11
from model11 import cv4, cv12_model

ROOT = Path(__file__).resolve().parent
model11.ROOT = ROOT
model11.env._private_bridge.__globals__['BUILD'] = ROOT/'cache'
WIDTH = 544 + 3 * 2
HEADS = ('task_values', 'cost_values', 'target_task_values', 'target_cost_values')


def create_agent(layout, spec, compile_flag=True):
    ag, cfg, safety = model11.create_agent(layout, spec, compile_flag)
    ag.ascve = spec['experiment'] == 'vehicle_v1/pilot_13'
    if ag.ascve:
        for name in HEADS:
            net = getattr(ag.model, name)
            # Keep the Parameter identity held by Adam and TensorDict.
            w = net.params['0', 'weight']
            assert w.shape == (5, 512, 546)
            w.data = pad(w.data, (0, WIDTH))
            net.module[0].in_features = w.shape[-1]
        predict = ag.predictions
        def values(z, action, kind, *, detach=False):
            # Local scale and ordinary diagnostic queries have no imagined prefix.
            if kind in HEADS and action.shape[-1] == 2:
                action = pad(action, (0, WIDTH))
            return predict(z, action, kind, detach=detach)
        ag.predictions = values
    return ag, cfg, safety


def extend_parent(ag, saved):
    for head in HEADS:
        key = head + '.params.0.weight'
        saved['model'][key] = pad(saved['model'][key], (0, WIDTH))
    opt = saved['optimizer']
    ids = {id(p): i for g, s in zip(ag.optim.param_groups, opt['param_groups'], strict=True)
           for p, i in zip(g['params'], s['params'], strict=True)}
    for head in HEADS[:2]:
        w = getattr(ag.model, head).params['0', 'weight']
        state = opt['state'][ids[id(w)]]
        for name in ('exp_avg', 'exp_avg_sq'):
            assert state[name].shape == (5, 512, 546)
            state[name] = pad(state[name], (0, WIDTH))


def tail_action(ag, z0, prefix, a3):
    return torch.cat((a3, z0, *prefix), -1) if ag.ascve else a3


def load_model(path):
    saved = torch.load(path, weights_only=False, mmap=True, map_location='cpu')
    spec = saved['spec']
    cv4.base.enforce_strict_fp32(spec['eval_seed'], label='pilot13/eval')
    ag, _, _ = create_agent(saved['native_layout'], spec, compile_flag=False)
    ag.load(saved)
    ag.scale.load_state_dict(saved['scale'])
    ag.model.eval()
    return ag, saved


class Replay(cv12_model.Replay):
    """Unchanged sampling. A physical index lets an H=3 sample also read its past."""
    def restore(self, state):
        if 'row13' not in state['fields']:
            state['fields']['row13'] = torch.arange(len(state['fields']['episode']))
        super().restore(state)

    def add(self, td):
        td['row13'] = torch.arange(self.total_rows, self.total_rows + len(td)) % self.capacity
        super().add(td)
        event = td['event'].nonzero()
        result = int(td['event'][event[0, 0]]) if len(event) else (0 if td['terminated'][-1] else 3)
        self.first_events.append(result)
        if self.queue:
            # Attach history to one life before the original queues concatenate vehicles.
            task, full = self.queue[-1], self.full[-1]
            x, a = full[:2]
            i = torch.arange(len(x))
            hist = torch.cat((x.roll(3, 0), *(a.roll(k, 0) for k in (3, 2, 1))), -1)
            ok = (i >= 3) & (i < len(task[0]))
            hist = torch.where(ok[:, None], hist, 0.)
            self.queue[-1] = (torch.cat((task[0], hist[:len(task[0])]), -1), *task[1:])
            self.full[-1] = (torch.cat((x, hist), -1), *full[1:])

    def _prepare_batch(self, td):
        obs, a, r, packed, task = super()._prepare_batch(td)
        f = self._buffer._storage._storage
        j = td['row13'][:-1]
        prev = (j - 3) % self.capacity
        valid = (f['episode'][prev] == td['episode'][:-1]) & td['clean'][:-1]
        # The last physical slots before first wrap are uninitialized.
        if self.total_rows < self.capacity:
            valid = valid & (j >= 3)
        x = torch.cat([f[k][prev] for k in ('obs','condition','task_clock')] +
                      [f['action'][(j-k) % self.capacity] for k in (2,1,0)], -1)
        hist = torch.where(valid[..., None], x, 0.).to(obs.device, non_blocking=True)
        return obs, a, r, torch.cat((packed, hist), -1), task
