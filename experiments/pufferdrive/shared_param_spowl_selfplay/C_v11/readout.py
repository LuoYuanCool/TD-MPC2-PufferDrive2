"""C_v11 independent process-reward and joint-event readouts for imagination."""
from pathlib import Path
from time import perf_counter
from copy import deepcopy
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'C_v10/shared/checkpoints/resume_250k.pt'
INITIAL = ROOT / 'artifacts/initial_readout.pt'
REPORT = ROOT / 'reports/initial_readout.json'
M6 = json.loads((ROOT.parent / 'C_v10/configs/m6.json').read_text())
NET, SEED = M6['probe'], M6['training_seed']


class Readouts(nn.Module):
    def __init__(self, inp, mu, sd):
        super().__init__()
        self.inp, self.mu, self.sd = inp, mu, sd
        if not sd > 0:
            raise ValueError('invalid train-set standard deviation')

        def head(n):
            return nn.Sequential(nn.Linear(inp, NET['hidden']), nn.Mish(), nn.Linear(NET['hidden'], n))

        self.drive, self.joint = head(1), head(4)

    def forward(self, z, a):
        x = torch.cat((z, a), dim=-1)
        return self.drive(x) * self.sd + self.mu, self.joint(x).softmax(-1)

    def losses(self, x, reward, event, valid=None):
        y = (reward - self.mu) / self.sd
        mse = (self.drive(x).squeeze(-1) - y).square()
        ce = F.cross_entropy(self.joint(x), event, reduction='none')
        if valid is None:
            return mse.mean(), ce.mean()
        n = valid.sum().clamp_min(1)
        return torch.where(valid, mse, 0.).sum() / n, torch.where(valid, ce, 0.).sum() / n


def load_for_eval(state, device):
    # Random CPU initialization is overwritten, and never consumes the policy RNG.
    with torch.random.fork_rng(devices=[]):
        read = Readouts(state['inp'], state['mu'], state['sd'])
    read.load_state_dict(state['params'])
    return read.to(device).eval().requires_grad_(False)


def _state(read, opt, info, updates=0, seconds=0.):
    return dict(params=read.state_dict(), inp=read.inp, mu=read.mu, sd=read.sd,
                optimizer=opt.state_dict(), updates=updates, seconds=seconds, info=info)


class OnlineReadout:
    """One readout Adam update per real batch. No gradients enter the main agent."""
    def __init__(self, state, device):
        self.read = load_for_eval(state, device)
        self.opt = torch.optim.Adam(self.read.parameters(), lr=NET['lr'])
        self.opt.load_state_dict(deepcopy(state['optimizer']))
        self.info = state['info']
        self.updates = state['updates']
        self._seconds = state['seconds']
        self._events = []

    def update(self, z, a, packed, rew):
        # 'packed' already refers to the outgoing step. No second offset.
        if z.is_cuda:
            t0 = torch.cuda.Event(enable_timing=True)
            t0.record()
        else:
            t0 = perf_counter()
        with torch.no_grad():
            done = packed[..., 0].bool() | packed[..., 3].bool()
            valid = torch.cat((torch.ones_like(done[:1]), done[:-1].cumsum(0) == 0), 0)
            event = 2 * (packed[..., 7] != 0).long() + packed[..., 0].long()
            reward = rew.squeeze(-1) - packed[..., 4]
            x = torch.cat((z[:len(a)].detach(), a.detach()), -1).flatten(0, 1)
            mask = valid.flatten()
            x = torch.where(mask[:, None], x, 0.)
            y = torch.where(valid, reward, 0.).flatten()
            event = torch.where(valid, event, 0)
        self.read.requires_grad_(True)
        with torch.enable_grad():
            mse, ce = self.read.losses(x, y, event.flatten(), mask)
            (mse + ce).backward()
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
        self.read.requires_grad_(False)
        self.updates += 1
        if z.is_cuda:
            t1 = torch.cuda.Event(enable_timing=True)
            t1.record()
            self._events.append((t0, t1))
            if len(self._events) >= 512 and self._events[255][1].query():
                self._seconds += sum(a.elapsed_time(b) for a, b in self._events[:256]) / 1000.
                del self._events[:256]
        else:
            self._seconds += perf_counter() - t0
        return dict(rd_mse=mse.detach(), rd_ce=ce.detach())

    def _flush(self):
        if self._events:
            self._events[-1][1].synchronize()
            self._seconds += sum(a.elapsed_time(b) for a, b in self._events) / 1000.
            self._events.clear()

    @property
    def seconds(self):
        self._flush()
        return self._seconds

    def state_dict(self):
        return _state(self.read, self.opt, self.info, self.updates, self.seconds)


def fit():
    # Launched as a standalone process, never inside a restored training stream.
    from cv11_model import create_agent
    from common_sp import atomic_torch_save, atomic_write_json, enforce_strict_fp32
    from C_v9.cv9_replay import complete_parent
    if INITIAL.exists():
        state = torch.load(INITIAL, map_location='cpu', weights_only=False)
        assert state['updates'] == 0 and state['info']['source'] == str(PARENT)
        if not REPORT.exists():
            atomic_write_json(REPORT, state['info'])
        print('Using existing C_v11 shared initial readout', INITIAL)
        return
    start = perf_counter()
    enforce_strict_fp32(SEED, label='C_v11/readout')
    saved = torch.load(PARENT, weights_only=False, mmap=True, map_location='cpu')
    assert (saved['experiment'], saved['group'], saved['gradient_updates']) == ('C_v10', 'shared', 250000)
    ag, _, _ = create_agent(saved['native_layout'], 'D', seed=1, compile_flag=False)
    ag.load(saved)
    ag.model.eval().requires_grad_(False)
    replay = saved['replay']
    f = replay['fields']
    ix, _, _, lengths = complete_parent(replay)
    nxt = (ix + 1) % replay['capacity']
    assert torch.equal(f['episode'][ix], f['episode'][nxt])
    maps = f['map_id'].numpy()[ix]
    order_maps = np.random.default_rng(SEED).permutation(10000)
    n = int(len(order_maps) * NET['train_map_fraction'])
    q = n + int(len(order_maps) * NET['gradient_map_fraction'])
    tr, g, v = [np.isin(maps, part) for part in (order_maps[:n], order_maps[n:q], order_maps[q:])]
    assert (tr.astype(int) + g + v == 1).all()
    y = f['reward'][nxt] - f['r_goal'][nxt]
    events = 2 * (f['native_event'][nxt] != 0).long() + f['terminated'][nxt].long()
    enc = []
    with torch.no_grad():
        for i in range(0, len(ix), 2048):
            sl = slice(i, i + 2048)
            obs = torch.cat([f[k][ix[sl]] for k in ('obs', 'condition', 'task_clock')], -1)
            z = ag.model.encode(obs.to(ag.device), None)
            enc.append(torch.cat((z.cpu(), f['action'][nxt[sl]]), -1))
    x = torch.cat(enc)
    del enc, replay, f, saved
    assert torch.isfinite(y).all() and torch.isfinite(x).all() and (x[:, -3] > .5 / 90).all()
    torch.manual_seed(SEED)
    read = Readouts(x.shape[-1], float(y[tr].mean()), float(y[tr].std())).to(ag.device)
    opt = torch.optim.Adam(read.parameters(), lr=NET['lr'])
    rng = np.random.default_rng(SEED)
    info = dict(source=str(PARENT), config=NET, seed=SEED, labels=M6['joint_classes'],
                train_maps=np.unique(maps[tr]).tolist(), reserved_maps=np.unique(maps[g]).tolist(),
                heldout_maps=np.unique(maps[v]).tolist(), train_frames=int(tr.sum()),
                reserved_frames=int(g.sum()), heldout_frames=int(v.sum()),
                complete_lives=len(lengths), event_counts=torch.bincount(events, minlength=4).tolist(),
                train_event_counts=torch.bincount(events[tr], minlength=4).tolist(), mu=read.mu, sd=read.sd,
                encoded_seconds=perf_counter()-start)
    print('complete first lives', len(lengths), 'train/reserved/heldout frames', tr.sum(), g.sum(), v.sum())
    fit_start = perf_counter()
    steps = 0
    for ep in range(NET['epochs']):
        ids = rng.permutation(np.flatnonzero(tr))
        for j in range(0, len(ids), NET['batch_size']):
            b = ids[j:j+NET['batch_size']]
            mse, ce = read.losses(x[b].to(ag.device), y[b].to(ag.device), events[b].to(ag.device))
            opt.zero_grad(set_to_none=True)
            (mse + ce).backward()
            opt.step()
            steps += 1
        print('epoch', ep+1, 'last batch MSE,CE', float(mse.detach()), float(ce.detach()))
    info.update(fit_seconds=perf_counter()-fit_start, offline_updates=steps)
    opt.zero_grad(set_to_none=True)
    read.eval().requires_grad_(False)
    with torch.no_grad():
        pred = []
        for batch in x[v].split(2048):
            xa = batch.to(ag.device)
            pred.append(torch.cat(read(xa[:, :-2], xa[:, -2:]), -1).cpu())
        pred = torch.cat(pred)
        assert torch.isfinite(pred).all()
        err = pred[:, 0] - y[v]
        info.update(drive_mae=float(err.abs().mean()), drive_rmse=float(err.square().mean().sqrt()),
                    drive_pred=float(pred[:, 0].mean()), drive_true=float(y[v].mean()))
        truth = events[v]
        for name, p, target in [('incident', pred[:, 3:].sum(1), truth >= 2),
                                ('safe_goal', pred[:, 2], truth == 1)]:
            label = target.float()
            info[name] = dict(brier=float((p-label).square().mean()), true=float(label.mean()), pred=float(p.mean()))
    info['total_seconds'] = perf_counter() - start
    atomic_torch_save(_state(read, opt, info), INITIAL)
    atomic_write_json(REPORT, info)
    print('readout fit:', {k: v for k, v in info.items() if not k.endswith('_maps')})


if __name__ == '__main__':
    fit()
