"""Sanity check with generated observations, parameters and motion. No EMA reads."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from torch import nn
from pilot_09_policy_keep.core09 import mu, save, get
from correct17 import pool, sample, calibrate, train, bce, fit, coverage, window_rows, ROOT
from traj17 import windows, native_check, subset


def smoke():
    torch.manual_seed(909)
    model = {}
    for i, (n, m) in enumerate([(544, 512), (512, 512), (512, 4)]):
        layer = nn.Linear(n, m)
        prefix = f'_pi.{i}'
        model[prefix + '.weight'] = layer.weight
        model[prefix + '.bias'] = layer.bias
        if i < 2:
            ln = nn.LayerNorm(m)
            model[prefix + '.ln.weight'] = ln.weight
            model[prefix + '.ln.bias'] = ln.bias
    size = torch.tensor([1, 2, 3, 6, 8, 16])
    x = torch.randn(size.sum(), 544)
    a = 2 * torch.rand(len(x), 2) - 1
    states, terminal = [], []
    for j, n in enumerate(size):
        state = (10., 4., [-100., -5., 0., 2., 100., 8.][j], .3)
        for t in range(n):
            u, steer = a[len(states)].tolist()
            px, py, v, yaw = state
            v = np.clip(v + .4 * u, -100., 100.)
            beta = np.tanh(.5 * np.tan(steer))
            vx, vy = v * np.cos(yaw + beta), v * np.sin(yaw + beta)
            yaw += .1 * v * np.cos(beta) * np.tan(steer) / 4.
            speed = np.copysign(np.hypot(vx, vy), vx * np.cos(yaw) + vy * np.sin(yaw))
            end = t == int(n) - 1
            nxt = (px + vx * .1, py + vy * .1, 0. if end else speed, yaw)
            states.append((state, nxt))
            terminal.append(end)
            state = nxt
    d = dict(z=x, a=a, n=size, mid=torch.arange(len(size)), length=torch.full((len(x),), 4.),
             motion=torch.tensor(states, dtype=torch.float), terminal=torch.tensor(terminal))
    w = windows(d)
    print('Synthetic transition check', native_check(d, w))
    assert w['mask'].sum(1).tolist() == [1, 2, 3] + [6] * 15
    _, sub = subset(w, torch.arange(len(x)), len(x))
    seg = d['mid'].repeat_interleave(size)
    assert torch.allclose(torch.bincount(seg[w['ix']].flatten(), sub['weight'].flatten()),
                          torch.full((6,), 1 / 6))
    cache = dict(ref=x, ref_act=a, ref_mid=seg)
    p0 = pool(cache, [])
    first = sample(p0, len(x), 0, 1)
    opt = torch.optim.Adam(model.values(), lr=3e-5)
    # Independent original warm update including its RNG order and loss.
    old = {k: v.detach().clone().requires_grad_() for k, v in model.items()}
    old_opt = torch.optim.Adam(old.values(), lr=3e-5)
    rng = np.random.default_rng(90900001)
    j, i = rng.integers(len(x), size=(2, 64))
    idx = np.r_[i, j]
    q, r = bce(mu(x[idx], old), a[idx]).split(64)
    ((q.mean() + 32 * r.mean()) / 33).backward()
    nn.utils.clip_grad_norm_(old.values(), 1.)
    old_opt.step()
    train(model, opt, 0, d, p0, first, None, {})
    assert all(torch.equal(v, old[k]) for k, v in model.items())
    with TemporaryDirectory(dir=ROOT / 'cache') as temp:
        path = Path(temp) / 'synthetic.pt'
        save(path, dict(head={k: v.detach() for k, v in model.items()}, optim=opt.state_dict()))
        state = get(path)
        model = {k: v.clone().requires_grad_() for k, v in state['head'].items()}
        assert torch.equal(mu(x, old), mu(x, model))
        opt = torch.optim.Adam(model.values(), lr=3e-5)
        opt.load_state_dict(state['optim'])
        assert all(v['step'] == 1 for v in opt.state.values())
    first_round = dict(critical=d, new=dict(d, mid=d['mid'] + 10))
    empty = {k: d[k][:0] for k in ('mid', 'n', 'a', 'z')}
    p = pool(cache, [first_round, dict(critical=empty, new=empty)])
    draws = sample(p, len(x), 256, 16)
    assert [draws[k].size(1) for k in p] == [42, 16, 6]
    cfg, report = calibrate(model, d, p, draws, w)
    print('Synthetic cross-time', report['probe'])
    updates, probe = train(model, opt, 256, d, p, {k: v[:2] for k, v in draws.items()}, w, cfg)
    print('Synthetic update', updates[-1], probe[0])
    assert fit(d, w, mu(x, model).detach(), 'test')['n_p6'] == 15
    d['start'] = torch.zeros_like(size)
    offset = torch.arange(len(x)) - (size.cumsum(0) - size)[seg]
    logs = list(window_rows(0, d, w, seg, offset, [('test', mu(x, model).detach())]))
    assert len(logs) == 49 and logs[-1]['test_v'] is None
    assert coverage(d, p, draws)[-1]['maps_drawn'] == 6
    assert torch.equal(model['_pi.2.weight'][2:], old['_pi.2.weight'][2:])
    print('Synthetic warm exact, no splice, coverage, replay and gradient checks passed')
