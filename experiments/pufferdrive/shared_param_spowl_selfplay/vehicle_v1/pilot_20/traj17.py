"""Pilot17-D. Teacher observations, differentiable Classic ego motion only."""
import torch
import torch.nn.functional as F


def windows(d):
    """One window on short clips. Unit-stride length-six windows otherwise."""
    n, m = d['n'], len(d['a'])
    assert n.min() > 0 and n.sum() == m and d['length'].min() > 0
    end = n.cumsum(0)
    seg = torch.arange(len(n)).repeat_interleave(n)
    offset = torch.arange(m) - (end - n)[seg]
    # Do not let an incorrectly spliced clip train the controller.
    inside = torch.arange(m) + 1 < end[seg]
    pre, post = d['motion'].unbind(1)
    assert not d['terminal'][inside].any()
    torch.testing.assert_close(post[inside], pre[inside.nonzero().flatten() + 1], atol=1e-4, rtol=0)
    start = (offset <= (n[seg] - 6).clamp_min(0)).nonzero().flatten()
    ix = start[:, None] + torch.arange(6)
    mask = ix < end[seg[start], None]
    ix = torch.minimum(ix, end[seg[start], None] - 1)  # padding repeats in-clip indices only
    cover = torch.bincount(ix[mask], minlength=m)
    assert cover.min() > 0
    # Uniform frame sampling in BCE. Only trajectory gets importance weight M/(N*n_i).
    weight = mask * (m / (len(n) * n[seg[ix]] * cover[ix]))
    assert torch.isclose(weight.sum(), torch.tensor(float(m)))
    target = post[ix].clone()
    target[:, :, :2] -= pre[start, None, :2]  # translated to the real entry position
    return dict(ix=ix, mask=mask, weight=weight, state=pre[start, 2:],
                target=target, length=d['length'][ix], speed=mask & ~d['terminal'][ix])


def errors(actions, w, stop=False):
    """Classic drive_observed_all.h:1583–1644. Distances in m, m/s and radians."""
    v, yaw = w['state'].unbind(1)
    x, y = torch.zeros_like(v), torch.zeros_like(v)
    path = []
    for t in range(6):
        if stop:  # diagnostic only, identical forward
            x, y, v, yaw = x.detach(), y.detach(), v.detach(), yaw.detach()
        u, steer = actions[:, t].unbind(1)
        v = (v + .4 * u).clamp(-100., 100.)
        tangent = torch.tan(steer)
        beta = torch.tanh(.5 * tangent)
        x = x + .1 * v * (yaw + beta).cos()
        y = y + .1 * v * (yaw + beta).sin()
        turn = .1 * v * beta.cos() * tangent / w['length'][:, t]
        yaw = yaw + turn
        # Native re-evaluates sign from velocity dotted with the updated heading.
        v = torch.where((beta - turn).cos() < 0, -v, v)
        path.append(torch.stack([x, y, v, yaw], dim=1))
    diff = torch.stack(path, dim=1) - w['target']
    return diff[:, :, :2].norm(dim=2), diff[:, :, 2], diff[:, :, 3]


def scales(err, w):
    p, v, _ = err
    a, b = w['weight'], w['weight'] * w['speed']
    sp, sv = ((a * p.square()).sum() / a.sum()).sqrt(), ((b * v.square()).sum() / b.sum()).sqrt()
    assert sp > 0 and sv > 0
    return dict(sigma_p=float(sp), sigma_v=float(sv), lambda_heading=1.)


def penalty(err, w, config):
    p, v, yaw = err
    zero = torch.zeros_like(p)
    return (F.huber_loss(p / config['sigma_p'], zero, reduction='none')
            + F.huber_loss(v / config['sigma_v'], zero, reduction='none') * w['speed']
            + config['lambda_heading'] * (1 - yaw.cos()))


def subset(w, i, m):
    """Only integrate windows covering a drawn target. Each action input is evaluated once."""
    count = torch.bincount(i, minlength=m)[w['ix']]
    used = (count * w['mask']).any(dim=1)
    batch = {k: v[used] for k, v in w.items()}
    batch['weight'] = batch['weight'] * count[used] / len(i)
    rows, batch['ix'] = torch.unique(batch['ix'], return_inverse=True)
    return rows, batch


@torch.no_grad()
def native_check(d, w):
    p, v, yaw = errors(d['a'][w['ix']], w)
    angle = torch.atan2(yaw.sin(), yaw.cos()).abs()
    rows = []
    for t in range(6):
        valid, speed = w['mask'][:, t], w['speed'][:, t]
        if not valid.any():
            continue
        rows.append(dict(h=t + 1, n=int(valid.sum()), n_v=int(speed.sum()),
                         max_p=float(p[valid, t].max()), max_yaw=float(angle[valid, t].max()),
                         max_v=float(v[speed, t].abs().max()) if speed.any() else None))
    # Disallow an off-by-one, incorrect feature scale or reset in the captured transitions.
    assert all(r['max_p'] < .003 and r['max_yaw'] < .0003 and (r['max_v'] or 0) < .001
               for r in rows), rows
    return rows


def cross_step_probe(d, w, pred, cfg):
    """Last-step penalty vs first action. No optimisation."""
    long = w['mask'][:, -1]
    a = pred[w['ix']].detach().requires_grad_()
    values, grad = [], []
    for stop in (False, True):
        value = penalty(errors(a, w, stop), w, cfg)[long, -1].mean()
        values.append(float(value.detach()))
        grad.append(float(torch.autograd.grad(value, a)[0][:, 0].norm()))
    assert values[0] == values[1] and grad[0] > 0 and grad[1] == 0
    return dict(n6=int(long.sum()), n_short=int((d['n'] < 6).sum()), loss6=values[0],
                loss6_stop=values[1], grad6_to_1=grad[0], grad6_to_1_stop=grad[1])
