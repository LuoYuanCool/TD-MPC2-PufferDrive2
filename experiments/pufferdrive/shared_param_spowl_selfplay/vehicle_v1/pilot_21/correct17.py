"""CPU-only Pilot17-D correction. bash run.sh correct17.py warm | 0 .. 8 | smoke."""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# Pure functions only. In particular never call core09.parent() or import fit10.
from pilot_09_policy_keep.core09 import mu, head, get, digest, save, dump, table
from traj17 import windows, native_check, errors, penalty, scales, cross_step_probe, subset

import os
ROOT = Path(__file__).resolve().parent / os.environ.get('P20_CORR','')
EMA = ROOT / 'pilot_05_ego/R0-LR/checkpoints/inference-ema-00350000.pt'
OUT = ROOT / 'correction'
STATS = OUT / 'stats'
SEED = 909


def pool(cache, rounds):
    """Append-only lists of original critical intervals and first autonomous successes."""
    out = {'ordinary': dict(z=cache['ref'], a=cache['ref_act'], mid=cache['ref_mid'])}
    for k in ('critical', 'new') if rounds else ():
        p = {f: torch.cat([r[k][f] for r in rounds]) for f in ('z', 'a', 'n', 'mid')}
        assert p['n'].sum() == len(p['a'])
        p['mid'] = p['mid'].repeat_interleave(p['n'])
        if k == 'new':
            ids = p['mid'].unique()
            assert len(ids) == len(p['n']) and not torch.isin(ids, cache['ref_mid']).any()
            p['start'] = p['n'].cumsum(0) - p['n']
        out[k] = p
    return out


def sample(p, m, start, steps=256):
    # Match train09 / fit10 draws through the critical interval indices.
    nc = 16 if 'critical' in p and len(p['critical']['a']) else 0
    nnw = min(16, len(p['new']['n'])) if 'new' in p else 0
    rows = {k: [] for k in ['demo', *p]}
    for s in range(start + 1, start + steps + 1):
        rng = np.random.default_rng(SEED * 100000 + s)
        j = rng.integers(len(p['ordinary']['a']), size=64)
        rows['demo'].append(rng.integers(m, size=64))
        rows['ordinary'].append(j[nc + nnw:])
        if 'critical' in p:
            rows['critical'].append(rng.integers(len(p['critical']['a']), size=nc) if nc else [])
            q = p['new']
            ids = rng.choice(len(q['n']), nnw, replace=False)
            rows['new'].append(q['start'].numpy()[ids] + rng.integers(q['n'].numpy()[ids]) if nnw else [])
    return {k: torch.as_tensor(np.asarray(v), dtype=torch.long) for k, v in rows.items()}


def batch(d, p, plan, b, w):
    i = plan['demo'][b]
    ids = {k: plan[k][b] for k in ('critical', 'new', 'ordinary') if k in p and plan[k].size(1)}
    x, y = (torch.cat([d[f][i]] + [p[k][f][v] for k, v in ids.items()]) for f in ('z', 'a'))
    if w is None:
        return x, y, ids, None, None
    rows, win = subset(w, i, len(d['a']))
    return x, y, ids, d['z'][rows], win


def bce(raw, y):
    return F.binary_cross_entropy_with_logits(2 * raw, (y + 1) / 2, reduction='none').mean(1)


def trajectory(pred, w, cfg, stop=False):
    return (penalty(errors(pred[w['ix']], w, stop), w, cfg) * w['weight']).sum()


def gradient(loss, params):
    return nn.utils.parameters_to_vector(torch.autograd.grad(loss, params, retain_graph=True))


def cos(a, b):
    return float(F.cosine_similarity(a, b, dim=0))


def calibrate(model, d, p, draws, w):
    with torch.no_grad():
        pred = mu(d['z'], model).tanh()
        cfg = scales(errors(pred[w['ix']], w), w)
    probe = cross_step_probe(d, w, pred, cfg)
    rows = []
    for b in range(16):
        x, y, _, z, win = batch(d, p, draws, b, w)
        gl = gradient(bce(mu(x, model), y)[:64].mean(), list(model.values()))
        gt = gradient(trajectory(mu(z, model).tanh(), win, cfg), list(model.values()))
        rows.append(dict(step=257 + b, norm_bce=float(gl.norm()), norm_traj=float(gt.norm()),
                         ratio=float(gt.norm() / gl.norm()), cos=cos(gt, gl)))
    scale = np.median([r['ratio'] for r in rows])
    assert np.isfinite(scale) and scale > 0
    cfg['lambda_traj'] = float(.5 / scale)
    return cfg, dict(config=cfg, probe=probe, batches=rows)


def diagnostic(s, params, lb, lt, kp, learn, keep, pred, win, cfg):
    g = gradient(learn, params)
    k = gradient(32 * keep, params)
    gb = gradient(lb, params)
    row = dict(step=s, g_BCE=float(gb.norm()), g_learn=float(g.norm()), g_keep=float(k.norm()),
               cos_learn_keep=cos(g, k), conflict=int(g @ k < 0))
    for key, values in kp.items():
        # Effective contribution to 32 * mean of all 64 keep rows.
        v = gradient(32 * values.sum() / 64, params)
        row['g_' + key] = float(v.norm())
        row['cos_learn_' + key] = cos(g, v)
    if win is not None:
        t0 = perf_counter()
        gt = gradient(lt, params)
        row['traj_backward_s'] = perf_counter() - t0
        stop = trajectory(pred, win, cfg, stop=True)
        assert torch.equal(lt, stop)
        gs = gradient(stop, params)
        row.update(g_traj=float(gt.norm()), g_traj_scaled=float(cfg['lambda_traj'] * gt.norm()),
                   g_stop=float(gs.norm()), g_cross=float((gt - gs).norm()),
                   cos_traj_stop=cos(gt, gs), cos_BCE_traj=cos(gb, gt))
    assert np.isfinite(list(row.values())).all()
    return row, g, k


def train(model, opt, start, d, p, draws, w, cfg):
    params = list(model.values())
    updates, probes = [], []
    for b in range(len(draws['demo'])):
        s = start + b + 1
        t0 = perf_counter()
        x, y, ids, z, win = batch(d, p, draws, b, w)
        demo, ref = bce(mu(x, model), y).split(64)
        kp = dict(zip(ids, ref.split([len(j) for j in ids.values()])))
        lb, keep = demo.mean(), ref.mean()
        pred, lt, learn = None, None, lb
        t1 = perf_counter()
        if win is not None:
            pred = mu(z, model).tanh()
            lt = trajectory(pred, win, cfg)
            learn = lb + cfg['lambda_traj'] * lt
        t2 = perf_counter()
        loss = (learn + 32 * keep) / 33
        check = b % 32 == 0 or b == 255
        opt.zero_grad(set_to_none=True)
        if check:
            before = nn.utils.parameters_to_vector(params).detach()
            row, g, k = diagnostic(s, params, lb, lt, kp, learn, keep, pred, win, cfg)
        t3 = perf_counter()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        t4 = perf_counter()
        with torch.no_grad():
            data = dict(step=s, bce=float(lb), keep=float(keep), learn=float(learn), loss=float(loss),
                        grad_pre=float(norm), grad_clip=float(nn.utils.parameters_to_vector([v.grad for v in params]).norm()),
                        total_s=t2 - t0 + t4 - t3, traj_forward_s=t2 - t1 if win is not None else 0.)
            data.update({key: float(values.mean()) for key, values in kp.items()})
            if win is not None:
                data.update(traj=float(lt), n_window=len(win['ix']), n_action=len(z))
            if check:
                delta = nn.utils.parameters_to_vector(params) - before
                after, ref_after = bce(mu(x, model), y).split(64)
                post = after.mean()
                if win is not None:
                    post = post + cfg['lambda_traj'] * trajectory(mu(z, model).tanh(), win, cfg)
                row.update(delta_norm=float(delta.norm()), cos_step_learn=cos(delta, -g),
                           cos_step_keep=cos(delta, -k), dot_step_learn=float(delta @ g),
                           learn_before=float(learn), learn_after=float(post), diff_learn=float(post - learn),
                           diff_BCE=float(after.mean() - lb), diff_keep=float(ref_after.mean() - keep))
                probes.append(row)
            assert np.isfinite(list(data.values())).all()
            updates.append(data)
    return updates, probes


@torch.no_grad()
def fit(d, w, raw, stage):
    pred, y = raw.tanh(), d['a']
    r = dict(stage=stage, n=len(y), clips=len(d['n']), maps=len(d['mid'].unique()),
             bce=float(bce(raw, y).mean()))
    for j, axis in enumerate(('u', 'steer')):
        e = pred[:, j] - y[:, j]
        sat = pred[:, j].abs() > .95
        for k, v in dict(mae=e.abs(), mse=e.square(), mu=raw[:, j], mu_abs=raw[:, j].abs(),
                         sign=pred[:, j].sign() != y[:, j].sign(), sat=sat,
                         sat_large=sat & (e.abs() > 1.)).items():
            r[axis + '_' + k] = float(v.float().mean())
    p, v, yaw = errors(pred[w['ix']], w)
    rad = torch.atan2(yaw.sin(), yaw.cos()).abs()
    for h in (1, 3, 6):
        for name, err in [('p', p), ('v', v.abs()), ('yaw', rad)]:
            mask = w['speed'] if name == 'v' else w['mask']
            vals = err[:, h - 1][mask[:, h - 1]]
            r[f'n_{name}{h}'] = len(vals)
            r[f'{name}{h}'] = float(vals.mean()) if len(vals) else None
    return r


def coverage(d, p, plan):
    maps = dict(demo=d['mid'].repeat_interleave(d['n']), **{k: v['mid'] for k, v in p.items()})
    return [dict(pool=k, frames=len(idx), maps=len(idx.unique()), per_step=plan[k].size(1),
                 draws=plan[k].numel(), frames_drawn=len(plan[k].unique()),
                 maps_drawn=len(idx[plan[k]].unique())) for k, idx in maps.items()]


def combine(path, rows):
    # Warm and early pools can lack entire metrics. Blank means unavailable.
    keys = dict.fromkeys(k for row in rows for k in row)
    table(path, [{**keys, **row} for row in rows])


def window_rows(r, d, w, sid, offset, predicted):
    ix = w['ix'][:, 0]
    fields = {}
    for stage, raw in predicted:
        p, v, yaw = errors(raw.tanh()[w['ix']], w)
        fields[stage + '_p'] = p
        fields[stage + '_v'] = v.abs()
        fields[stage + '_yaw'] = torch.atan2(yaw.sin(), yaw.cos()).abs()
    for h in (1, 3, 6):
        for j in w['mask'][:, h - 1].nonzero().flatten().tolist():
            i = ix[j]
            seg = sid[i]
            speed = bool(w['speed'][j, h - 1])
            row = dict(block=r, segment=int(seg), map_id=int(d['mid'][seg]),
                       t0=int(d['start'][seg] + offset[i]), h=h, valid_v=int(speed))
            for name, column in fields.items():
                row[name] = None if name.endswith('_v') and not speed else float(column[j, h - 1])
            yield row


@torch.no_grad()
def finish(ema, ck, cache, rounds):
    assert ck['step'] == 2560
    policy = OUT / 'policy.pt'
    state = dict(ema, **ck['head'])
    if not policy.exists():
        save(policy, dict(model=state, parent_id=ck['parent_id'], step=ck['step'],
                          seed=SEED, variant='deterministic_actor', base='Pilot17 350K EMA'))
    loaded = get(policy)['model']
    assert set(state) == set(loaded)
    for k, v in state.items():
        assert torch.equal(v, loaded[k]) if torch.is_tensor(v) else v == loaded[k]
    rows = {k: [] for k in ('summary', 'grad', 'updates', 'coverage', 'native')}
    frames, paths = [], []
    for r, d in enumerate([cache['warm_demo']] + [u['demo'] for u in rounds]):
        info = get(STATS / f'block{r}.pt')
        raw = mu(d['z'], loaded)
        w = windows(d)
        info['summary'].append(fit(d, w, raw, 'final'))
        for k in rows:
            rows[k].extend(dict(block=r, **row) for row in info[k])
        n = d['n']
        sid = torch.arange(len(n)).repeat_interleave(n)
        offset = torch.arange(len(raw)) - (n.cumsum(0) - n)[sid]
        predicted = [('before', info['before']), ('after', info['after']), ('final', raw)]
        paths.extend(window_rows(r, d, w, sid, offset, predicted))
        draws = torch.bincount(info['samples']['demo'].flatten(), minlength=len(raw))
        for i, j in enumerate(sid.tolist()):
            row = dict(block=r, segment=j, map_id=int(d['mid'][j]), t=int(d['start'][j] + offset[i]),
                       offset=int(offset[i]), role=int(d['role'][i]), draws=int(draws[i]),
                       target_u=float(d['a'][i, 0]), target_steer=float(d['a'][i, 1]))
            for k, q in predicted:
                row[k + '_mu_u'], row[k + '_mu_steer'] = q[i].tolist()
                row[k + '_u'], row[k + '_steer'] = q[i].tanh().tolist()
            frames.append(row)
    table(STATS / 'frames.csv', frames)
    table(STATS / 'windows.csv', paths)
    for k, data in rows.items():
        combine(STATS / (k + '.csv'), data)
    assert len(rows['updates']) == 2560
    print('Final single Actor', digest(policy), len(frames), 'supervised frames')


def checked_step(ck, parent_id, step):
    assert ck['parent_id'] == parent_id and ck['step'] == step and ck['seed'] == SEED
    assert len(ck['optim']['state']) == len(ck['head'])
    assert all(v['step'] == step for v in ck['optim']['state'].values())


def run(r):
    ckpt = [OUT / 'warm.pt'] + [OUT / f'round{j}.pt' for j in range(1, 10)]
    parent_id = digest(EMA)
    ema = get(EMA)
    assert ema['gradient_updates'] == 350000 and ema['variant'] == 'ema'
    base = ema['model']
    cache = get(OUT / 'cache.pt')
    assert cache['parent_id'] == parent_id
    rounds = [get(OUT / f'data{j}.pt') for j in range(r)]
    for j, part in enumerate(rounds):
        assert part['parent_id'] == parent_id and part['step'] == (j + 1) * 256
        assert part['source'] == digest(ckpt[j])
    if ckpt[r].exists():
        ck = get(ckpt[r])
        checked_step(ck, parent_id, (r + 1) * 256)
        print('Already complete', ckpt[r])
        if r == 9:
            finish(base, ck, cache, rounds)
        return
    start = r * 256
    if r == 0:
        initial, d, cfg = head(base), cache['warm_demo'], {}
    else:
        ck = get(ckpt[r - 1])
        checked_step(ck, parent_id, start)
        initial, d, cfg = ck['head'], rounds[-1]['demo'], ck['traj_config']
    assert d['a'].abs().max() <= 1 and len(d['z']) == len(d['a'])
    model = {k: v.detach().clone().requires_grad_(True) for k, v in initial.items()}
    opt = torch.optim.Adam(model.values(), lr=3e-5)
    if r:
        opt.load_state_dict(ck['optim'])
    p = pool(cache, rounds)
    draws = sample(p, len(d['a']), start)
    w = windows(d)
    check = native_check(d, w)
    print('Block', r, 'native parity', check)
    if r == 1:
        cfg, report = calibrate(model, d, p, draws, w)
        dump(STATS / 'calibration.json', report)
        print('Calibration before first G update', report)
    with torch.no_grad():
        before = mu(d['z'], model)
    updates, grad = train(model, opt, start, d, p, draws, w if r else None, cfg)
    with torch.no_grad():
        after = mu(d['z'], model)
    for key in ('_pi.2.weight', '_pi.2.bias'):
        assert torch.equal(model[key][2:], base[key][2:])
    ck = dict(head={k: v.detach() for k, v in model.items()}, optim=opt.state_dict(),
              step=start + 256, seed=SEED, parent_id=parent_id, traj_config=cfg)
    checked_step(ck, parent_id, start + 256)
    summary = [fit(d, w, before, 'before'), fit(d, w, after, 'after')]
    cover = coverage(d, p, draws)
    save(STATS / f'block{r}.pt', dict(summary=summary, grad=grad, updates=updates, coverage=cover,
                                     native=check, samples=draws, before=before, after=after))
    dump(STATS / f'block{r}.json', dict(summary=summary, coverage=cover, grad=grad, native=check))
    save(ckpt[r], ck)
    restored = get(ckpt[r])
    assert torch.equal(mu(d['z'], restored['head']), after)
    print('Completed', ckpt[r], ck['step'], summary, cover)
    if r == 9:
        finish(base, restored, cache, rounds)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    arg = sys.argv[1]
    if arg == 'smoke':
        from smoke17 import smoke
        smoke()
    else:
        block = 0 if arg == 'warm' else int(arg) + 1
        assert 0 <= block <= 9
        run(block)
