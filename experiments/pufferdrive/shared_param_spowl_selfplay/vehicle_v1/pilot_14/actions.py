"""Pilot14-P0 14.1, deterministic action probes. Example: actions.py D300 0 48 8."""
import csv
import json
import os
import sys
from pathlib import Path
from time import monotonic

os.environ['P11_WOMD'] = '1'
import numpy as np
import torch
from model13 import ROOT, load_model, model11, tail_action
from model11 import VehicleEnv, B_P
from eval11 import scenarios
from common_sp import EVAL_SEED
from all_agents_env import DDR_PARAMS_PATH
from summary11 import identity, read
from learner12 import task_scores, safety_members, integrate12
from C_v11.readout import load_for_eval
from common import math as tdmath

model11.env._private_bridge.__globals__['BUILD'] = Path(__file__).resolve().parent / 'cache'
TIMES = [0, 20, 40, 60]
AXES = ['acc+', 'acc-', 'steer+', 'steer-', 'grad+', 'grad-']
H = [0] + [1]*6 + [3]*6
M = len(H)
SLOTS = [str(t)+x for t in range(3) for x in 'as']


def send(x):
    return torch.as_tensor(x, device=ag.device)


def q(z, a):
    # Expected value of the uniformly drawn two-member online average.
    return tdmath.two_hot_inv(ag.model.Q(z, a, None, return_type='all', detach=True), ag.cfg).mean(0)


def imagined(z0, a0, amp, offsets):
    """Deterministic feedback; differentiate wrt additive action increments at every step."""
    change = torch.zeros_like(offsets, requires_grad=True)
    z, prefix, steps = z0, [], []
    for t in range(3):
        pi = ag.model._pi(z)[:, :2].tanh() if t else a0
        a = (pi + offsets[:, t]).clamp(-1, 1) + change[:, t]
        prefix.append(a)
        r, e = reader(z, a)
        z = ag.model.next(z, a, None)
        steps.append((r, e, ag.before_deadline(z)))
    a3 = ag.model._pi(z)[:, :2].tanh()
    va = tail_action(ag, z0, prefix, a3)
    qt = q(z, a3)
    _, gt, probs = task_scores(ag, z, va)
    pt = safety_members(ag, z, va, detach=True)[0].mean(0)
    valid = ag.before_deadline(z0)
    d, g, p = integrate12(steps, valid, valid, lambda: (qt, gt, pt), 'D')
    # All starts have >=30 ticks. Only the mutually exclusive head gives timeout.
    u = w = valid.float()
    near = torch.zeros_like(u)
    for t, (r, e, alive) in enumerate(steps):
        near = near + .95**t * u * r
        u = u * (e[:, :1]+e[:, 2:3]) * alive
        w = w * e[:, :1] * alive
    timeout = w * probs[:, 92:93]
    task = ag.scale(amp*g) - lam*p/B_P
    util = (ag.scale(d+amp*g) - lam*(p/B_P-budget)) / (1+lam)
    return dict(r0=steps[0][0], q0=q(z0, prefix[0]), q3=qt, near=near, tail=.95**3*u*qt,
                drive=d, goal=g, risk=p, timeout=timeout, taskacc=1-g-timeout,
                task=task, utility=util), change


def probes(x0, a0, amp):
    n = len(a0)
    with torch.no_grad():
        z0 = ag.model.encode(send(x0), None)
    delta = torch.zeros((n, M, 3, 2), device=ag.device)
    v, da = imagined(z0, send(a0), send(amp), delta[:, 0])
    grad = torch.autograd.grad(v['utility'].sum(), da)[0]
    for k, h in [(1, 1), (7, 3)]:
        # Use the original mechanism13 axis offsets. Both gradient signs have
        # identical nominal Euclidean norm .05 across the active coordinates.
        delta[:, k:k+4, :h] = delta.new_tensor([[.2, 0], [-.2, 0], [0, .05], [0, -.05]])[:, None, :]
        g = grad[:, :h]
        vec = .05*g / g.norm(dim=(1, 2), keepdim=True).clamp_min(1e-20)
        delta[:, k+4, :h], delta[:, k+5, :h] = vec, -vec
    repeat = lambda t: t.repeat_interleave(M, 0)
    offsets = delta.flatten(0, 1)
    pred, da = imagined(repeat(z0), repeat(send(a0)), repeat(send(amp)), offsets)
    result = {}
    for name, value in pred.items():
        result[name] = value.detach().flatten()
        gg = torch.autograd.grad(value.sum(), da, retain_graph=True)[0]
        for i, suffix in enumerate(SLOTS):
            result['g_'+name+suffix] = gg.flatten(1)[:, i]
    data = torch.stack(list(result.values()), 1).cpu().numpy()
    assert np.isfinite(data).all()
    return offsets.cpu().numpy(), dict(zip(result, data.T))


def environment(refs):
    ids = [int(r['map_id']) for r in refs]
    e = VehicleEnv(directory, len(ids), EVAL_SEED, 1, map_ids=ids, evaluation=True,
                   route='Global', condition_mode='default')
    for i, ref in enumerate(refs):
        row = e.identity(i)
        assert row['target_is_sdc'] and (ids[i], row['scenario_id'], row['target_track_id']) == identity(ref)
    return e


def policy(obs):
    return ag.model._pi(ag.model.encode(send(obs), None))[:, :2].tanh().cpu().numpy()


def step(env, a, live):
    out = env.step_all_agents(a[:, None, :], live)
    hit = out['events'][:, 0]
    goal = out['reached'][:, 0]
    stop = goal | out['time_limit'][:, 0]
    assert np.array_equal(stop[live], (out['terminated'] | out['truncated'])[live, 0])
    r = out['rewards_ddr'][:, 0] - out['reward_terms']['goal'][:, 0]
    y = np.where(hit > 0, hit, np.where(goal, 0, 3))
    return r, y, stop, out['kinematics']['goal_distance_m'][:, 0]


@torch.inference_mode()
def record(refs):
    """Keep the formal 48-scene live batch exact. React after accidents in a separate batch."""
    n = len(refs)
    a = np.zeros((90, n, 2), np.float32)
    x = np.zeros((4, n, 1126), np.float32)
    reward = np.zeros((90, n), np.float32)
    live = np.ones(n, bool)
    y = np.full(n, -1)
    end = np.zeros(n, int)
    full = end.copy()
    env = environment(refs)
    try:
        for t in range(90):
            if not live.any():
                break
            obs = env.actor_observations()[:, 0]
            if t in TIMES:
                x[t//20] = obs
            for active in [live & (y < 0), live & (y >= 0)]:
                if active.any():
                    a[t, active] = policy(obs[active])
            r, event, stop, dist = step(env, a[t], live)
            reward[t, live] = r[live]
            done = live & (y < 0) & (stop | (event != 3))
            y[done], end[done] = event[done], t+1
            full[live & stop] = t+1
            live &= ~stop
    finally:
        env.close()
    assert not live.any()
    for j, r in enumerate(refs):
        assert (y[j], end[j]) == (int(r['outcome']), int(r['steps'])), (r, y[j], end[j])
    return a, x, reward, y, end, full


@torch.inference_mode()
def branches(refs, tape, ix, t0, offsets):
    a_ref, x_ref, reward, base, ends, full = tape
    n = len(ix)
    y = np.full(n, -1)
    end = np.zeros(n, int)
    last = end.copy()
    live = np.ones(n, bool)
    changed = ~live
    distance = np.zeros(n)
    seq = np.zeros((4, n, 2), np.float32)
    diff = np.zeros_like(offsets)
    xs = np.zeros((n, 1126), np.float32)
    disc = np.zeros(n)
    cut = np.zeros(n)
    tail = np.zeros(n)
    r0 = np.zeros(n)
    env = environment([refs[i] for i in ix])
    try:
        for t in range(90):
            if not live.any():
                break
            obs = env.actor_observations()[:, 0]
            if t == t0:
                assert live.all() and np.array_equal(obs, x_ref[t//20, ix])
            a = a_ref[t, ix].copy()
            alt = live & changed
            if alt.any():
                a[alt] = policy(obs[alt])
            j = t-t0
            if 0 <= j < 3:
                raw = a[live]
                a[live] = (raw+offsets[live, j]).clip(-1, 1)
                diff[live, j] = a[live]-raw
                changed |= np.any(diff[:, j] != 0, axis=1)
            if 0 <= j <= 3:
                seq[j, live] = a[live]
                if j == 3:
                    xs[live] = obs[live]
            r, ev, stop, d = step(env, a, live)
            if j >= 0:
                disc[live] += .95**j*r[live].astype(float)
                if j == 0:
                    r0[:] = r
                if j >= 3:
                    tail[live] += .95**(j-3)*r[live].astype(float)
            done = live & (y < 0) & (stop | (ev != 3))
            end[done], y[done], distance[done], cut[done] = t+1, ev[done], d[done], disc[done]
            last[live & stop] = t+1
            live &= ~stop
    finally:
        env.close()
    assert not live.any() and (end > t0).all()
    same = ~changed
    orig = ix[same]
    assert (base[orig] == y[same]).all() and (ends[orig] == end[same]).all() and (full[orig] == last[same]).all()
    np.testing.assert_allclose(disc[same], (.95**np.arange(90-t0)) @ reward[t0:, orig], atol=1e-7, rtol=1e-6)
    # Identical executed a0..a3, including on post-accident lives that still count for process Q.
    valid = last > t0+3
    real, wm = np.full(n, np.nan), np.full(n, np.nan)
    if valid.any():
        s = send(seq[:, valid])
        z = ag.model.encode(send(x_ref[t0//20, ix[valid]]), None)
        for a in s[:3]:
            z = ag.model.next(z, a, None)
        wm[valid] = q(z, s[3]).flatten().cpu().numpy()
        real[valid] = q(ag.model.encode(send(xs[valid]), None), s[3]).flatten().cpu().numpy()
    values = dict(y=y, end=end, full=last, dist=distance, R0=r0, R=disc, Rcut=cut, R3=tail, Q3real=real, Q3wm=wm)
    for label, arr in [('d', diff), ('nom', offsets), ('a', seq[:3].transpose(1, 0, 2))]:
        for i, name in enumerate(SLOTS):
            values[label+name] = arr.reshape(n, 6)[:, i]
    values.update(a3a=seq[3, :, 0], a3s=seq[3, :, 1])
    return values


def block(refs, target, batch):
    tape = record(refs)
    ts, maps = np.nonzero(np.array(TIMES)[:, None] < tape[4])
    d = np.array([float(r['initial_distance']) for r in refs], np.float32)[maps]
    amp = ddr['goal_weight'] * np.clip((d-2)/ddr['goal_ramp_m'], 0, 1)
    offsets, predicted = probes(tape[1][ts, maps], tape[0][20*ts, maps], amp[:, None])
    writer = None
    with target.with_suffix('.tmp').open('w', newline='') as f:
        for t0 in TIMES:
            ids = np.flatnonzero(20*ts == t0)
            for k in range(0, len(ids), batch):
                b = ids[k:k+batch]
                ix = maps[b].repeat(M)
                loc = (b[:, None]*M + np.arange(M)).ravel()
                actual = branches(refs, tape, ix, t0, offsets[loc])
                for j, (i, z) in enumerate(zip(ix, loc)):
                    r = refs[i]
                    row = {key: r[key] for key in ['map_id','scenario_id','track_id','bearing_deg','initial_distance']}
                    row.update(t=t0, h=H[j%M], axis=([ 'base' ] + AXES*2)[j%M], amp=amp[z//M])
                    row.update({key: a[j] for key, a in actual.items()})
                    row.update({key: a[z] for key, a in predicted.items()})
                    if writer is None:
                        writer = csv.DictWriter(f, row.keys(), lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
    target.with_suffix('.tmp').replace(target)
    return len(ts)


if __name__ == '__main__':
    model = sys.argv[1]
    start, stop, batch = (list(map(int, sys.argv[2:])) + [0, 768, 8][len(sys.argv)-2:])
    assert model in ['D300','C275','C300'] and 0 <= start < stop <= 768 and start%48 == stop%48 == 0
    out = (Path(__file__).resolve().parent/'out') / model
    out.mkdir(exist_ok=True, parents=True)
    directory, cases = scenarios('dev')
    base = ROOT / ('runs/s1/C' if model[0]=='C' else '../pilot_12/runs/s1/D')
    step_id = int(model[1:])*1000
    refs = read(base/'eval'/str(step_id)/'dev.csv')
    assert list(map(identity, refs)) == list(map(identity, cases))
    ag, ck = load_model(base/'checkpoints'/f'step-{step_id:08d}.pt')
    assert ag.ascve == (model[0]=='C') and not ck['spec']['gru'] and np.isclose(float(ag.discount), .95)
    reader = load_for_eval(ck['readout'], ag.device)
    lam, budget = (ck['pid_readings'][k] for k in ('lambda_eff','d_k'))
    ddr = json.loads(DDR_PARAMS_PATH.read_text())
    print(model, 'lambda', lam, 'budget', budget, 'reward scale', float(ag.scale.value))
    for i in range(start, stop, 48):
        before = monotonic()
        count = block(refs[i:i+48], out/f'act_{i:03}.csv', batch)
        print(model, i, count, 'states', M*count, 'branches', monotonic()-before, 'sec', flush=True)
