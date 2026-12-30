"""Frozen 300K models, dev maps only. Logged traffic, first life, one perturbation per axis."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

os.environ['P11_WOMD'] = '1'
from model13 import load_model, tail_action
from model11 import VehicleEnv, B_P
from all_agents_env import DDR_PARAMS_PATH
from eval11 import scenarios, rollout
from summary11 import identity, read, write
from learner12 import integrate12, task_scores, safety_members
from C_v11.readout import load_for_eval
from common import math as tdmath
from measure12 import compare

BASE = Path(__file__).resolve().parent
OUT = BASE/'runs'
DIRS = {'D': BASE.parent/'pilot_12/runs/s1/D', 'C': OUT/'s1/C'}
OFFSETS = np.array([[0, 0], [-.2, 0], [.2, 0], [0, -.05], [0, .05]], np.float32)


def branches(ag, directory, cases, refs):
    """Reuse the deterministic evaluator, injecting offsets only after each of the first 3 decisions."""
    offsets = np.tile(OFFSETS, (len(cases), 1))
    actions = np.zeros((4, len(offsets), 2), np.float32)
    obs = {t: np.empty((len(offsets),1126),np.float32) for t in (0,3)}

    class Probe(VehicleEnv):
        tick = 0

        def step_all_agents(self, a, lanes):
            t = self.tick
            if t in (0, 3):
                obs[t][i::5] = self.actor_observations()[:, 0]
            if i and t < 3:
                a[lanes, 0] = (a[lanes, 0] + offset).clip(-1, 1)
            if t < 4:
                actions[t, i::5] = a[:, 0]
            self.tick += 1
            return super().step_all_agents(a, lanes)

    with patch('model11.VehicleEnv', Probe):
        # Keep 48 scenes in the exact evaluation order. Interleaving all 5
        # branches changes the GEMM shape and can move terminal steps.
        rows = [None]*len(offsets)
        for i, offset in enumerate(OFFSETS):
            rows[i::5] = rollout(ag, False, directory, cases, False)
    for actual, parent in zip(rows[::5], refs, strict=True):
        assert identity(actual) == identity(parent)
        assert (actual['outcome'], actual['steps']) == (int(parent['outcome']), int(parent['steps'])), actual
    return rows, obs, actions, offsets


def values(ag, z, a):
    return task_scores(ag, z, a)[1], safety_members(ag, z, a, detach=True)[0].mean(0)


def imagined(ag, reader, lam, z0, amp, offsets):
    """Own-policy feedback. Differentiate each one-sided perturbation at zero amplitude."""
    def scores(size, cut):
        z = z0
        prefix, steps = [], []
        for _ in range(3):
            pi = ag.model._pi(z)[:, :2].tanh()
            # At exactly +/-1 the outward one-sided derivative of clipping is zero.
            feasible = pi * offsets.sign() < 1
            a = (pi + size * offsets * feasible).clamp(-1, 1)
            prefix.append(a.detach() if cut else a)
            r, event = reader(z, a)
            z = ag.model.next(z, a, None)
            steps.append((r, event, ag.before_deadline(z)))

        def tail():
            a3 = ag.model._pi(z)[:, :2].tanh()
            logits = ag.model.Q(z, a3, None, return_type='all', detach=True)
            q = tdmath.two_hot_inv(logits, ag.cfg).mean(0)
            return q, *values(ag, z, tail_action(ag, z0, prefix, a3))

        valid = ag.before_deadline(z0)
        d, g, p = integrate12(steps, valid, valid, tail, 'D')
        return torch.cat((g, p, ag.scale(d + amp*g) - lam*p/B_P), 1)

    with torch.no_grad():
        pred = scores(1., False)
    size = torch.zeros_like(amp, requires_grad=True)
    full = scores(size, False)
    result = {}
    for j, name in enumerate(('goal', 'risk', 'utility')):
        result[name] = pred[:, j]
        result[name+'_slope'] = torch.autograd.grad(full[:, j].sum(), size, retain_graph=True)[0][:, 0]
    if ag.ascve:
        cut = scores(size, True)
        assert torch.equal(full, cut)
        result['utility_cut'] = torch.autograd.grad(cut[:, 2].sum(), size)[0][:, 0]
    return result


@torch.no_grad()
def cross_scores(agents, x0, x3, actions):
    """Both critics see identical executed a0..a3, including the return-to-policy action."""
    scores = {}
    for arm, (ag, _, _) in agents.items():
        z0 = ag.model.encode(x0, None)
        real = ag.model.encode(x3, None)
        pred = z0
        for a in actions[:3]:
            pred = ag.model.next(pred, a, None)
        aug = tail_action(ag, z0, actions[:3], actions[3])
        tests = [(arm+'_wm', pred, aug), (arm+'_real', real, aug)]
        if ag.ascve:
            # Zero only a0..a2, preserving z0, then remove the complete context as a separate sensitivity check.
            tests += [('C_no_actions', real, tail_action(ag, z0, torch.zeros_like(actions[:3]), actions[3])),
                      ('C_no_context', real, actions[3])]
        for name, z, a in tests:
            g, p = values(ag, z, a)
            scores[name+'_goal'] = g[:, 0]
            scores[name+'_risk'] = p[:, 0]
        scores[arm+'_latent_mse'] = (real[:, :512]-pred[:, :512]).square().mean(1)
    return scores


def batch(agents, owner, directory, cases, refs, params):
    ag, reader, lam = agents[owner]
    rows, obs, acts, offsets = branches(ag, directory, cases, refs)
    d = np.array([r['initial_distance'] for r in rows], np.float32)
    amp = params['goal_weight'] * np.clip((d-2)/params['goal_ramp_m'], 0, 1)
    x0 = torch.as_tensor(obs[0], device=ag.device)
    with torch.no_grad():
        z0 = ag.model.encode(x0, None)
    pred = imagined(ag, reader, lam, z0, torch.as_tensor(amp[:, None], device=ag.device),
                    torch.as_tensor(offsets, device=ag.device))
    # No closed-loop score above sees a future observation. Limit tail checks to clean lives.
    live = np.array([r['steps'] > 3 for r in rows])
    live &= live[::5].repeat(5)
    idx = np.flatnonzero(live)
    extra = cross_scores(agents, x0[idx], torch.as_tensor(obs[3][idx], device=ag.device),
                         torch.as_tensor(acts[:, idx], device=ag.device))
    for k, v in extra.items():
        pred[k] = torch.zeros_like(pred['goal'])
        pred[k][idx] = v
    arr = torch.stack(list(pred.values()), 1).cpu().numpy()
    assert np.isfinite(arr).all()
    for i, r in enumerate(rows):
        ref = i - i % 5
        if ref == i:
            continue
        out = dict(owner=owner, map_id=r['map_id'], scenario_id=r['scenario_id'], track_id=r['track_id'],
                   accel=offsets[i, 0], steer=offsets[i, 1], original=rows[ref]['outcome'], result=r['outcome'],
                   original_steps=rows[ref]['steps'], steps=r['steps'], both_live=int(live[i]),
                   change=np.abs(acts[:3, i]-acts[:3, ref]).sum())
        for t in range(3):
            out[f'base_accel{t}'],out[f'base_steer{t}'] = acts[t,ref]
        for j, k in enumerate(pred):
            out[k] = arr[i, j] if live[i] or k not in extra else ''
            if not k.endswith(('_slope', '_cut', '_mse')):
                out['delta_'+k] = arr[i, j]-arr[ref, j] if live[i] or k not in extra else ''
        yield out


def summarize(rows, owner):
    def field(name):
        return np.array([r[name] for r in rows])

    ids = field('map_id')
    y = (field('result') == 0).astype(int) - (field('original') == 0)
    risk = np.isin(field('result'), [1, 2]).astype(int) - np.isin(field('original'), [1, 2])
    change = y != 0
    metrics = []
    if owner == 'C':
        cut = field('utility_cut')
        direct = field('utility_slope') - cut
        denom = np.linalg.norm(cut) * np.linalg.norm(direct)
        print('C directional utility derivatives, full/cut/direct norms and direct-cut cosine',
              np.linalg.norm(field('utility_slope')), np.linalg.norm(cut), np.linalg.norm(direct),
              direct @ cut / denom if denom else None)
    for tag, mask in [('flip', change), ('rescue', y > 0), ('loss', y < 0),
                      ('steer', change & (field('steer') != 0)), ('accel', change & (field('accel') != 0))]:
        if not mask.any():
            print(owner, tag, 'no informative pairs')
            continue
        print(owner, tag, 'n, maps, own rank/slope counts', mask.sum(), len(set(ids[mask])),
              {k: int(((field(k)*y > 0) & mask).sum()) for k in
               ('delta_goal', 'goal_slope', 'delta_utility', 'utility_slope')})
        for mode in ('wm', 'real'):
            a, b = [(field('delta_'+g+'_'+mode+'_goal')*y > 0)[None] for g in 'DC']
            compare(metrics, owner+'_'+tag+'_'+mode, ids, a, b, mask)
    for end, target, truth in [('goal', y, field('result') == 0),
                               ('risk', risk, np.isin(field('result'), [1, 2]))]:
        for left, right in [('D_real', 'C_real'), ('C_no_actions', 'C_real'), ('C_no_context', 'C_real')]:
            names = [k+'_'+end for k in (left, right)]
            tag = f'{owner}_{left}_vs_{right}_{end}'
            if target.any() and (end != 'goal' or left != 'D_real'):  # Already reported in flip_real.
                a, b = [(field('delta_'+k)*target > 0)[None] for k in names]
                compare(metrics, tag+'_rank', ids, a, b, target != 0)
            a, b = [((field(k)-truth)**2)[None] for k in names]
            compare(metrics, tag+'_brier', ids, a, b, np.ones(len(ids), bool))
    return metrics


def main():
    directory, cases = scenarios('dev')
    params = json.loads(DDR_PARAMS_PATH.read_text())
    agents = {}
    for owner, path in DIRS.items():
        ag, saved = load_model(path/'checkpoints/step-00300000.pt')
        assert saved['gradient_updates'] == 300000 and ag.ascve == (owner == 'C')
        agents[owner] = (ag, load_for_eval(saved['readout'], ag.device), saved['pid_readings']['lambda_eff'])
    summary = []
    for owner, path in DIRS.items():
        refs = read(path/'eval/300000/dev.csv')
        assert len(refs) == len(cases)
        rows = []
        for j in range(0, len(cases), 48):
            rows.extend(batch(agents, owner, directory, cases[j:j+48], refs[j:j+48], params))
            if len(rows) % 384 == 0:
                print(owner, len(rows), 'dev pairs')
        write(OUT/f'mechanism_{owner}.csv', rows)
        valid = [r for r in rows if r['both_live'] and r['change'] > 0]
        print(owner, 'both clean and modified', len(valid))
        summary.extend(summarize(valid, owner))
    write(OUT/'mechanism_paired.csv', summary)


if __name__ == '__main__':
    main()
