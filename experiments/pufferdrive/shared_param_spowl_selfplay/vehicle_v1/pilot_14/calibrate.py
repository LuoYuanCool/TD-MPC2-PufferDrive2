"""F supplement: head14.py 1024_0, fitted on each frozen Actor's own self-play."""
import argparse
import contextlib
import csv
import os
from pathlib import Path
import sys
import numpy as np
import torch


def checkpoint_dir(root, model):
    return root / ('runs/s1/C' if model == 'C300' else '../pilot_12/runs/s1/D') / 'checkpoints'


def cohorts(root, model, dev):
    from eval11 import scenarios
    state = torch.load(checkpoint_dir(root, model) / 'resume.pt', mmap=True,
                       weights_only=False, map_location='cpu')['simulator']['cv4']
    order, pos = state['map_order'], state['map_cursor']
    assert len(set(order)) == 10000 and (model != 'C300' or pos == 4790)
    exclude = {int(r['map_id']) for r in dev}
    # Only scenario identities are used to enforce the split. No evaluation outcomes.
    forbidden = {r['scenario_id'] for split in ('test', 'replication') for r in scenarios(split)[1]}
    forbidden.update(r['scenario_id'] for r in dev)
    with (root.parent / 'manifests/train.csv').open() as f:
        table = {int(r['map_id']): dict(r, cohort='train') for r in csv.DictReader(f)
                 if r['is_sdc'] == 'True' and float(r['initial_distance']) >= 2
                 and int(r['map_id']) not in exclude and r['scenario_id'] not in forbidden}
    rng = np.random.default_rng(32011)
    train, valid = ([table[k] for k in rng.permutation(a) if k in table]
                    for a in (order[:pos], order[pos:]))
    assert len({r['scenario_id'] for r in train + valid}) == len(train) + len(valid)
    print(model, 'cursor', pos, 'eligible train/valid', len(train), len(valid), flush=True)
    return train, valid


def held_out(root, dev):
    # Each model excludes its opened maps plus head14's 32 smoke and 512 validation cases.
    c, d = [cohorts(root, m, dev)[1][544:] for m in ('C300', 'D300')]
    common = {r['scenario_id'] for r in d}
    candidates = sorted((r for r in c if r['scenario_id'] in common), key=lambda r: int(r['map_id']))
    idx = np.random.default_rng(140303).choice(len(candidates), 256, replace=False)
    return [dict(candidates[i], cohort='holdout') for i in idx]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['D300', 'C300'])
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    os.environ['P11_WOMD'] = '0'
    from unittest.mock import patch
    from eval11 import scenarios, rollout
    from model13 import ROOT, load_model, tail_action, model11
    from model11 import VehicleEnv
    from learner12 import task_scores, safety_members, integrate12
    from learner13 import task_error
    from C_v11.readout import load_for_eval
    from summary11 import write, identity
    model11.env._private_bridge.__globals__['BUILD'] = Path(__file__).resolve().parent / 'cache'
    dest = (Path(__file__).resolve().parent/'out') / args.model
    if args.smoke:
        dest = dest / 'smoke'
    dest.mkdir(parents=True, exist_ok=True)
    ag, ck = load_model(checkpoint_dir(ROOT, args.model) / 'step-00300000.pt')
    read = load_for_eval(ck['readout'], ag.device)
    directory, dev = scenarios('dev')
    train, valid = cohorts(ROOT, args.model, dev)
    N, V, batch = (64, 32, 16) if args.smoke else (1024, 512, 64)
    if not args.smoke:
        valid = valid[32:]

    @torch.no_grad()
    def get(rows):
        xs, acts = [], []

        class Tape(VehicleEnv):
            def step_all_agents(self, a, lanes):
                if len(xs) < 4:
                    ids = np.arange(len(rows)), np.asarray(self.targets, int)
                    xs.append(self.actor_observations()[ids].copy())
                    acts.append(a[ids].copy())
                return super().step_all_agents(a, lanes)

        with patch('model11.VehicleEnv', Tape), contextlib.redirect_stdout(sys.stderr):
            records = [r for r in rollout(ag, False, directory, rows, True) if r['is_sdc']]
        assert list(map(identity, records)) == list(map(identity, rows)) and len(xs) == 4
        return records, np.stack(xs), np.stack(acts)

    def collect(rows, target, clean):
        tape = []
        for i in range(0, len(rows), 16):
            rec, xs, ac = get(rows[i:i+16])
            tape.extend((r, xs[:, j], ac[:, j]) for j, r in enumerate(rec)
                        if not clean or r['steps'] > 3)
            if len(tape) >= target:
                break
        assert len(tape) >= target
        rec, xs, ac = zip(*tape[:target])
        print('collected', target, 'of', i + 16, flush=True)
        return rec, torch.as_tensor(np.stack(xs, axis=1), device=ag.device), torch.as_tensor(
            np.stack(ac, axis=1), device=ag.device)

    @torch.no_grad()
    def obs(data):
        rows, x, a = data
        z0 = ag.model.encode(x[0], None)
        z = ag.model.encode(x[3], None)
        ctx = tail_action(ag, z0, a[:3], a[3])
        y = torch.tensor([r['outcome'] for r in rows], device=ag.device)
        n = torch.tensor([r['steps'] for r in rows], device=ag.device)
        return z, ctx, y, n

    @torch.no_grad()
    def imagine(data):
        z0 = z = ag.model.encode(data[1][0], None)
        seq, events = [], []
        for _ in range(3):
            a = ag.model._pi(z)[:, :2].tanh()
            seq.append(a)
            r, e = read(z, a)
            z = ag.model.next(z, a, None)
            events.append((r, e, ag.before_deadline(z)))
        ctx = tail_action(ag, z0, seq, ag.model._pi(z)[:, :2].tanh())
        return z, ctx, ag.before_deadline(z0), events

    tr, te = collect(train, N, True), collect(valid, V, False)
    write(dest / 'calib_train.csv', tr[0])
    zt, ct, y, n = obs(tr)
    zv, cv, yv, nv = obs(te)
    zi, ci, live, events = imagine(te)
    labels = torch.where(y == 0, n - 4, y + 89)
    target = (labels[:, None] == ag.bins).float()
    risk = ((y == 1) | (y == 2)).float()
    assert target.shape == (N, 93) and (target.sum(-1) == 1).all()
    heads = {k: getattr(ag.model, k) for k in ('task_values', 'cost_values')}
    params = [p for h in heads.values() for p in h.parameters()]
    start = [p.detach().clone() for p in params]

    @torch.no_grad()
    def estimate():
        def values(z, c):
            return task_scores(ag, z, c)[1], safety_members(ag, z, c, detach=True)[0].mean(0)
        g, p = values(zv, cv)
        g = torch.where(nv[:, None] > 3, g, (yv == 0).float()[:, None])
        p = torch.where(nv[:, None] > 3, p, ((yv == 1) | (yv == 2)).float()[:, None])
        gi, pi = values(zi, ci)
        _, goal, acc = integrate12(events, live, live, lambda: (gi*0, gi, pi), 'D')
        pred = torch.cat([goal, acc, g, p], dim=1)
        assert torch.isfinite(pred).all()
        return pred.cpu().numpy()

    preds = {'base': estimate()}
    opt = torch.optim.Adam(params, lr=ag.cfg.lr)
    steps = []
    for b in np.split(np.random.default_rng(711).permutation(np.arange(N)), N // batch):
        j = torch.as_tensor(b, device=ag.device)
        task = task_error(ag, zt[j], ct[j], target[j]).mean()
        logits = ag.predictions(zt[j], ct[j], 'cost_values')[..., 0]
        cost = torch.nn.functional.binary_cross_entropy_with_logits(logits, risk[j].expand_as(logits))
        opt.zero_grad(set_to_none=True)
        (.1*task + .1*cost).backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 20, error_if_nonfinite=True)
        opt.step()
        steps.append(dict(step=len(steps)+1, task=float(task.detach()), cost=float(cost.detach()),
                          norm=float(norm), lr=ag.cfg.lr, rows=' '.join(map(str, b))))
    preds['1024_0' if not args.smoke else '64_0'] = estimate()
    write(dest / 'calib_steps.csv', steps)
    torch.save({k: h.state_dict() for k, h in heads.items()}, dest / 'heads.pt')
    with torch.no_grad():
        for p, value in zip(params, start):
            p.copy_(value)
        assert np.array_equal(estimate(), preds['base'])
        saved = torch.load(dest / 'heads.pt', map_location='cpu', weights_only=False)
        for k, h in heads.items():
            h.load_state_dict(saved[k])
        assert np.array_equal(estimate(), list(preds.values())[-1])
    result = []
    for i, r in enumerate(te[0]):
        row = dict(r)
        for name, v in preds.items():
            for metric, val in zip(('g', 'p', 'real_g', 'real_p'), v[i]):
                row[f'{name}_{metric}'] = val
        result.append(row)
    write(dest / 'calib_valid.csv', result)
    for name, vals in preds.items():
        truth = np.column_stack(((yv == 0).cpu().numpy(), ((yv == 1) | (yv == 2)).cpu().numpy()))
        print(name, 'Brier goal/risk, imagined then observed',
              ((vals - np.tile(truth, 2))**2).mean(0), flush=True)


if __name__ == '__main__':
    main()
