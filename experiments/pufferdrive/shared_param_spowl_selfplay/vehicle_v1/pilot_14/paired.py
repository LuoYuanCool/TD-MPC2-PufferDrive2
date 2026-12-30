"""Individual sequences and their mean. Resample maps, retaining all sequences within each."""
import argparse
import csv
from pathlib import Path
import numpy as np

REPS, SEED = 20000, 20261119  # Pilot13 experiment.json


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def write(file, data):
    with file.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def identity(r):
    return int(r['map_id']), r['scenario_id'], int(r['track_id'])


def load(path, keys):
    rows = read(path)
    assert list(map(identity, rows)) == keys, path
    x = np.array([[int(r[k]) for k in ('outcome', 'steps', 'sat_accel', 'sat_steer')] for r in rows])
    assert np.isin(x[:, 0], [0, 1, 2, 3]).all() and np.all((x[:, 1] > 0) & (x[:, 1] <= 90))
    return x


def masks(data):
    # Same definitions as score13.py. Only long/short_large/short_small are a partition.
    dist = np.array([float(r['initial_distance']) for r in data])
    large = np.abs([float(r['bearing_deg']) for r in data]) >= 25
    short = dist < 100
    return dict(all=np.ones(len(data), bool), long=~short, short_large=short & large,
                short_small=short & ~large, small=~large, large=large, short=short,
                under30_large=(dist < 30) & large)


def ci(x):
    return np.nanpercentile(x, (2.5, 97.5), axis=0)


def auc(score, y):
    # Positive/negative ranking, with half credit for equal scores.
    a, b = score[y], np.sort(score[~y])
    if not len(a) or not len(b):
        return np.nan
    return (np.searchsorted(b, a) + np.searchsorted(b, a, side='right')).mean() / (2*len(b))


def calibration(folder):
    valid, train = (read(folder / f'calib_{s}.csv') for s in ('valid', 'train'))
    assert len(valid) == 512 and len(train) == 1024
    assert len({r['scenario_id'] for r in valid + train}) == 1536
    y = np.array([int(r['outcome']) for r in valid])
    scores = []
    for subset, mask in masks(valid).items():
        if subset not in ('all', 'long', 'short_large', 'short_small'):
            continue
        n = mask.sum()
        weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=REPS)
        for key, target in [('g', y == 0), ('p', (y == 1) | (y == 2))]:
            truth = target[mask]
            for prefix in ['', 'real_']:
                x, z = [np.array([float(r[f'{k}_{prefix}{key}']) for r in valid])[mask]
                        for k in ('base', '1024_0')]
                base, updated = (x-truth)**2, (z-truth)**2
                delta = updated - base
                lo, hi = ci(weights @ delta / n)
                scores.append(dict(model=folder.name, subset=subset, maps=n,
                                   metric='goal' if key == 'g' else 'accident',
                                   input='observed' if prefix else 'imagined', rate=truth.mean(),
                                   before=x.mean(), after=z.mean(), brier_before=base.mean(),
                                   brier_after=updated.mean(), delta_brier=delta.mean(), lo95=lo, hi95=hi,
                                   auc_before=auc(x, truth), auc_after=auc(z, truth)))
    write(folder / 'calib_scores.csv', scores)


def contrasts(groups):
    pairs = [(g, 'A') for g in groups]
    if 'B' in groups:
        pairs.extend((g, 'B') for g in groups if g != 'B')
    for g in groups:
        other = 'C1'+g[2:] if g.startswith('C2') else 'C2'+g[1:] if g.startswith('D') else ''
        if other in groups:
            pairs.append((g, other))
    return pairs


def summarize(meta, arrays, weights, scores, pairs):
    # Each arm has shape (sequence, map, field). Both the estimator and each bootstrap
    # draw use averages over paired sequences. No majority vote and no map duplication.
    n = meta['maps']
    safe, acc, boot, outcomes = {}, {}, {}, {}
    for arm, data in arrays.items():
        y, steps, sa, st = data.transpose(2, 0, 1)
        outcomes[arm] = y
        safe[arm] = y == 0
        acc[arm] = (y == 1) | (y == 2)
        counts = np.bincount(y.ravel(), minlength=4) / len(y)
        boot[arm] = weights @ np.stack([safe[arm], acc[arm]], axis=2).mean(0) * (100/n)
        (sl, al), (sh, ah) = ci(boot[arm])
        scores.append(dict(**meta, arm=arm, safe=counts[0], collision=counts[1], offroad=counts[2],
                           timeout=counts[3], safe_pct=100*safe[arm].mean(), accident_pct=100*acc[arm].mean(),
                           safe_lo=sl, safe_hi=sh, accident_lo=al, accident_hi=ah,
                           sat_accel_pct=100*sa.sum()/steps.sum(), sat_steer_pct=100*st.sum()/steps.sum()))
    for arm, ref in contrasts([g for g in arrays if g != 'A']):
        a, b = safe[arm], safe[ref]
        keep, gain, loss = a & b, a & ~b, b & ~a
        nrep = len(a)
        delta = np.where(keep, arrays[arm][:, :, 1] - arrays[ref][:, :, 1], 0)
        (sl, al), (sh, ah) = ci(boot[arm] - boot[ref])
        # Rows are the reference outcome, columns the new outcome, 0/1/2/3 as in eval11.
        trans = np.bincount((4*outcomes[ref]+outcomes[arm]).ravel(), minlength=16) / nrep
        gs, ls = gain.sum()/nrep, loss.sum()/nrep
        assert gs - ls == (a.sum() - b.sum()) / nrep
        both_time = delta[keep]
        time_mean = both_time.mean() if keep.any() else np.nan
        time_median = np.median(both_time) if keep.any() else np.nan
        pairs.append(dict(**meta, comparison=f'{arm}-{ref}', retained=keep.sum()/nrep,
                          gained=gs, lost=ls, net=gs-ls, gained_maps=gain.any(0).sum(),
                          lost_maps=loss.any(0).sum(), flip_maps=(a != b).any(0).sum(),
                          delta_pp=100*(gs-ls)/n, lo95_pp=sl, hi95_pp=sh,
                          accident_pp=100*(acc[arm].mean()-acc[ref].mean()),
                          acc_lo95_pp=al, acc_hi95_pp=ah, common_mean_steps=time_mean,
                          common_median_steps=time_median, common_mean_seconds=.1*time_mean,
                          **{f'n{i//4}{i%4}': v for i, v in enumerate(trans)}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['C300', 'D300'])
    p.add_argument('--groups', nargs='+', default='B C1 C2 D E M F'.split())
    p.add_argument('--steps', nargs='+', type=int)
    p.add_argument('--holdout', action='store_true')
    p.add_argument('--equal', action='store_true', help='radius-matched snapshots, suffix R')
    p.add_argument('--root', type=Path, default=Path('out'))
    args = p.parse_args()
    split = 'holdout' if args.holdout else 'dev'
    folder = args.root / args.model
    if 'F' in args.groups and not args.holdout and not args.equal:
        calibration(folder)
    src = folder / split
    if args.equal:
        split += '_equal'
    anchor = read(src / 'A.csv')
    keys = list(map(identity, anchor))
    assert len(keys) == len({k[0] for k in keys}) == len({k[1] for k in keys}) == (
        256 if args.holdout else 768)
    original = np.repeat(load(src / 'A.csv', keys)[None], 4, axis=0)
    groups = [g for g in args.groups if g != 'A']
    scores, pairs = [], []
    for step in args.steps or ([32] if args.holdout else [1, 32]):
        raw = dict(A=original)
        for g in groups:
            arm = g + 'R' if args.equal else g
            raw[g] = np.stack([load(src / f'{i}_{arm}_{step}.csv', keys) for i in range(4)])
        if 'M' in raw and not args.equal:
            assert np.all(raw['M'] == raw['M'][0]), 'zero gradients should be sequence invariant'
        for subset, mask in masks(anchor).items():
            n = mask.sum()
            if not n:
                continue
            weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=REPS).astype(float)
            for rep in [0, 1, 2, 3, 'mean']:
                ids = slice(None) if rep == 'mean' else slice(rep, rep+1)
                arrays = {g: v[ids][:, mask] for g, v in raw.items()}
                meta = dict(model=args.model, split=split, step=step, subset=subset, maps=n, rep=rep)
                summarize(meta, arrays, weights, scores, pairs)
            del weights
    write(folder / f'{split}_scores.csv', scores)
    write(folder / f'{split}_pairs.csv', pairs)
    for r in pairs:
        if r['subset'] == 'all' and r['rep'] == 'mean':
            print('{model} {split} {step} {comparison} gain {gained} loss {lost} net {net} '
                  'success {delta_pp:.3f} [{lo95_pp:.3f},{hi95_pp:.3f}] '
                  'accident {accident_pp:.3f} [{acc_lo95_pp:.3f},{acc_hi95_pp:.3f}] '
                  'time {common_mean_steps:.2f} steps'.format(**r))


if __name__ == '__main__':
    main()
