"""Pilot15 held-out paired evaluation, one traffic mode and one split per call."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / 'out'
TEACHERS = ('P350', 'D300', 'C275', 'C300')
METRICS = ('safe', 'collision', 'offroad', 'timeout', 'accident')
SEED, REPS = 15007, 20000


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def save(p, rows):
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def key(r):
    return int(r['map_id']), r['scenario_id'], int(r['track_id'])


def bootstrap(x, rng):
    # x[map, metric] retains the mean over all paired parent models. Sampling
    # identical row vectors by multiplicity gives the map bootstrap exactly.
    vals, cnt = np.unique(x, axis=0, return_counts=True)
    w = rng.multinomial(len(x), cnt / len(x), size=REPS)
    return np.percentile(w @ vals * (100 / len(x)), [2.5, 97.5], axis=0)


def outcomes(y):
    return np.stack([y == i for i in range(4)] + [(y == 1) | (y == 2)], axis=-1)


def summarize(info, group, scores, pairs, rng):
    # group[arm] is shaped [parent, map, (outcome, steps)].
    indicators = {}
    for arm, raw in group.items():
        rates = outcomes(raw[:, :, 0]).mean(0)
        indicators[arm] = rates
        lo, hi = bootstrap(rates, rng)
        row = dict(**info, arm=arm)
        for j, metric in enumerate(METRICS):
            row[metric] = rates[:, j].sum()
            row[metric + '_pct'] = rates[:, j].mean() * 100
            row[metric + '_lo95'] = lo[j]
            row[metric + '_hi95'] = hi[j]
        scores.append(row)
    for arm in group:
        for ref in group:
            if arm <= ref:
                continue
            # Include D-E rather than E-D to match the prespecified sign.
            a, b = ('D', 'E') if (arm, ref) == ('E', 'D') else (arm, ref)
            new, old = group[a], group[b]
            y, z = new[:, :, 0], old[:, :, 0]
            gain, loss = (y == 0) & (z != 0), (y != 0) & (z == 0)
            both = (y == 0) & (z == 0)
            delta = np.column_stack([indicators[a] - indicators[b], gain.mean(0), loss.mean(0)])
            lo, hi = bootstrap(delta, rng)
            change = (new[:, :, 1] - old[:, :, 1])[both]
            trans = np.bincount((4*z + y).ravel(), minlength=16) / len(y)
            row = dict(**info, comparison=f'{a}-{b}', retained=both.sum()/len(y),
                       gained=gain.sum()/len(y), lost=loss.sum()/len(y),
                       net=(gain.sum()-loss.sum())/len(y), gained_maps=gain.any(0).sum(),
                       lost_maps=loss.any(0).sum(), flip_maps=(gain | loss).any(0).sum(),
                       common_mean_seconds=change.mean()*.1 if len(change) else np.nan)
            assert np.isclose(row['net'], delta[:, 0].sum())
            for j, metric in enumerate(METRICS + ('gained', 'lost')):
                row[metric + '_pp'] = delta[:, j].mean()*100
                row[metric + '_lo95_pp'] = lo[j]
                row[metric + '_hi95_pp'] = hi[j]
            row.update({f'n{i//4}{i%4}': v for i, v in enumerate(trans)})
            pairs.append(row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', choices=['smoke', 'valid', 'blind'])
    p.add_argument('traffic', choices=['womd', 'self'])
    p.add_argument('--parents', nargs='+', default=['I909', 'I910', 'I911'])
    p.add_argument('--arms', default='ABCDE')
    p.add_argument('--selected', nargs='+', choices=TEACHERS, default=TEACHERS)
    args = p.parse_args()
    folder = OUT / ('eval_' + args.split) / args.traffic
    roster = read(folder / 'P350.csv')
    keys = list(map(key, roster))
    assert len(keys) == len({k[0] for k in keys}) == len({k[1] for k in keys})
    assert len(keys) == (32 if args.split == 'smoke' else 2048)
    dist = np.array([float(r['initial_distance']) for r in roster])
    angle = np.array([float(r['bearing_deg']) for r in roster])
    turn = np.abs(angle) >= 25
    masks = dict(all=np.ones(len(keys), bool), short_large=(dist < 100) & turn,
                 under30_large=(dist < 30) & turn, short_small=(dist < 100) & ~turn, long=dist >= 100)

    def load(name):
        records = read(folder / f'{name}.csv')
        assert list(map(key, records)) == keys, name
        assert np.array_equal(dist, [float(r['initial_distance']) for r in records])
        assert np.array_equal(angle, [float(r['bearing_deg']) for r in records])
        return np.array([[int(r['outcome']), int(r['steps'])] for r in records])

    tables = {t: load(t) for t in TEACHERS}
    masks['all4_failed'] = np.logical_and.reduce([tables[t][:, 0] != 0 for t in TEACHERS])
    if set(args.selected) != set(TEACHERS):
        masks['selected_failed'] = np.logical_and.reduce([tables[t][:, 0] != 0 for t in args.selected])
    for name in args.parents:
        for arm in args.arms:
            tag = f'{name}_{arm}'
            tables[tag] = load(tag)
    wide = [dict(map_id=k[0], scenario_id=k[1], track_id=k[2], initial_distance=dist[i],
                 bearing_deg=angle[i], **{sub: int(m[i]) for sub, m in masks.items()},
                 **{name: x[i, 0] for name, x in tables.items()}) for i, k in enumerate(keys)]
    save(folder / 'paired.csv', wide)
    rng = np.random.default_rng(SEED)
    scores, pairs = [], []
    for subset, mask in masks.items():
        if not mask.any():
            continue
        meta = dict(split=args.split, traffic=args.traffic, subset=subset, maps=mask.sum())
        for t in TEACHERS:
            summarize(dict(**meta, parent=t, parents=1), {'teacher': tables[t][None, mask]}, scores, pairs, rng)
        for name in args.parents + (['mean'] if len(args.parents) > 1 else []):
            parents = args.parents if name == 'mean' else [name]
            group = {a: np.stack([tables[f'{h}_{a}'][mask] for h in parents]) for a in args.arms}
            summarize(dict(**meta, parent=name, parents=len(parents)), group, scores, pairs, rng)
    save(folder / 'scores.csv', scores)
    if pairs:
        save(folder / 'pairs.csv', pairs)
    (folder / 'stats.json').write_text(json.dumps(dict(**vars(args), seed=SEED, reps=REPS,
        subgroup_maps={sub: int(m.sum()) for sub, m in masks.items()}), indent=2))
    for r in pairs:
        if r['subset'] == 'all' and r['comparison'] in ('B-A', 'C-B', 'D-A', 'D-B', 'D-C', 'D-E'):
            print('{traffic} {parent} {comparison} gained {gained:.2f} lost {lost:.2f} net {net:.2f} '
                  'safe {safe_pp:.3f} [{safe_lo95_pp:.3f},{safe_hi95_pp:.3f}] '
                  'acc {accident_pp:.3f} [{accident_lo95_pp:.3f},{accident_hi95_pp:.3f}]'.format(**r))


if __name__ == '__main__':
    main()
