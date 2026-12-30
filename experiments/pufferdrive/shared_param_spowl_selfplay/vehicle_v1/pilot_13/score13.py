"""Compare C with the same-step Pilot12-D on identical (map, scene, track) keys."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from results12 import BASE as P12, OUTCOMES, SIZES
from summary11 import bootstrap, identity, read, write

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'runs/s1'
P10 = ROOT.parent/'pilot_10_retention'
STEPS = json.loads((ROOT/'experiment.json').read_text())['milestones']


def aligned(rows, keys):
    ordered = sorted(rows, key=identity)
    assert list(map(identity, ordered)) == keys
    return ordered


def outcomes(rows):
    y = np.array([int(r['outcome']) for r in rows])
    assert np.isin(y, [0, 1, 2, 3]).all()
    return y


def historical(split, keys):
    def failed(path):
        return outcomes(aligned(read(path), keys)) != 0

    paths = [P10/'replication'/f'I{s}.csv' if split == 'replication'
             else P10/f'I{s}/test.csv' for s in (909, 910, 911)]
    failures = np.array([failed(p) for p in paths])
    i_fail = failures.all(0)
    p12_fail = np.logical_and.reduce([failed(P12/g/'eval/300000'/f'{split}.csv') for g in 'ABCDE'])
    masks = dict(I3_failed=i_fail, I3_safe=~failures.any(0), I3_P12_all_failed=i_fail & p12_fail)
    if split == 'test':
        with (BASE.parent/'paired08.csv').open(encoding='utf-8-sig') as f:
            old = aligned(csv.DictReader(f), keys)
        masks['common61'] = np.array([r['common7'] == '1' for r in old])
        masks['old35'] = np.array([r['pilot07_35'] == '1' for r in old])
        assert masks['common61'].sum() == 61 and masks['old35'].sum() == 35
    return masks


def compare(step, split):
    path = Path('eval')/str(step)/f'{split}.csv'
    rows = sorted(read(BASE/'C'/path), key=identity)
    keys = list(map(identity, rows))
    assert len(set(keys)) == len(keys) == SIZES[split]
    scenes = np.array([s for _, s, _ in keys])
    dist = np.array([float(r['initial_distance']) for r in rows])
    bearing = np.array([float(r['bearing_deg']) for r in rows])
    large, short = np.abs(bearing) >= 25, dist < 100
    masks = dict(all=np.ones(len(rows), bool), small=~large, large=large, short=short,
                 long=~short, short_large=short & large, short_small=short & ~large,
                 under30_large=(dist < 30) & large)
    if split in ('test', 'replication'):
        masks.update(historical(split, keys))
    data = {'C': outcomes(rows)}
    # D has no 225K or 275K snapshots. Never substitute nearby checkpoints.
    if step not in (225000, 275000):
        baseline = BASE if step == 210000 else P12
        old = aligned(read(baseline/'D'/path), keys)
        assert np.array_equal(dist, [float(r['initial_distance']) for r in old])
        assert np.array_equal(bearing, [float(r['bearing_deg']) for r in old])
        data['D'] = outcomes(old)
    if split != 'dev':
        write(BASE/f'paired_{split}.csv', [
            dict(map_id=m, scenario_id=s, track_id=t, distance=dist[i], bearing=bearing[i],
                 D=data['D'][i], C=data['C'][i], **{k: int(v[i]) for k, v in masks.items() if k != 'all'})
            for i, (m, s, t) in enumerate(keys)])
    for subset, ix in masks.items():
        n = int(ix.sum())
        if not n:
            continue
        result = dict(step=step, split=split, subset=subset, n=n, scenes=len(set(scenes[ix])))
        for group, y in data.items():
            counts = np.bincount(y[ix], minlength=4)
            result.update({f'{group}_{k}': v for k, v in zip(OUTCOMES, counts)})
            result[f'{group}_safe_pct'] = 100*counts[0]/n
        if 'D' in data:
            c, d = data['C'][ix] == 0, data['D'][ix] == 0
            gained, lost = (c & ~d).sum(), (~c & d).sum()
            draws = bootstrap(np.column_stack([c, d]), scenes[ix])
            lo, hi = np.percentile(100*(draws[:, 0]-draws[:, 1]), [2.5, 97.5])
            result.update(gained=gained, lost=lost, net=gained-lost,
                          delta_pp=100*(gained-lost)/n, low95_pp=lo, high95_pp=hi)
        if subset == 'all':
            print(result)
        yield result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final', action='store_true', help='require all milestones and final evaluations')
    args = parser.parse_args()
    scores = []
    for step in STEPS:
        if args.final or (BASE/'C/eval'/str(step)/'dev.csv').is_file():
            scores.extend(compare(step, 'dev'))
    if args.final:
        for split in ('test', 'replication', 'self', 'self_all'):
            scores.extend(compare(300000, split))
    write(BASE/'scores.csv', scores)
