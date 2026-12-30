"""Summarize one matched seed. Only the fixed 300K checkpoints enter comparisons."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / 'experiment.json').read_text())
END = PLAN['milestones'][-1]
N = dict(dev=768, test=736, replication=3072, self=736, self_all=4511)
I_MODELS = ('I909', 'I910', 'I911')
OUTCOMES = ('safe', 'collision', 'offroad', 'timeout')


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if rows:
        tmp = path.with_suffix('.tmp')
        with tmp.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(path)


def identity(row):
    return int(row['map_id']), row['scenario_id'], int(row['track_id'])


def references(split):
    vehicle = ROOT.parent
    p10 = vehicle / 'pilot_10_retention'
    if split in ('self', 'self_all'):
        rows = [r for r in read(vehicle / 'pilot_05_ego/tables/vehicles.csv')
                if r['mode'] == 'self_all' and r['label'] == 'ema350' and
                (split == 'self_all' or (r['is_sdc'] == 'True' and r['starts_inside_goal_radius'] == 'False'))]
        for r in rows:
            r['outcome'] = {'safe': '0', 'incident': r['first_event'], 'dnf': '3'}[r['outcome']]
        return {'350K': rows}
    if split == 'replication':
        return {name: read(p10 / 'replication' / ('A.csv' if name == '350K' else f'{name}.csv'))
                for name in ('350K', *I_MODELS)}
    return {'350K': read(vehicle / 'pilot_09_policy/A' / f'{split}.csv'),
            **{name: read(p10 / name / f'{split}.csv') for name in I_MODELS}}


def bootstrap(safe, scenes):
    """Paired scenario bootstrap, conditional on trained models. Resample whole traffic scenes."""
    config = PLAN['bootstrap']
    rng = np.random.default_rng(config['seed'])
    _, idx = np.unique(scenes, return_inverse=True)
    totals = np.zeros((len(set(scenes)), safe.shape[1] + 1), int)
    np.add.at(totals, idx, np.column_stack((safe, np.ones(len(safe), int))))
    # Equal scene-level sufficient statistics have the same contribution to each draw.
    bins, counts = np.unique(totals, axis=0, return_counts=True)
    sampled = rng.multinomial(len(totals), counts / len(totals), size=config['reps']) @ bins
    return sampled[:, :-1] / sampled[:, -1:]


def compare(meta, results, scenes, groups):
    names = list(results)
    y = np.column_stack([r == 0 for r in results.values()]).astype(int)
    draws = bootstrap(y, scenes)
    safe = dict(zip(names, y.T))
    rates = dict(zip(names, draws.T))
    refs = ['350K']
    if 'I909' in results:
        # Arithmetic mean of seed metrics, never a majority vote on outcomes.
        safe['I_mean'] = np.mean([safe[i] for i in I_MODELS], axis=0)
        rates['I_mean'] = np.mean([rates[i] for i in I_MODELS], axis=0)
        refs.extend([*I_MODELS, 'I_mean'])
    pairs = [('B', 'A'), ('C', 'A'), ('D', 'B'), ('D', 'C')]
    pairs += [(g, ref) for g in groups for ref in refs]
    for g, ref in pairs:
        if g in safe and ref in safe:
            d = safe[g] - safe[ref]
            low, high = np.percentile(100 * (rates[g] - rates[ref]), [2.5, 97.5])
            yield dict(**meta, comparison=f'{g}-{ref}', gained=d.clip(min=0).sum(),
                       lost=(-d).clip(min=0).sum(), net=d.sum(), delta_pp=100*d.mean(),
                       low95_pp=low, high95_pp=high)
    if len(groups) == 4:
        d = safe['D'] - safe['B'] - safe['C'] + safe['A']
        boot = rates['D'] - rates['B'] - rates['C'] + rates['A']
        low, high = np.percentile(100 * boot, [2.5, 97.5])
        yield dict(**meta, comparison='D-B-C+A', gained='', lost='', net=d.sum(),
                   delta_pp=100*d.mean(), low95_pp=low, high95_pp=high)


def summarize(base):
    summary, effects = [], []
    curves = {g: {} for g in 'ABCD'}
    for split in N:
        for step in (PLAN['milestones'] if split == 'dev' else [END]):
            paths = {g: base / g / 'eval' / str(step) / f'{split}.csv' for g in 'ABCD'}
            groups = {g: read(p) for g, p in paths.items() if p.exists()}
            if not groups:
                continue
            data = {**groups, **references(split)}
            for rows in data.values():
                rows.sort(key=identity)
            anchor = next(iter(groups.values()))
            keys = list(map(identity, anchor))
            assert len(keys) == len(set(keys)) == N[split], (split, step)
            scenes = np.array([s for _, s, _ in keys])
            bearing = np.abs([float(r['bearing_deg']) for r in anchor])
            dist = np.array([float(r['initial_distance']) for r in anchor])
            large = bearing >= 25
            subsets = {'all': np.ones(len(keys), bool), 'small': bearing < 25, 'large': large,
                       'large_10_30m': large & (dist >= 10) & (dist < 30)}
            results = {}
            saturation = {}
            for g, rows in data.items():
                assert list(map(identity, rows)) == keys, (split, step, g)
                if g in groups:
                    assert np.array_equal(np.abs([float(r['bearing_deg']) for r in rows]), bearing)
                    saturation[g] = np.array([[int(r[f]) for f in ('sat_accel', 'sat_steer', 'steps')] for r in rows])
                results[g] = np.array([int(r['outcome']) for r in rows])
                assert np.isin(results[g], [0, 1, 2, 3]).all()
                if split == 'dev' and g in groups:
                    curves[g][step] = 100 * (results[g] == 0).mean()
                if g in groups:
                    c = np.bincount(results[g], minlength=4)
                    print(split, step, g, c.tolist(), f'{100*c[0]/len(keys):.2f}%')
            for name, mask in subsets.items():
                n = int(mask.sum())
                if not n:
                    continue
                meta = dict(split=split, step=step, subset=name, n=n, scenarios=len(set(scenes[mask])))
                values = {g: y[mask] for g, y in results.items()}
                for g, y in values.items():
                    if g not in groups and step != END:
                        continue
                    row = dict(**meta, group=g, source='pilot11' if g in groups else 'historical')
                    for outcome, count in zip(OUTCOMES, np.bincount(y, minlength=4)):
                        row[outcome] = count
                        row[outcome + '_pct'] = 100 * count / n
                    row['sat_accel_pct'] = row['sat_steer_pct'] = ''
                    if g in groups:
                        accel, steer, total = saturation[g][mask].sum(axis=0)
                        row.update(sat_accel_pct=100*accel/total, sat_steer_pct=100*steer/total)
                    summary.append(row)
                if step == END:
                    effects.extend(compare(meta, values, scenes[mask], groups))
    convergence = []
    for g, curve in curves.items():
        if not curve:
            continue
        steps, pct = np.array(list(curve.items())).T
        peak = max(curve, key=curve.get)
        # Duration-normalized trapezoidal area over observed checkpoints only.
        area = np.average((pct[:-1]+pct[1:])/2, weights=np.diff(steps)) if len(steps) > 1 else ''
        convergence.append(dict(group=g, observations=len(curve), start_step=min(curve), last_step=max(curve),
                           start_pct=pct[0], last_pct=pct[-1], peak_step=peak, peak_pct=curve[peak],
                           peak_to_last_pp=pct[-1]-curve[peak], mean_curve_pct=area))
    write(base / 'summary.csv', summary)
    write(base / 'effects.csv', effects)
    write(base / 'convergence.csv', convergence)
    if not summary:
        print('No completed evaluations yet.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed_dir', type=Path)
    summarize(parser.parse_args().seed_dir)
