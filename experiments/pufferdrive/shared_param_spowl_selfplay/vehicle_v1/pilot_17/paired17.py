"""Map-paired reports. The three I policies always stay together in a map draw."""
import json
import numpy as np
from cohorts17 import DIAG, ROOT, OUT, SIZES, digest, key, read, write

PARENTS = ('I909', 'I910', 'I911')
METRICS = ('safe', 'collision', 'offroad', 'timeout', 'accident')
REPS, SEED = 20000, 17002


def strata(rows):
    dist, angle, speed = np.array([[float(r['initial_distance']), abs(float(r['bearing_deg'])),
                                    float(r['v0'])] for r in rows]).T
    large = angle >= 25
    near = (dist < 30) & large
    return dict(all=np.ones(len(rows), bool), near=near, other_turn=(dist >= 30) & (dist < 100) & large,
                small=(dist < 100) & ~large, long=dist >= 100, turn=(dist < 100) & large,
                near45=near & (angle >= 45), extreme=near & (angle >= 45) & (speed >= 2))


def boot(x, rng):
    # Each input row is a distinct map. Compress identical metric vectors
    # by their multiplicities before drawing the paired bootstrap.
    v, counts = np.unique(x, axis=0, return_counts=True)
    draws = rng.multinomial(len(x), counts / len(x), size=REPS)
    return np.percentile(draws @ v * (100/len(x)), [2.5, 97.5], axis=0)


def summarize(info, data, masks, rng, scores, contrasts):
    # Hard training subsets have historical I results only for the near maps.
    for subset, mask in masks.items():
        n = int(mask.sum())
        if not n:
            continue
        meta = dict(**info, subset=subset, maps=n)
        y = {name: x[None, mask] for name, x in data.items() if (x[mask] >= 0).all()}
        if all(p in y for p in PARENTS):
            y['Imean'] = np.concatenate([y[p] for p in PARENTS])
        values = {}
        for model, v in y.items():
            z = np.stack([v == i for i in range(4)] + [np.isin(v, (1, 2))], -1).mean(0)
            values[model] = z
            lo, hi = boot(z, rng)
            row = dict(**meta, model=model)
            for j, k in enumerate(METRICS):
                row.update({k:z[:, j].sum(), k+'_pct':100*z[:, j].mean(),
                            k+'_lo95':lo[j], k+'_hi95':hi[j]})
            scores.append(row)
        for target, ref in [('D', k) for k in y if k != 'D'] + [('warm', 'ema')]:
            a, b = np.broadcast_arrays(y[target], y[ref])
            gain, loss = (a == 0) & (b != 0), (b == 0) & (a != 0)
            transition = np.bincount((4*b+a).ravel(), minlength=16).reshape(4, 4) / len(a)
            delta = np.column_stack((values[target]-values[ref], gain.mean(0), loss.mean(0)))
            lo, hi = boot(delta, rng)
            row = dict(**meta, comparison=target+'-'+ref, old_safe=(b == 0).sum()/len(b),
                       new_safe=(a == 0).sum()/len(a), retained=transition[0, 0],
                       gained=gain.sum()/len(a), lost=loss.sum()/len(a),
                       net=(gain.sum()-loss.sum())/len(a), flip_maps=(gain | loss).any(0).sum(),
                       safe_to_accident=transition[0, 1:3].sum(), safe_to_timeout=transition[0, 3],
                       accident_to_timeout=transition[1:3, 3].sum(), timeout_to_safe=transition[3, 0])
            assert np.isclose(row['net'], row['new_safe']-row['old_safe'])
            for j, k in enumerate(METRICS + ('gained', 'lost')):
                row.update({k+'_pp':100*delta[:, j].mean(), k+'_lo95_pp':lo[j], k+'_hi95_pp':hi[j]})
            row.update({f'n{i}{j}': transition[i, j] for i in range(4) for j in range(4)})
            contrasts.append(row)


def formal(split, traffic, rng, scores, pairs):
    folder = OUT / split / traffic
    path = OUT / 'rosters' / f'{split}.csv'
    cases = read(path)
    keys = list(map(key, cases))
    assert len(set(keys)) == len(cases) == SIZES[split]
    outcomes, steps = {}, {}
    for name in ('old350', *PARENTS, 'ema', 'warm', 'D'):
        src = folder / (name + '.csv')
        meta = json.loads(src.with_suffix('.json').read_text())
        assert meta['output'] == digest(src) and meta['manifest'] == digest(path)
        results = read(src)
        assert list(map(key, results)) == keys
        outcomes[name] = np.array([int(r['outcome']) for r in results])
        steps[name] = np.array([int(r['steps']) for r in results])
    masks = strata(cases)
    old = outcomes['old350'] == 0
    learned = np.stack([outcomes[p] == 0 for p in PARENTS])
    masks.update(old350_success=old, old_failed_I_any=~old & learned.any(0),
                 old_failed_I_all=~old & learned.all(0), old_failed_I_none=~old & ~learned.any(0),
                 ema_success=outcomes['ema'] == 0, ema_failure=outcomes['ema'] != 0)
    for p, ok in zip(PARENTS, learned):
        masks['old_failed_'+p+'_learned'] = ~old & ok
        masks['old_failed_'+p+'_failed'] = ~old & ~ok
    summarize(dict(split=split, traffic=traffic), outcomes, masks, rng, scores, pairs)
    write(folder / 'paired.csv', [dict(**r, **{k:int(m[i]) for k, m in masks.items()},
            **{k:x[i] for k, x in outcomes.items()}, **{k+'_steps':x[i] for k, x in steps.items()})
            for i, r in enumerate(cases)])


def retention(keys, near, data, wins, picks, rng):
    # Same two scheduled I probes as the historical 68/287. Selection by
    # acquired capability is post hoc, even when restricted to a shared map.
    index = {k[0]: i for i, k in enumerate(keys)}
    old_wins = np.zeros((3, len(keys)), int)
    old_picks = np.zeros_like(old_wins)
    for r in read(DIAG / 'query.csv'):
        j, i = int(r['seed']) - 909, index[int(r['map_id'])]
        old_wins[j, i] += int(r['before']) == 0
        old_picks[j, i] += int(r['selected']) > 0
    past = np.stack([data[p] for p in PARENTS])
    lost = (old_wins > 0) & near
    assert (lost.sum(), (lost & (past != 0)).sum()) == (287, 68)
    rows = []
    for label, old, new in [('seen_win', old_wins > 0, wins > 0),
                            ('demo_no_win', (old_picks > 0) & (old_wins == 0), (picks > 0) & (wins == 0)),
                            ('both_picked', old_picks == 2, picks == 2)]:
        for j, name in enumerate((*PARENTS, 'Imean')):
            take = slice(j, j+1) if j < 3 else slice(None)
            h = old[take] & near
            d = new & near
            both = h & d
            old_bad = past[take] != 0
            new_bad = data['D'] != 0
            # D has one observation on each map. Only the shared comparison
            # weights D by the number of eligible I policies on that map.
            x = np.stack([both.sum(0), (both & old_bad).sum(0), (both & new_bad).sum(0)], -1)
            x = x[x[:, 0] != 0]
            delta = lo = hi = np.nan
            if len(x):
                v, n = np.unique(x, axis=0, return_counts=True)
                count, a, b = (rng.multinomial(len(x), n/len(x), size=REPS) @ v).T
                lo, hi = np.percentile(100*(b-a)/count, [2.5, 97.5])
                delta = 100*(x[:, 2].sum()-x[:, 1].sum())/x[:, 0].sum()
            rows.append(dict(group=label, reference=name, old_exposures=h.sum(), old_maps=h.any(0).sum(),
                old_failed=(h & old_bad).sum(), D_maps=d.sum(), D_failed=(d & new_bad).sum(),
                shared_maps=len(x), shared_exposures=both.sum(), shared_old_failed=x[:, 1].sum(),
                shared_D_failed=x[:, 2].sum(), shared_failure_delta_pp=delta, lo95_pp=lo, hi95_pp=hi))
    write(OUT / 'train_retention.csv', rows)


def train(rng, scores, pairs):
    src = ROOT / 'correction'
    base = read(src / 'base.csv')
    keys = list(map(key, base))
    history = {key(r): r for r in read(DIAG / 'training.csv')}
    hard = {key(r): r for r in read(OUT / 'rosters/near_train.csv')}
    assert len(set(keys)) == len(base) == 7953 and set(keys) == set(history)
    geometry = [history[k] for k in keys]
    groups = strata(geometry)
    near = groups['near']
    assert {k for k, m in zip(keys, near) if m} == set(hard)
    stages = [read(src / f'auto{j}.csv') for j in range(10)]
    assert all(list(map(key, rows)) == keys for rows in stages)
    origin = np.array([int(r['y']) for r in base])
    y = np.array([[int(r['y']) for r in rows] for rows in stages])
    ok = y == 0
    failed = origin != 0
    # The two scheduled I checks are a comparable exposure measure. All
    # ten autonomous checks are used separately to track retained behavior.
    scheduled = np.array([[r['kind'] in ('repair', 'explore') for r in rows] for rows in stages[3:9]])
    choices = np.array([[int(r['selected']) > 0 for r in rows] for rows in stages[3:9]])
    assert np.array_equal(scheduled.sum(0), 2 * failed) and not (choices & ~scheduled).any()
    wins, picks = (scheduled & ok[3:9]).sum(0), choices.sum(0)
    past = failed & ok[:-1].any(0)
    assert np.array_equal(past, [int(r['past_auto']) for r in stages[-1]])
    old = np.array([int(r['base']) for r in geometry])
    groups.update(hist_near_failed=near & (old != 0),
                  hist129=np.array([bool(int(hard[k]['hard129'])) if k in hard else False for k in keys]),
                  hist52=np.array([bool(int(hard[k]['hard52'])) if k in hard else False for k in keys]),
                  new_near_failed=near & failed, new_near_demo_only=near & (picks > 0) & (wins == 0),
                  new_near_demo_both=near & (picks == 2), new_near_neither=near & failed & (picks+wins == 0),
                  new_near_seen_win=near & (wins > 0), new_near_acquired_before_final=near & past,
                  ema_success=~failed, ema_failure=failed, acquired_before_final=past,
                  acquired_incl_final=failed & ok.any(0), acquired_lost=past & ~ok[-1])
    data = dict(ema=origin, warm=y[0], D=y[-1], old350=old)
    for p in PARENTS:
        data[p] = np.array([int(hard[k][p]) if k in hard else -1 for k in keys])
    summarize(dict(split='train', traffic='womd'), data, groups, rng, scores, pairs)
    retention(keys, near, data, wins, picks, rng)
    write(OUT / 'train_maps.csv', [dict(**r, **{g:int(m[i]) for g, m in groups.items()},
        **{p:hard[k][p] if k in hard else '' for p in PARENTS}, ema=origin[i],
        i_wins=wins[i], i_picks=picks[i], **{f'auto{j}':a[i] for j, a in enumerate(y)})
        for i, (k, r) in enumerate(zip(keys, geometry))])
    records = []
    ever = (origin == 0)
    before = ever.copy()
    for j, rows in enumerate(stages):
        # ever_demo at j includes successful interventions collected at j.
        demo = np.array([bool(int(r['ever_demo'])) for r in rows])
        now = ok[j]
        for subset, mask in groups.items():
            if not mask.any():
                continue
            records.append(dict(stage=j, updates=256*(j+1), subset=subset, maps=mask.sum(),
                safe=now[mask].sum(), previous_safe=before[mask].sum(), gain=(~before & now & mask).sum(),
                lost=(before & ~now & mask).sum(), original_lost=(~failed & ~now & mask).sum(),
                acquired_first=(~ever & now & mask).sum(), cumulative_acquired=(failed & (ever|now) & mask).sum(),
                acquired_lost=(failed & ever & ~now & mask).sum(), recovered=(ever & ~before & now & mask).sum(),
                acquired_recovered=(failed & ever & ~before & now & mask).sum(),
                demo_still_failed=(failed & demo & ~now & mask).sum(), never_demo=(failed & ~demo & mask).sum()))
        ever |= now
        before = now
    write(OUT / 'train_rounds.csv', records)


def main():
    scores, pairs = [], []
    rng = np.random.default_rng(SEED)
    for split in SIZES:
        for traffic in ('womd', 'self'):
            formal(split, traffic, rng, scores, pairs)
            print(split, traffic, 'paired', flush=True)
    train(rng, scores, pairs)
    write(OUT / 'scores.csv', scores)
    write(OUT / 'pairs.csv', pairs)
    for r in pairs:
        if r['comparison'] == 'D-Imean' and r['subset'] in ('all', 'near', 'turn', 'hist52', 'hist129'):
            print('{split} {traffic} {subset} {new_safe:.0f}/{maps} {safe_pp:+.3f} '
                  '[{safe_lo95_pp:.3f}, {safe_hi95_pp:.3f}] acc {accident_pp:+.3f}'.format(**r))


if __name__ == '__main__':
    main()
