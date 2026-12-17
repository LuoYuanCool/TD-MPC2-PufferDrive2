"""D1, 300K. Four-slot probes on complete lives from the separate training-map CPU collection.

Run via run_cpu.sh. Only test predictions and labels, split counts and fit summaries
are persisted. No probe weights are used by the actor or exported.
"""
import gc
import json
import sys
from time import perf_counter
from base import OUT, np, pd, torch
from torch import nn
from torch.nn import functional as F
from inputs import complete_indices

SEED, BS, EPOCHS, WIDTH = 1213, 512, 10, 128
GROUPS = ('P1', 'P2', 'P4', 'P4-shuffle')
PAIRS = ((2, 0), (2, 1), (2, 3), (1, 0))
SPLITS = ('train', 'dev', 'test')
META = dict(experiment='C_v12', method='D', seed=1, step=300000, source='train_maps_cpu_default')
CACHE = OUT / 'm3_cache'
# [:512] physical, [512:514] previous action, [514] mask.
# [515:547] current-only static embedding + tau, [547:554] optional query.
SLOT, ACT, MOT = 515, 547, 554
SUFFIX = ['accident1', 'accident3', 'motion', 'dx1', 'dy1', 'dx3', 'dy3']


def save(table, name):
    path = OUT / f'm3_{name}.csv'
    tmp = path.with_suffix('.tmp')
    table = pd.DataFrame(table)
    table.assign(**META).to_csv(tmp, index=False, float_format='%.12g', na_rep='NA')
    tmp.replace(path)


def dump(path, **arrays):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def dataset():
    split = pd.read_csv(OUT/'split.csv', dtype={'scenario_id': str}, keep_default_na=False)
    for key in ('scenario_id', 'map_id'):
        assert split.groupby(key).split.nunique().max() == 1
    assert set(split.split) == set(SPLITS)
    pairs = pd.MultiIndex.from_frame(split[['scenario_id', 'map_id']])
    assert pairs.is_unique
    group = np.array([SPLITS.index(x) for x in split.split])
    files = [OUT/'train'/f'{i:04d}.npz' for i in range((len(split) + 15)//16)]
    # Decode one 16-map shard at a time. Do not materialize N x 4 feature windows.
    n = 0
    for path in files:
        with np.load(path, allow_pickle=False) as f:
            n += len(f['tick'])
    features = torch.empty((n, MOT), dtype=torch.float32)
    off = car0 = 0
    windows, lives = [], []
    seen = set()
    for path in files:
        with np.load(path, allow_pickle=False) as f:
            sc, mp, tr = f['scenario_id'].astype(str), f['map_id'], f['track_id']
            t = f['tick'].astype('int32')
            ev, goal, lim = f['event'], f['goal'].astype(bool), f['limit'].astype(bool)
            v, start, first, typ, clean = complete_indices(t, ev, goal, lim, (sc, mp, tr))
            assert np.array_equal(clean, f['clean'])
            ix = pairs.get_indexer(pd.MultiIndex.from_arrays([sc[start], mp[start]]))
            assert (ix >= 0).all()
            seen.update(ix.tolist())
            # First incident is retained. A complete, naturally ended clean life
            # provides negative labels even in its final one or two steps.
            end = np.diff(np.r_[start, len(t)])
            use = np.flatnonzero(clean & (t >= 3))
            car = car0 + v[use]
            assert np.array_equal(v[use - 3], v[use])
            assert np.array_equal(t[use - 3] + 3, t[use])
            left = first[v[use]] - t[use]
            assert (left >= 0).all()
            z, a = f['z'], f['action']
            assert z.shape == (len(t), 544) and a.shape == (len(t), 2)
            assert np.allclose(z[:, -1], 1 - t / 90., atol=2e-6, rtol=0)
            assert np.isfinite(z).all() and np.isfinite(a).all() and np.abs(a).max() <= 1.00001
            x = features[off:off+len(t)].numpy()
            x[:, :512], x[:, 512:514], x[:, 514] = z[:, :512], a, 1.
            x[:, SLOT:ACT], x[:, ACT:] = z[:, 512:], f['partner']
            valid = np.isfinite(x[use, ACT:]).all(1)
            move = f['move'][use].astype('float32')
            move[~valid] = np.nan
            assert np.isin(move[np.isfinite(move)], [0., 1.]).all()
            zero, any_zero = f['zero'][use].astype(bool), f['any_zero'][use].astype(bool)
            assert not (zero & (~any_zero | ~valid | (move != 1))).any()
            delta = np.column_stack([f['delta1'][use], f['delta3'][use]]).astype('float32')
            delta[~valid] = np.nan
            # A post-action record at the true terminal step is still in-life.
            # Never take a later frame even if the native slot has not changed.
            for j, h in enumerate((1, 3)):
                delta[t[use]+h > end[v[use]], 2*j:2*j+2] = np.nan
            assert np.array_equal(np.isfinite(delta[:, 0::2]), np.isfinite(delta[:, 1::2]))
            win = pd.DataFrame(dict(row=off+use, vehicle=car, scene=ix[v[use]], tick=t[use],
                                    partner=valid, zero=zero, any_zero=any_zero, event_kind=typ[v[use]]))
            win[SUFFIX] = np.column_stack((left == 0, left <= 2, move, delta))
            windows.append(win)
            lives.append(pd.DataFrame(dict(vehicle=car0+np.arange(len(start)), scene=ix,
                track_id=tr[start], frames=end, first=np.where(typ, first, -1), kind=typ,
                clean=np.minimum(end, first+1), windows=np.bincount(v[use], minlength=len(start)))))
            off += len(t)
            car0 += len(start)
    assert off == n and len(seen) == len(split)
    cars = pd.concat(lives, ignore_index=True)
    d = pd.concat(windows, ignore_index=True)
    del windows, lives
    for data in (cars, d):
        data['k'] = group[data.scene.to_numpy()]
    assert not cars.duplicated(['scene', 'track_id']).any()
    assert (d.accident1.sum() == ((cars['first'] >= 3)).sum())
    assert (d.accident3.sum() == np.minimum(3, np.maximum(0, cars['first'] - 2)).sum())
    for col in ('scenario_id', 'map_id', 'split'):
        cars[col] = split[col].to_numpy()[cars.scene]
    save(cars, 'lives')
    counts = []
    for i, name in enumerate(SPLITS):
        c, b = cars[cars.k == i], d[d.k == i]
        counts.append(dict(split=name, maps=c.map_id.nunique(), scenarios=c.scenario_id.nunique(),
            vehicles=len(c), frames=c.frames.sum(), clean_frames=c.clean.sum(), all_incidents=(c.kind != 0).sum(),
            excluded_incidents=c['first'].between(0, 2).sum(), excluded_vehicles=(c.windows == 0).sum(),
            excluded_early_frames=c.clean.sum()-len(b), post_frames=c.frames.sum()-c.clean.sum(),
            active_scenarios=c.loc[c.windows>0, 'scenario_id'].nunique(), active_vehicles=b.vehicle.nunique(),
            windows=len(b), incidents=int(b.accident1.sum()), positives_3=int(b.accident3.sum()),
            rate_3=b.accident3.mean(), with_partner=b.partner.sum(), movement=b.motion.notna().sum(),
            delta1=b.dx1.notna().sum(), delta3=b.dx3.notna().sum(), nearest_zero=b.zero.sum(),
            any_zero=b.any_zero.sum(), missing_motion=(b.partner & b.motion.isna()).sum(),
            missing_d1=(b.partner & b.dx1.isna()).sum(), missing_d3=(b.partner & b.dx3.isna()).sum()))
    save(counts, 'coverage')
    print('M3 split', counts, flush=True)
    # Normalize on training scenes only. Share statistics across all history
    # positions, so a shuffled pair cannot reveal its position via scaling.
    tr = d.loc[d.k == 0, 'row'].to_numpy()
    included = np.zeros(n, dtype=bool)
    for lag in range(4):
        included[tr-lag] = True
    stats = {}
    for sl, idx in [(slice(0, 514), np.flatnonzero(included)),
                    (slice(SLOT, ACT), tr),
                    (slice(ACT, MOT), d.loc[(d.k == 0) & d.partner, 'row'].to_numpy())]:
        if not len(idx):
            continue
        sums = np.zeros(sl.stop-sl.start)
        ss = np.zeros_like(sums)
        for j in range(0, len(idx), 8192):
            chunk = features.numpy()[idx[j:j+8192], sl].astype('float64')
            sums += chunk.sum(0)
            ss += (chunk*chunk).sum(0)
        mu = sums/len(idx)
        sd = np.sqrt(np.maximum(ss/len(idx) - mu**2, 0))
        assert np.isfinite(sd).all()
        sd[sd < 1e-5] = 1.
        stats[f'mu{sl.start}'], stats[f'sd{sl.start}'] = mu, sd
        features[:, sl].sub_(torch.from_numpy(mu.astype('float32'))).div_(torch.from_numpy(sd.astype('float32')))
    dump(CACHE/'normalization.npz', **stats)
    return split, d, features


def gather(features, row, order, k, accident):
    # Prefix-masked groups are exact zero padding, with inactive columns
    # skipped in the first GEMM only. All four nets have identical dimensions.
    current = features.index_select(0, row)
    x = current[:, :ACT] if accident else torch.cat((current[:, :512], current[:, 514:]), 1)
    if k == 1:
        return x
    prev = (row[:, None] - order).reshape(-1)
    hist = features.index_select(0, prev)[:, :SLOT].reshape(len(row), -1)
    return torch.cat((hist, x), 1)


def fit(features, d, task, names, group):
    accident = task == 'accident'
    regression = task == 'position'
    k = {'P1': 1, 'P2': 2, 'P4': 4, 'P4-shuffle': 4}[group]
    permute = group == 'P4-shuffle'
    cache = CACHE/f'{task}_{group}.npz'
    labels = d[names].to_numpy(dtype='float32')
    mask = np.isfinite(labels)
    # A missing target in the training split cannot be judged at test time.
    absent = ~mask[d.k.to_numpy()==0].any(0)
    if absent.any():
        labels[:, absent] = np.nan
        mask[:, absent] = False
        d.loc[:, np.asarray(names)[absent]] = np.nan
    fit, dev, test = [np.flatnonzero((d.k.to_numpy()==i) & mask.any(1)) for i in range(3)]
    if not len(fit) or not len(test):
        return None
    if cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            if (int(f['ntrain'])==len(fit) and np.array_equal(f['test'], test)
                    and np.array_equal(f['labels'], labels[test], equal_nan=True)):
                print('M3 cached', task, group, flush=True)
                return test, f['pred'], json.loads(str(f['summary']))
    start = perf_counter()
    mu = np.zeros(len(names), dtype='float32')
    sd = np.ones(len(names), dtype='float32')
    if regression:
        for j in range(len(names)):
            y = labels[fit, j]
            y = y[np.isfinite(y)]
            if len(y):
                mu[j], sd[j] = y.mean(), max(float(y.std()), 1e-5)
    targets = torch.from_numpy(np.nan_to_num((labels-mu)/sd))
    valid = torch.from_numpy(mask)
    rows = torch.from_numpy(d.row.to_numpy(dtype='int64'))
    dim = SLOT*3 + (ACT if accident else MOT-2)
    off = (4-k)*SLOT
    # Seed each independent fit identically, without touching any training RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        net = nn.Sequential(nn.Linear(dim, WIDTH), nn.ReLU(), nn.Linear(WIDTH, len(names)))
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    standard = torch.tensor([3, 2, 1], dtype=torch.long)[4-k:]
    permutations = torch.tensor([[3,2,1],[3,1,2],[2,3,1],[2,1,3],[1,3,2],[1,2,3]], dtype=torch.long)

    def batch(index, phase):
        if permute:
            # Paired observation-action permutation per row, resampled each
            # training epoch. Independent fixed seeds for development and test.
            prng = np.random.default_rng([SEED, 501, phase])
            order = permutations.index_select(0, torch.from_numpy(prng.integers(6, size=len(index))))
        ids = torch.from_numpy(index)
        for j in range(0, len(ids), BS):
            idx = ids[j:j+BS]
            lags = order[j:j+BS] if permute else standard
            x = gather(features, rows.index_select(0, idx), lags, k, accident)
            yield idx, x

    def forward(x):
        h = F.linear(x, net[0].weight[:, off:], net[0].bias)
        return net[2](F.relu(h))

    def loss(logits, idx):
        target = targets.index_select(0, idx)
        if not regression:
            return F.binary_cross_entropy_with_logits(logits, target)
        keep = valid.index_select(0, idx)
        return ((logits - target).square() * keep).sum() / keep.sum().clamp_min(1)

    losses = []
    for epoch in range(EPOCHS):
        order = np.random.default_rng([SEED, 7, epoch]).permutation(fit)
        total = 0.
        for idx, x in batch(order, epoch):
            opt.zero_grad(set_to_none=True)
            l = loss(forward(x), idx)
            l.backward()
            opt.step()
            total += float(l.detach())*len(idx)
        losses.append(total/len(fit))
    net.eval()
    with torch.no_grad():
        devloss = sum(float(loss(forward(x), idx))*len(idx) for idx, x in batch(dev, 100))/max(len(dev), 1)
        raw = torch.cat([forward(x) for _, x in batch(test, 101)])
        pred = raw.numpy()*sd+mu if regression else raw.sigmoid().numpy()
    assert np.isfinite(pred).all()
    summary = dict(task=task, group=group, ntrain=len(fit), ndev=len(dev), ntest=len(test),
        width=WIDTH, din=dim, parameters=sum(p.numel() for p in net.parameters()),
        epochs=EPOCHS, batch=BS, updates=EPOCHS*((len(fit)+BS-1)//BS), lr=.001, fit_seed=SEED,
        label_mu=json.dumps(mu.tolist()), label_sd=json.dumps(sd.tolist()), dev_loss=devloss,
        seconds=perf_counter()-start, **{f'loss_{i+1}': x for i, x in enumerate(losses)})
    dump(cache, test=test, pred=pred, labels=labels[test], ntrain=len(fit), summary=json.dumps(summary))
    print(f'M3 {task} {group} {summary["seconds"]:.1f}s', flush=True)
    return test, pred, summary


def ratio(num, den):
    num, den = np.asarray(num), np.asarray(den)
    return np.divide(num, den, out=np.full(np.broadcast_shapes(num.shape, den.shape), np.nan), where=den>0)


def ap_by_scene(y, p, scene, draws):
    """Exact weighted average precision, single rank per tied score.

    Only score cutoffs containing a positive can change recall. Sum the
    positive and total counts above each such cutoff within each scene, then
    apply the same bootstrap multiplicities as for paired Brier differences.
    """
    pos = y == 1
    if not pos.any():
        return np.full(len(draws), np.nan)
    thresholds = np.unique(-p[pos])
    group = np.searchsorted(thresholds, -p, side='left')
    m = draws.shape[1]
    cells = group*m + scene
    def masses(c):
        return np.bincount(c, minlength=(len(thresholds)+1)*m).reshape(-1, m)[:-1].astype(float)
    counts = masses(cells).cumsum(0)
    positive = masses(cells[pos])
    answer = []
    for lo in range(0, len(draws), 250):
        w = draws[lo:lo+250]
        tp = w @ positive.T
        total = w @ counts.T
        cum = tp.cumsum(1)
        precision = np.divide(cum, total, out=np.zeros_like(total), where=total>0)
        answer.extend(ratio((tp*precision).sum(1), cum[:, -1]))
    # Cross-check the base estimate against direct unweighted tied ranks.
    ix = np.argsort(-p)
    ends = np.r_[np.flatnonzero(np.diff(p[ix])), len(p)-1]
    tp = y[ix].cumsum()[ends]
    direct = (np.diff(np.r_[0, tp])*tp/(ends+1)).sum()/tp[-1]
    assert abs(answer[0]-direct) < 1e-10
    return np.asarray(answer)


def intervals(values, metric, key, result):
    for a, b in PAIRS:
        delta = values[:, a] - values[:, b]
        usable = delta[1:][np.isfinite(delta[1:])]
        low, high = np.quantile(usable, [.025, .975]) if len(usable) else (np.nan, np.nan)
        result.append(dict(**key, metric=metric, left=GROUPS[a], right=GROUPS[b],
                           difference=delta[0], low=low, high=high,
                           draws=len(delta)-1, valid_draws=len(usable)))


def aggregate(d, split, fits):
    scene_ids = np.flatnonzero(split.split.to_numpy() == 'test')
    clusters = np.unique(split.scenario_id.to_numpy()[scene_ids])
    m = len(clusters)
    scene_index = np.searchsorted(clusters, split.scenario_id.to_numpy())
    draws = np.empty((20001, m), dtype=float)
    draws[0] = 1
    draws[1:] = np.random.default_rng(SEED).multinomial(m, np.full(m, 1./m), size=20000)
    probes, paired, reliability = [], [], []
    test = d[d.k == 2].copy()
    test['scenario_id'] = split.scenario_id.to_numpy()[test.scene]
    test['map_id'] = split.map_id.to_numpy()[test.scene]
    incident_scenes = np.unique(test.loc[test.accident1 == 1, 'scenario_id'])
    # Recomputable per-frame scores without storing training features.
    for task, (idx, predictions, names) in fits.items():
        for g, name in enumerate(GROUPS):
            for j, label in enumerate(names):
                test.loc[idx, f'{name}_{label}'] = predictions[:, g, j]
    test.drop(columns=['k', 'row', 'scene']).to_csv(OUT/'m3_test.csv.gz', index=False, float_format='%.9g')

    def summarize(label, idx, pr, subset, kind, target):
        if not len(idx):
            return
        s = scene_index[d.scene.to_numpy()[idx]]
        car = d.vehicle.to_numpy()[idx]
        y = d[target].to_numpy()[idx].astype(float)
        risk = kind == 'risk'
        position = kind == 'position'
        key = dict(task=label, subset=subset, frames=len(idx), scenarios=np.unique(s).size,
                   vehicles=np.unique(car).size, positives=int(y.sum()) if not position else np.nan,
                   incidents=np.unique(car[y == 1]).size if risk else np.nan)
        base = [dict(**key, group=name) for name in GROUPS]
        num = np.bincount(s, minlength=m)
        mass = draws @ num

        def average(err, metric):
            sums = np.column_stack([np.bincount(s, weights=err[:, g], minlength=m) for g in range(4)])
            vals = ratio(draws @ sums, mass[:, None])
            for record, point in zip(base, vals[0]):
                record[metric] = point
            intervals(vals, metric, key, paired)

        if position:
            err = np.linalg.norm(pr-y[:, None, :], axis=-1)
            average(err, 'euclidean_m')
            const = d.loc[d.k==0, target].dropna().mean().to_numpy()
            for g, record in enumerate(base):
                record.update(median_m=np.median(err[:, g]), p90_m=np.quantile(err[:, g], .90),
                              baseline_mean_m=np.linalg.norm(y-const, axis=1).mean(),
                              baseline_zero_m=np.linalg.norm(y, axis=1).mean())
        else:
            train_rate = d.loc[d.k==0, target].mean()
            average(np.square(pr-y[:, None]), 'brier')
            for g, record in enumerate(base):
                record.update(rate=y.mean(), mean_pred=pr[:, g].mean(), train_rate=train_rate,
                              baseline_brier=np.square(y-train_rate).mean(), zero_brier=y.mean())
            if risk:
                ap = np.column_stack([ap_by_scene(y, pr[:, g], s, draws[:2001]) for g in range(4)])
                intervals(ap, 'auprc', key, paired)
                edges = np.array([0., .001, .002, .005, .01, .02, .05, .1, .2, .4, .6, .8, 1.])
                for g, record in enumerate(base):
                    record.update(auprc=ap[0, g], ap_valid=int(np.isfinite(ap[1:, g]).sum()))
                    if subset != 'all':
                        continue
                    bin_id = np.searchsorted(edges[1:-1], pr[:, g], side='right')
                    for j, left in enumerate(edges[:-1]):
                        take = bin_id == j
                        reliability.append(dict(task=label, group=GROUPS[g], lower=left, upper=edges[j+1],
                            frames=int(take.sum()), positives=int(y[take].sum()),
                            pred=pr[take,g].mean() if take.any() else np.nan,
                            actual=y[take].mean() if take.any() else np.nan))
            else:
                moved = pr >= .5
                average((moved == y[:, None]).astype(float), 'accuracy')
                for g, record in enumerate(base):
                    c = moved[:, g]
                    record.update(tp=int(c[y==1].sum()), tn=int((~c[y==0]).sum()),
                                  sensitivity=c[y==1].mean() if (y==1).any() else np.nan,
                                  specificity=(~c[y==0]).mean() if (y==0).any() else np.nan)
        probes.extend(base)

    for task, (idx, predictions, names) in fits.items():
        pred = predictions.astype('float64')
        if task == 'accident':
            for j, target in enumerate(names):
                for name, take in (
                    ('all', np.ones(len(idx), bool)),
                    ('incident_scenes', np.isin(split.scenario_id.to_numpy()[d.scene.to_numpy()[idx]], incident_scenes)),
                    ('any_zero', d.any_zero.to_numpy()[idx])):
                    summarize(target, idx[take], pred[take, :, j], name, 'risk', target)
        else:
            for name, take in (('all', np.ones(len(idx), bool)), ('nearest_zero', d.zero.to_numpy()[idx])):
                if task == 'movement':
                    summarize('moving', idx[take], pred[take, :, 0], name, 'movement', 'motion')
                else:
                    for j, h in enumerate([1, 3]):
                        target = names[2*j:2*j+2]
                        use = take & np.isfinite(d[target].to_numpy()[idx]).all(1)
                        summarize(f'delta{h}', idx[use], pred[use, :, 2*j:2*j+2], name, 'position', target)
    save(probes, 'probes')
    save(paired, 'paired')
    save(reliability, 'reliability')


def figure(pair, rel):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    fo = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    fm.fontManager.addfont(fo)
    colors = ('#6B7280', '#C67B26', '#137F72', '#7153A3')
    with plt.rc_context({'font.family': fm.FontProperties(fname=fo).get_name(), 'axes.unicode_minus': False,
                         'font.size': 10, 'axes.spines.right': False, 'axes.spines.top': False}):
        fig, ax = plt.subplots(2, 2, figsize=(11, 7.8), constrained_layout=True)
        fig.suptitle('D1 300K   |   独立探针测试场景中的首次事故预测', fontsize=16)
        for panel, h in zip(ax[0], (1, 3)):
            panel.plot([0,1],[0,1], color='#B1BDC3', ls='--', lw=.8)
            for name, col in zip(GROUPS, colors):
                b = rel[(rel.task==f'accident{h}') & (rel.group==name) & (rel.frames>0)]
                panel.plot(b.pred, b.actual, 'o-', label=name, color=col, lw=1.1, ms=3)
            panel.set(title=('当步' if h == 1 else '三步内') + '事故可靠性', xlabel='分箱预测均值', ylabel='观察频率')
            for direction in ('x', 'y'):
                getattr(panel, 'set_'+direction+'scale')('symlog', linthresh=.005)
                getattr(panel, 'set_'+direction+'ticks')([0,.005,.02,.1,.5,1.], ['0','0.5%','2%','10%','50%','100%'])
            panel.set(xlim=(-.0002,1.1), ylim=(-.0002,1.1))
            panel.grid(alpha=.17)
        ax[0,0].legend(loc='upper left', fontsize=8, frameon=False)
        for panel, metric, title, scale in zip(ax[1], ['brier','auprc'],
                ['三步 Brier 差 × 1,000，负值有利于 P4', '三步 AUPRC 差，正值有利于 P4'], [1000.,1.]):
            sub = pair[(pair.task=='accident3') & (pair.subset=='all') & (pair.left=='P4') & (pair.metric==metric)]
            panel.axvline(0, lw=.8, ls='--', color='#838C96')
            for k, row in enumerate(sub.itertuples()):
                panel.plot(np.array([row.low, row.high])*scale, [k,k], color='#23786D', lw=2)
                panel.plot(row.difference*scale, k, 'o', color='#15534B')
            panel.set_yticks(range(len(sub)), ['P4 − '+g for g in sub.right])
            panel.set(ylim=(len(sub)-.6,-.4), title=title, xlabel='配对差及场景重采样 95% 区间')
            panel.grid(axis='x', alpha=.18)
        fig.savefig(OUT/'m3.png', dpi=170)
        plt.close(fig)


def report():
    def csv(name):
        return pd.read_csv(OUT/f'm3_{name}.csv')
    c, p, r, rel, fit = map(csv, ['coverage','probes','paired','reliability','fit'])
    figure(r, rel)
    def fmt(x, digits=5):
        return 'NA' if not np.isfinite(x) else f'{x:.{digits}f}'
    def diff(task, subset, right, metric):
        u = r[(r.task==task)&(r.subset==subset)&(r.left=='P4')&(r.right==right)&(r.metric==metric)]
        return None if u.empty else u.iloc[0]
    def ci(a, digits=6):
        if a is None or not np.isfinite(a.difference):
            return 'NA'
        return f'{a.difference:+.{digits}f} [{a.low:+.{digits}f}, {a.high:+.{digits}f}]'
    def finding(a, lower):
        if a is None or not np.isfinite(a.low):
            return '缺少可判定样本'
        if a.low <= 0 <= a.high:
            return '区间含零'
        return '支持 P4 更好' if (a.high < 0)==lower else '支持对照更好'
    def cell(task, g, key, subset='all', digits=5):
        data = p[(p.task==task)&(p.group==g)&(p.subset==subset)]
        if data.empty or key not in data:
            return 'NA'
        return fmt(data[key].iloc[0], digits)
    t = c[c.split=='test'].iloc[0]
    lines = ['## M3　四帧历史是否提供额外信息', '',
        f'冻结 D1 300K，以默认偏好和确定性动作在训练地图池独立采集。{int(c.scenarios.sum()):,} 个场景按原始 scenario_id 分组，地图与场景同时隔离。地图抽取与划分使用种子 1213，环境沿用原评估种子 20261119。固定评估和两套复评均未用于探针。测试只对探针拟合独立，主体模型训练可能见过这些地图。', '',
        '### 三步首次事故的主要比较', '',
        f'测试集有 {int(t.windows):,} 个共同窗口，{int(t.positives_3):,} 个阳性窗口来自 {int(t.incidents):,} 次独立首次事故。每帧等权，按原始场景整体配对。三步窗口可重叠。', '',
        '| 比较 | Brier 差及 95% 区间 | 判断 | AUPRC 差及 95% 区间 | 判断 | 有效 AUPRC 重复 |',
        '|---|---:|---|---:|---|---:|']
    for right in ('P1', 'P2', 'P4-shuffle'):
        b = diff('accident3','all',right,'brier')
        a = diff('accident3','all',right,'auprc')
        lines.append(f'| P4 − {right} | {ci(b)} | {finding(b,True)} | {ci(a,5)} | {finding(a,False)} | {int(a.valid_draws)}/2000 |')
    lines += ['', 'Brier 越小越好，AUPRC 越大越好。预测概率精度与排序能力分开判断。P4 对 P1 检验可用历史，P4 对 P2 检验多出的两帧，P4 对独立训练的乱序组检验先后次序。区间含零时，单次拟合不足以确定方向。', '',
              '![事故可靠性曲线与三步配对差](m3.png)', '',
              '| 时域 | 组 | 预测均值 | 实际频率 | Brier | AUPRC | 训练率常数 | 常数 Brier | 恒零 Brier |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for h in [3,1]:
        for g in GROUPS:
            vals = [cell(f'accident{h}',g,key,digits=6) for key in
                    ['mean_pred','rate','brier','auprc','train_rate','baseline_brier','zero_brier']]
            lines.append(f'| {h} 步 | {g} | ' + ' | '.join(vals) + ' |')
    lines += ['', '事故相关子集只用于描述。含事故场景按测试集中至少一辆车有可用首次事故动作定义，保留同场全部合格窗口。零速暴露按当前可见的任一移动回放实体被观测为零速定义。', '',
        '| 三步子集 | 场景 / 车辆 | 窗口 / 阳性 / 首次事故 | 对照 | P4 的 Brier 差 | P4 的 AUPRC 差 |',
        '|---|---:|---:|---|---:|---:|']
    for subset, title in [('incident_scenes','含事故场景'), ('any_zero','当帧零速暴露')]:
        for g in ('P1','P2','P4-shuffle'):
            b = diff('accident3',subset,g,'brier')
            if b is None:
                lines.append(f'| {title} | 0 | 0 | NA | NA | NA |')
                break
            lines.append(f'| {title} | {b.scenarios} / {b.vehicles} | {b.frames} / {int(b.positives)} / {int(b.incidents)} | {g} | {ci(b)} | {ci(diff("accident3",subset,g,"auprc"),5)} |')
    lines += ['', '### 最近可见邻车的运动', '',
        '查询对象由当前原生观测中的最近有效邻车确定。各组仅追加该槽的七维原生特征。身份用于标签跟踪，槽位序号不用于跨帧关联。移动标签以当前同一实体的参考速率至少 1 m/s 定义，分类阈值固定为 0.5。相对位移是邻车相对自车的位置向量在 t+h 与 t 的差，旋转到 t 时刻自车坐标轴，在两个时域分别计算欧氏误差。未来记录缺失时对应位移不计分。', '',
        '| 子集 | 目标 | 场景 / 车辆 / 帧 | P1 | P2 | P4 | P4-shuffle | P4 − P1 | P4 − 乱序 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for subset, title in [('all','全量'),('nearest_zero','最近对象移动零速')]:
        for task, metric, label in [('delta1','euclidean_m','一步误差 m'),('delta3','euclidean_m','三步误差 m'),
                                    ('moving','brier','移动 Brier'),('moving','accuracy','分类准确率')]:
            a = diff(task,subset,'P1',metric)
            if a is None:
                lines.append(f'| {title} | {label} | 0 | NA | NA | NA | NA | NA | NA |')
                continue
            vals = ' | '.join(cell(task,g,metric,subset) for g in GROUPS)
            lines.append(f'| {title} | {label} | {a.scenarios} / {a.vehicles} / {a.frames} | {vals} | {ci(a,5)} | {ci(diff(task,subset,"P4-shuffle",metric),5)} |')
    a3 = diff('accident3', 'all', 'P1', 'auprc')
    b3 = diff('accident3', 'all', 'P1', 'brier')
    m3 = diff('delta3', 'all', 'P1', 'euclidean_m')
    m0 = diff('delta3', 'nearest_zero', 'P1', 'euclidean_m')
    lines += ['', f'相对单帧，三步相对位移误差在全量窗口{finding(m3, True)}，最近对象移动零速子集{finding(m0, True)}。三步首次事故的 Brier {finding(b3, True)}，AUPRC {finding(a3, False)}。', '', f'测试中 {int(t.with_partner):,} 个窗口存在有效邻车，移动标签缺 {int(t.missing_motion):,} 个，一步和三步位移各缺 {int(t.missing_d1):,} 和 {int(t.missing_d3):,} 个。最近对象移动零速子集只含移动正例，准确率等于召回率，无法单独判断静止识别。运动改善不能替代事故预测证据。', '',
        '### 样本边界与复算', '',
        '| 划分 | 原始场景 / 车 / 帧 | 有效场景 / 车 / 窗口 | 排除车 / 前三步事故 | 当步阳性 / 三步阳性 | 三步阳性率 |',
        '|---|---:|---:|---:|---:|---:|']
    for b in c.itertuples():
        lines.append(f'| {b.split} | {b.scenarios} / {b.vehicles} / {b.frames} | {b.active_scenarios} / {b.active_vehicles} / {b.windows} | {b.excluded_vehicles} / {b.excluded_incidents} | {b.incidents} / {b.positives_3} | {b.rate_3:.4%} |')
    lines += ['', '只在同一首生车连续四帧且动作前仍未出事故时查询。10 Hz 下四帧跨度 0.3 s。保留首次事故动作，碰撞或出界与到达同帧计事故。三步标签覆盖当前动作和随后两个动作，提前自然终止且无事故计阴性。只读完整首生，无人工截断。', '',
        '每帧使用冻结编码器的 512 维物理特征。当前另保留静态条件和剩余时间，历史只含物理码及该帧已执行动作。当前动作仅供事故预测。对照统一四槽和掩码，P1 只用当前帧，P2 多用上一帧，P4 使用三对有序历史。P4-shuffle 独立拟合，在训练每轮及开发和测试时逐样本均匀抽取三对历史的六种排列之一。ID、回放标记、真实运动、未来可见性和未来动作均不输入。编码器可能丢失邻车信息，阴性结果无法排除原生历史的价值。', '',
        f'事故双输出、移动判别、位移回归三类探针分别拟合。每个同任务对照使用相同参数维度、初始化、批次顺序和更新数，首层跳过被掩码的全零列。单隐层 128 个 ReLU，Adam 学习率 0.001，批量 512，固定 10 轮。自然频率 BCE 和有效位移分量的标准化均方损失分开计算。只以探针训练集估计归一化和常数，开发集仅记录末轮损失。实际拟合共 {fit.seconds.sum():.1f} 秒。', '',
        'Brier、分类准确率和位移误差用同一批 20,000 次场景配对重采样，AUPRC 使用前 2,000 次，按并列分数共同截点的平均精度计算。缺正例的 AUPRC 为 NA。各次保留场景中全部车辆和重叠窗口，分母随抽样重算。区间仅覆盖测试场景波动。探针结果不能证明闭环收益或跨步反传收益。', '',
        '[场景切分](split.csv) · [样本覆盖](m3_coverage.csv) · [逐车](m3_lives.csv) · [拟合](m3_fit.csv) · [测试预测](m3_test.csv.gz) · [总体与分层](m3_probes.csv) · [配对区间](m3_paired.csv) · [可靠性分箱](m3_reliability.csv)']
    (OUT/'m3.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    start = perf_counter()
    CACHE.mkdir(exist_ok=True)
    split, d, features = dataset()
    fits, summary = {}, []
    for task, names in [('accident', SUFFIX[:2]), ('movement', ['motion']), ('position', SUFFIX[3:])]:
        predictions = []
        for g in GROUPS:
            result = fit(features, d, task, names, g)
            if result is None:
                print('M3 no usable training or testing samples', task, flush=True)
                break
            index, pred, stats = result
            if predictions:
                assert np.array_equal(index, idx)
            idx = index
            predictions.append(pred)
            summary.append(stats)
            save(summary, 'fit')
            gc.collect()
        if len(predictions) == 4:
            fits[task] = (idx, np.stack(predictions, axis=1), names)
    del features
    gc.collect()
    aggregate(d, split, fits)
    report()
    print(f'M3 finished in {perf_counter()-start:.1f}s', flush=True)


if __name__ == '__main__':
    if '--report' in sys.argv:
        report()
    else:
        main()
