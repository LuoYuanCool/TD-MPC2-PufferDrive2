"""Offline WOMD post-selection analysis. Run on the downloaded handoff and womd outputs."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
P = ROOT/'out/handoff'
KEY = ['map_id', 'scenario_id', 'track_id']
MODELS = 'P350 I909 I910 I911 D300 C275 C300'.split()
REPS = 10000


def read(path):
    return pd.read_csv(path, dtype={'scenario_id': str})


def write(rows, name):
    pd.DataFrame(rows).to_csv(P/(name+'.csv'), index=False, float_format='%.8g')


def paired(maps, new, old, end=None, before=None):
    y, z = np.asarray(new), np.asarray(old)
    safe, base = y == 0, z == 0
    incident, risk = np.isin(y, [1, 2]), np.isin(z, [1, 2])
    both, gain, loss = safe & base, safe & ~base, ~safe & base
    ids, ix = np.unique(maps, return_inverse=True)
    sums = np.zeros((len(ids), 3), int)
    np.add.at(sums, ix, np.column_stack([safe.astype(int) - base, incident.astype(int) - risk,
                                         np.ones(len(y), int)]))
    # Compress identical contributions before sampling entire maps, including all seeds.
    vals, counts = np.unique(sums, axis=0, return_counts=True)
    draws = np.random.default_rng(14102).multinomial(len(ids), counts / len(ids), size=REPS) @ vals
    (lo, al), (hi, ah) = np.percentile(100 * draws[:, :2] / draws[:, 2:], [2.5, 97.5], axis=0)
    c = np.bincount(y, minlength=4)
    r = dict(n=len(y), maps=len(ids), safe=c[0], collision=c[1], offroad=c[2], timeout=c[3],
             safe_pct=100*safe.mean(), collision_pct=100*c[1]/len(y), offroad_pct=100*c[2]/len(y),
             timeout_pct=100*c[3]/len(y), accident_pct=100*incident.mean(),
             base_safe=base.sum(), base_incident=risk.sum(), kept=both.sum(), gained=gain.sum(),
             lost=loss.sum(), net=gain.sum()-loss.sum(), flip_maps=len(set(np.asarray(maps)[safe != base])),
             d_safe_pp=100*(safe.mean()-base.mean()), lo=lo, hi=hi,
             d_acc_pp=100*(incident.mean()-risk.mean()), acc_lo=al, acc_hi=ah)
    if end is not None:
        r['success_steps'] = np.mean(np.asarray(end)[safe]) if safe.any() else np.nan
        if before is not None:
            r['common_d_steps'] = (np.asarray(end) - np.asarray(before))[both].mean() if both.any() else np.nan
    return r


def timing():
    data = read(P/'timing.csv').set_index(KEY+['seed', 't', 'h'])
    stats = []
    for s in (-3, 3):
        x = data[data['shift'] == s].sort_index().reset_index()
        z = data[data['shift'] == 0].loc[data[data['shift'] == s].sort_index().index].reset_index()
        assert (z.start == z.t).all() and (x.start-z.start == s).all()
        masks = dict(all=np.ones(len(x), bool), symmetric=x.t >= 3,
                     both_executed=(x.t >= 3) & (x.executed == x.h) & (z.executed == z.h),
                     start0=x.t == 0, seed909=x.seed == 909, seed910=x.seed == 910, seed911=x.seed == 911)
        for subset, mask in masks.items():
            if not np.any(mask):
                continue
            u, v = x[mask], z[mask]
            stats.append(dict(shift=s, subset=subset, early_end=(u.executed < u.h).sum(),
                              before_start=u.pre_done.sum(), original_early=(v.executed < v.h).sum(),
                              **paired(u.map_id, u.y, v.y, u.end, v.end)))
    write(stats, 'timing_pairs')
    early = data[data['shift'] == -3].sort_index()
    late = data[data['shift'] == 3].loc[early.index]
    write([dict(comparison='late_minus_early',
                **paired(early.index.get_level_values(0), late.y, early.y, late.end, early.end))],
          'timing_symmetric')
    locked = read(P/'locked.csv')
    out = []
    for h, v in locked.groupby('h'):
        for subset, use in [('all', np.ones(len(v), bool)), ('live', v.pre_done == 0)]:
            q = v[use]
            out.append(dict(h=h, subset=subset, before_handoff=q.pre_done.sum(),
                            **paired(q.map_id, q.y, q.original_y, q.end, q.original_end)))
    write(out, 'locked_pairs')


def cross_checks(detail, refs, history):
    # Four cells: original or verified prefix, followed by the Actor or a feasible offline suffix.
    # This is conditional on the historical search, not a randomized effect of the offline procedure.
    locked = read(P/'locked.csv')
    g = detail[(detail.arm == 'G') & (detail.model == 'C275') & (detail.source != 'C275')]
    match = locked[locked.pre_done == 0].merge(g, on=KEY+['h'], suffixes=('_locked', '_released'),
                                              validate='one_to_one')
    matched = match[KEY+['h', 'original_y_locked', 'y_locked', 'y_released']].copy()
    matched.columns = KEY + ['h', 'original_actor', 'original_offline', 'verified_actor']
    matched['verified_offline'] = refs.loc[pd.MultiIndex.from_frame(matched[KEY]), 'y'].to_numpy()
    matched['actor'] = 'C275'
    matched['original_recoverable_verified_prefix_fails'] = (matched.original_offline == 0) & (matched.verified_actor != 0)
    for flag in ('I_all_fail', 'p0_common_fail'):
        matched[flag] = history.loc[pd.MultiIndex.from_frame(matched[KEY]), flag].to_numpy()
    assert (matched.original_actor != 0).all() and (matched.verified_offline == 0).all()
    write(matched, 'locked_cross')
    counts = []
    for subset in ('all', 'I_all_fail', 'p0_common_fail'):
        use = history[subset] if subset != 'all' else refs.y == 0
        eligible = refs[use & (refs.source != 'C275')]
        for h in (3, 10):
            m = matched[matched.h.eq(h)]
            if subset != 'all':
                m = m[m[subset]]
            # Conditioning on actual survival through the locked prefix is essential for handoff.
            assert len(m) == (eligible.original_end > h).sum()
            x, y = m.original_offline.eq(0), m.verified_actor.eq(0)
            counts.append(dict(actor='C275', subset=subset, verified_maps=use.sum(),
                original_C275_success=use.sum()-len(eligible), original_C275_fail=len(eligible),
                h=h, original_ended_by_h=len(eligible)-len(m), matched_live=len(m),
                original_actor=m.original_actor.eq(0).sum(), original_offline=x.sum(),
                verified_actor=y.sum(), verified_offline=m.verified_offline.eq(0).sum(),
                original_recoverable_verified_prefix_fails=(x & ~y).sum(),
                both_cross_success=(x & y).sum(), only_verified_actor=(~x & y).sum(),
                neither_cross_success=(~x & ~y).sum()))
    write(counts, 'locked_cross_counts')
    # Across-policy complementarity after the very same prefix.
    products = []
    for (arm, h), sub in detail[detail.arm.isin(['G', 'Ghalf'])].groupby(
            ['arm', detail.h.where(detail.arm != 'Ghalf', 0)]):
        success = sub.pivot(index=KEY, columns='model', values='y').loc[refs.index].eq(0)
        for source, mask in [('all', refs.y == 0), ('fit', refs.source != 'C275'),
                             ('C275_success', refs.source == 'C275')]:
            for label, models in [('all7', MODELS), ('I', MODELS[1:4])]:
                n = success.loc[mask, models].sum(1)
                products.append(dict(arm=arm, h=h, subset=source, models=label, maps=len(n),
                                     all_fail=(n == 0).sum(), all_success=(n == len(models)).sum(),
                                     mixed=((n > 0) & (n < len(models))).sum()))
    write(products, 'handoff_common')


def describe(model, refs, rt, base):
    df = read(P/f'{model}.csv')
    with np.load(P/f'{model}.npz') as f:
        a, v, r = f['a'], f['trajectory'], f['ref']
    valid = np.arange(90)[None, :] < df.end.to_numpy()[:, None]
    np.testing.assert_array_equal(a[valid][:, 1], v[valid][:, 13])
    np.testing.assert_array_equal(v[:, 1:, :3][valid[:, 1:]], v[:, :-1, 8:11][valid[:, 1:]])
    np.testing.assert_allclose(abs(v[:, 1:, 3][valid[:, 1:]]), v[:, :-1, 11][valid[:, 1:]], atol=1e-5)
    ids = pd.MultiIndex.from_frame(df[KEY])
    idx = refs.index.get_indexer(ids)
    assert (idx >= 0).all() and len(df) == len(refs)*10
    df['original_y'], df['original_end'] = base.loc[ids, ['y', 'end']].to_numpy().T
    details = []
    for j, row in enumerate(df.itertuples()):
        h, end, length = row.h, row.end, row.ref_end
        same = min(length, end)
        p, q = v[j], rt[idx[j]]
        live = end > h
        u = min(h, end)
        gap = np.linalg.norm(p[:same, 8:10] - q[:same, 8:10], axis=1)
        if row.arm != 'Gmean':
            assert np.all(gap[:u] == 0) and np.array_equal(a[j, :u], r[j, :u])
        # The threshold concerns distance at the SAME tick, not cross-track error.
        diff = np.flatnonzero(gap[h:] >= 1.) + h
        first = int(diff[0]+1) if len(diff) else -1
        reenter = np.flatnonzero(gap[first:] < 1.) if first > 0 else []
        turn = np.abs(np.diff(np.unwrap(np.r_[q[0, 2], q[:length, 10]]))).cumsum()
        def phase(t):
            if np.degrees(turn[-1]) < 10:
                return 'low_yaw'
            if t > length:
                return 'past_reference'
            g = turn[t-1]/turn[-1] if t > 0 else 0.
            return 'entry' if g < .1 else 'during' if g < .9 else 'exit'
        details.append(dict(
            first_incident=end if row.y in (1, 2) else -1, first_gap=first, last_comparable_tick=same,
            comparable_after_release=max(0, same-h),
            gap_delay=first-h if first > 0 else np.nan, max_gap=gap.max(), last_gap=gap[-1],
            return_tick=first+1+int(reenter[0]) if len(reenter) else -1,
            release_phase=phase(h) if live else 'ended', end_phase=phase(end),
            gap_phase=phase(first) if first > 0 else 'none',
            ref_total_yaw_deg=np.degrees(turn[-1]), distance_at_release=p[h, 5] if live else np.nan,
            edge_at_release=p[h, 7] if live else np.nan, min_ttc=p[h:end, 15].min() if live else np.nan,
            speed_at_release=p[h, 3] if live else np.nan, bearing_at_release=p[h, 4] if live else np.nan,
            seconds_left=p[h, 6] if live else np.nan, last_lead_gap=p[h-1, 16] if live else np.nan,
            last_ttc=p[h-1, 15] if live else np.nan, previous_steer=a[j, h-1, 1] if live else np.nan,
            first_steer=a[j, h, 1] if live else np.nan, reference_steer=r[j, h, 1] if live else np.nan,
            first_accel_mps2=p[h, 12] if live else np.nan, reference_accel_mps2=q[h, 12] if live else np.nan,
            step_steer_change=a[j, h, 1]-a[j, h-1, 1] if live else np.nan,
            step_accel_change=p[h, 12]-p[h-1, 12] if live else np.nan,
            heading_change=np.degrees(np.unwrap(np.r_[p[0, 2], p[:u, 10]])[-1]-p[0, 2]),
            speed_change=p[u-1, 11]-abs(p[0, 3]), displacement=np.linalg.norm(p[u-1, 8:10]-p[0, :2]),
            prefix_gap=gap[u-1], prefix_steer_l1=np.abs(a[j, :u, 1]).sum(),
            prefix_acc_l1=np.abs(a[j, :u, 0]).sum(),
            release_delta_acc=a[j, h, 0]-r[j, h, 0] if live else np.nan,
            release_delta_steer=a[j, h, 1]-r[j, h, 1] if live else np.nan,
            release_action_l2=np.linalg.norm(a[j, h]-r[j, h]) if live else np.nan))
    return pd.concat([df.drop(columns=['full']), pd.DataFrame(details)], axis=1)


def main():
    timing()
    refs = read(P/'refs.csv').set_index(KEY)
    with np.load(P/'refs.npz') as f:
        rt = f['trajectory']
    history = read(ROOT/'history_dev.csv').set_index(KEY).loc[refs.index]
    assert len(refs) == 159 and refs.y.eq(0).all()
    data, cells = [], {}
    for model in MODELS:
        base = read(ROOT/f'out/womd/{model}.csv')
        base = base[base.arm == 'A'].set_index(KEY)
        assert base.index.is_unique and len(base) == 768
        assert np.array_equal(base.loc[refs.index, 'y'], history['A' if model == 'P350' else model])
        rows = describe(model, refs, rt, base)
        data.append(rows)
        for key, f in rows.groupby(np.where(rows.arm == 'Ghalf', 'half', rows.arm + rows.h.astype(str))):
            cells[model, key] = f.set_index(KEY).loc[refs.index]
    detail = pd.concat(data, ignore_index=True)
    write(detail, 'handoff_details')
    cross_checks(detail, refs, history)
    contrasts, phase_counts = [], []
    subsets = dict(all=np.ones(len(refs), bool), fit=refs.source != 'C275', C275_success=refs.source == 'C275')
    for s in ['I_all_fail', 'p0_common_fail', 'D_fail_I_all_safe', 'D_safe_I_all_fail', 'old_safe_I_all_fail', 'stable7']:
        subsets[s] = history[s].values
    for (model, arm), q in cells.items():
        comparisons = [('A', q.original_y, q.original_end)]
        if arm.startswith('Gmean'):
            other = 'G' + arm[5:]
            comparisons.append((other, cells[model, other].y, cells[model, other].end))
        else:
            if arm != 'G1':
                prev = {'G3':'G1', 'G6':'G3', 'G10':'G6', 'G15':'G10', 'half':'G15'}[arm]
                comparisons.append((prev, cells[model, prev].y, cells[model, prev].end))
            if model != 'I909':
                comparisons.append(('I909', cells['I909', arm].y, cells['I909', arm].end))
        for subset, ix in subsets.items():
            if not np.any(ix):
                continue
            x = q[ix]
            for ref, y0, t0 in comparisons:
                pools = {'all': x}
                if arm.startswith('Gmean') and ref != 'A':
                    pools.update(complete=x[x.end >= x.h], both_live=x[x.end > x.h], early=x[x.end < x.h])
                for pool, part in pools.items():
                    if not len(part):
                        continue
                    contrasts.append(dict(model=model, arm=arm, subset=subset, ref=ref, pool=pool,
                        pre_done=part.pre_done.sum(), early=(part.end < part.h).sum(),
                        completed=part.input_complete.sum(), mean_dv=part.speed_change.mean(),
                        mean_abs_yaw=part.heading_change.abs().mean(), mean_displacement=part.displacement.mean(),
                        mean_prefix_gap=part.prefix_gap.mean(),
                        **paired(part.index.get_level_values(0), part.y, y0.loc[part.index],
                                 part.end, t0.loc[part.index])))
            if subset in ('all', 'fit', 'C275_success'):
                live = x[x.pre_done == 0]
                # Include measured positions after the final command of either life, never extrapolate.
                comparable = live[live.comparable_after_release > 0]
                gap = comparable[comparable.first_gap > 0]
                recovered = gap[gap.return_tick > 0]
                can_return = gap[gap.first_gap < gap.last_comparable_tick]
                assert (recovered.return_tick > recovered.first_gap).all()
                assert (recovered.return_tick <= recovered.last_comparable_tick).all()
                phase_counts.append(dict(model=model, arm=arm, subset=subset, n=len(live),
                    reached=live.y.eq(0).sum(), comparable=len(comparable), departed=len(gap),
                    reentry_observable=len(can_return), reentered=len(recovered),
                    strict_live_gap=(gap.first_gap < gap.last_comparable_tick).sum(),
                    strict_live_return_opportunity=(gap.first_gap + 1 < gap.last_comparable_tick).sum(),
                    strict_live_return=(recovered.return_tick < recovered.last_comparable_tick).sum(),
                    success_after_gap=gap.y.eq(0).sum(), success_after_reentry=recovered.y.eq(0).sum(),
                    speed_signed=live.speed_at_release.median(), abs_steer=live.first_steer.abs().median(),
                    ref_abs_steer=live.reference_steer.abs().median(),
                    steer_step_abs_change=live.step_steer_change.abs().median(),
                    steer_ref_abs_diff=live.release_delta_steer.abs().median(),
                    longitudinal_ref_abs_diff=live.release_delta_acc.abs().median(),
                    min_ttc_median=live.min_ttc.median(), edge_available=live.edge_at_release.notna().sum(),
                    release_action_median=live.release_action_l2.median(), delay_median=gap.gap_delay.median() if len(gap) else np.nan,
                    **{f'{k}_{phase}': (mask & live[variable].eq(phase)).sum()
                       for k, mask, variable in [('failed', live.y != 0, 'end_phase'),
                               ('incident',live.y.isin([1, 2]), 'end_phase'),
                               ('fail_first_gap', live.y != 0, 'gap_phase')]
                       for phase in ('entry', 'during', 'exit', 'low_yaw', 'past_reference', 'none')}))
    write(contrasts, 'handoff_pairs')
    write(phase_counts, 'handoff_phase')


if __name__ == '__main__':
    main()
