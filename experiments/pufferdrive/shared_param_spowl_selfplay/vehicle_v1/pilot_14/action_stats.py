"""Pilot14-P0 14.1: map-clustered paired inference on dev only."""
import os
import sys
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
import pandas as pd

KEY = ['map_id', 't']
SLOTS = [str(t)+x for t in range(3) for x in 'as']
N_BOOT = 3000


def slices(x):
    long = x.initial_distance.ge(100)
    big = x.bearing_deg.abs().ge(25)
    return dict(all=np.ones(len(x), bool), long=long, short=~long, large=big, small=~big,
                short_large=~long & big, short_small=~long & ~big, near_large=x.initial_distance.lt(30) & big,
                **{f't{t}': x.t.eq(t) for t in [0,20,40,60]})


def paired(x):
    base = x[x.h == 0].set_index(KEY)
    a = x[x.h > 0].copy().reset_index(drop=True)
    assert not base.index.has_duplicates and not a.duplicated(KEY+['h','axis']).any()
    assert (a.groupby(KEY+['h']).size() == 6).all() and len(a) == 12*len(base)
    b = base.loc[pd.MultiIndex.from_frame(a[KEY])].reset_index(drop=True)
    out = a[['map_id','scenario_id','track_id','bearing_deg','initial_distance','t','h','axis','y','end','full','dist']].copy()
    out['old'] = b.y
    out['old_end'] = b.end
    out['old_full'] = b.full
    out['sy'] = a.y.eq(0).astype(int) - b.y.eq(0).astype(int)
    out['ay'] = a.y.isin([1,2]).astype(int) - b.y.isin([1,2]).astype(int)
    out['ty'] = a.y.eq(3).astype(int) - b.y.eq(3).astype(int)
    actual = a[['d'+s for s in SLOTS]].to_numpy()
    out['changed'] = (actual != 0).any(1)
    out['first_changed'] = (actual[:, :2] != 0).any(1)
    out['l2'] = np.linalg.norm(actual, axis=1)
    nominal = a[['nom'+s for s in SLOTS]].to_numpy()
    ran = np.arange(3)[None,:] < (a.full-a.t).to_numpy()[:,None]
    out['clipped'] = ((abs(actual-nominal)>1e-6) & ran.repeat(2, axis=1)).any(1)
    out['ended'] = a.full < a.t+a.h
    for name in ['R0','R','Rcut','R3','Q3real','Q3wm','r0','q0','q3','near','tail','drive','goal','risk','timeout','taskacc','task','utility']:
        out[name] = a[name]-b[name]
        if 'g_'+name+'0a' in b.columns:
            # Directional derivative at zero wrt the increments actually executed,
            # excluding clipping losses and unexecuted post-terminal increments.
            out['s_'+name] = (actual*b[['g_'+name+s for s in SLOTS]].to_numpy()).sum(1)
    assert not (out.sy[~out.changed] != 0).any()
    # A saturated H3 feedback perturbation can still change imagined actions.
    # Physical replay must exactly recover both returns when unchanged.
    same = ~out.changed
    assert out.loc[same, ['R','Rcut','R3']].eq(0).all().all()
    np.testing.assert_allclose(out.loc[same & out.h.eq(1), 'utility'], 0, atol=1e-6)
    return out


def summarize(rows, label, h, group, ids, weights, metrics):
    """Each bootstrap draw copies all of a map's times and actions together."""
    sums, records = [], []
    for name, (test, mask) in metrics.items():
        data = np.asarray(test, float)
        m = np.isfinite(data) & np.asarray(mask, bool)
        numer = np.bincount(ids[m], weights=data[m], minlength=weights.shape[1])
        denom = np.bincount(ids[m], minlength=weights.shape[1])
        binary = np.asarray(test).dtype == np.bool_
        sums += [numer, denom]
        rec = dict(model=label, h=h, group=group, metric=name,
                   count=int(numer.sum()) if binary else None,
                   hit_maps=int((numer>0).sum()) if binary else None,
                   n=int(denom.sum()), maps=int((denom>0).sum()),
                   estimate=data[m].mean() if m.any() else np.nan)
        records.append(rec)
    boot = weights @ np.stack(sums, axis=1)
    for i, rec in enumerate(records):
        num, den = boot[:, 2*i:2*i+2].T
        v = num[den>0]/den[den>0]
        # One observed map cannot support a between-map interval.
        lo, hi = np.quantile(v, [.025, .975]) if rec['maps'] >= 2 else (np.nan, np.nan)
        rows.append(dict(**rec, lo=lo, hi=hi, draws=len(v)))


def outcomes(y):
    return {'S': y==0, 'A': y.isin([1,2]), 'T': y==3}


def metrics(a):
    x = a.changed
    flip, diff = a.sy != 0, a.ay != 0
    rescue, loss = a.sy>0, a.sy<0
    both = flip & diff
    result = dict(nonzero=(x, True), identical_outcome=(a.y==a.old, x),
                  same_class=(~flip & ~diff, x), safe_flip=(flip, x), accident_flip=(diff,x),
                  gain=(rescue,x), loss=(loss,x), net_safe=(a.sy,x), net_accident=(a.ay,x),
                  net_safe_all=(a.sy,True), net_accident_all=(a.ay,True),
                  R_change=(a.R,x), Rcut_change=(a.Rcut,x), post_change=(a.R-a.Rcut,x),
                  L2=(a.l2,True), clipped=(a.clipped,True), ended_early=(a.ended,True),
                  first_nonzero=(a.first_changed,True),
                  imagined_without_change=(a.utility.abs()>1e-6,~x),
                  predicted_gain=(a.utility>0,x), predicted_loss=(a.utility<0,x),
                  derivative_positive=(a.s_utility>0,x), derivative_negative=(a.s_utility<0,x),
                  model_change=(a.utility,x), derivative=(a.s_utility,x))
    for s, m in outcomes(a.old).items():
        for t, n in outcomes(a.y).items():
            result[s+'_'+t] = (m & n, x)
    for name, truth, ok in [
        ('r0',a.R0,a.first_changed), ('q0',a.R,a.first_changed), ('q0_cut',a.Rcut,a.first_changed),
        ('Q3real',a.R3,x), ('Q3wm',a.R3,x), ('q3',a.R3,a.Q3wm.notna()),
        ('drive',a.R,x), ('drive_cut',a.Rcut,x), ('goal',a.sy,x), ('risk',a.ay,x),
        ('timeout',a.ty,x), ('taskacc',a.ay,x), ('utility',a.sy,x), ('task',a.sy,x),
        ('s_utility',a.sy,x), ('s_goal',a.sy,x), ('s_risk',a.ay,x), ('s_drive',a.R,x),
        ('s_model',a.utility,x), ('s_q0',a.R,a.first_changed)]:
        pred = a['s_utility' if name == 's_model' else name.removesuffix('_cut')]
        valid = x & ok & pred.notna()
        unequal = valid & (truth != 0)
        result['rank_'+name] = (pred*truth>0, unequal)
        result['predtie_'+name] = (pred==0, unequal)
        result['truetie_'+name] = (truth==0, valid)
        if name in ('q0','Q3real','Q3wm','drive'):
            result['rank1e6_'+name] = (pred*truth>0, valid & truth.abs().gt(1e-6))
    # Test conflicts only on observed outcome changes. Risk ties are never
    # credited as a correct ranking on e.g. S -> T.
    good = (a.sy*a.goal>0) & (a.ay*a.risk>0)
    task_right = a.sy*a.task>0
    wrong = a.sy*a.utility<0
    q_up = (a.q0>0) & (a.R>0) & a.first_changed
    q_down = (a.q0<0) & (a.R<0) & a.first_changed
    rank3 = x & a.Q3real.notna() & a.Q3wm.notna() & a.R3.ne(0)
    real_ok = (a.Q3real*a.R3>0).astype(int)
    imagined_ok = (a.Q3wm*a.R3>0).astype(int)
    result.update(
        rank_real_minus_wm=(real_ok-imagined_ok, rank3),
        rank_task_minus_total=((a.task*a.sy>0).astype(int)-(a.utility*a.sy>0).astype(int),x & flip),
        rank_goal_minus_total=((a.goal*a.sy>0).astype(int)-(a.utility*a.sy>0).astype(int),x & flip),
        rank_q0_minus_drive=((a.q0*a.R>0).astype(int)-(a.drive*a.R>0).astype(int),a.first_changed & a.R.ne(0)),
        wm_worse=((real_ok>imagined_ok),rank3), wm_better=((real_ok<imagined_ok),rank3),
        q_up_loss=(q_up & loss, x & flip),
        q_up_loss_given_loss=(q_up, x & loss), q_down_gain=(q_down & rescue, x & flip),
        q_up_loss_cut=(q_up & loss & (a.Rcut>0), x & flip),
        q_up_loss_post_only=(q_up & loss & (a.Rcut<=0), x & flip),
        q_up_net=(a.sy, x & q_up), q_up_incident=(a.ay, x & q_up),
        q_up_gain=(q_up & rescue,x & flip), q_up_loss_given_q_up=(loss,x & q_up),
        q_wrong_loss=((a.q0>0) & (a.R<0) & loss, a.first_changed & flip),
        q_wrong_gain=((a.q0<0) & (a.R>0) & rescue, a.first_changed & flip),
        drive_up_loss=((a.drive>0)&(a.R>0)&loss, x & flip),
        R_goal_conflict=(a.R*a.sy<0, x & flip & a.R.ne(0)),
        Rcut_goal_conflict=(a.Rcut*a.sy<0, x & flip & a.Rcut.ne(0)),
        R_post_flip=(a.R*a.Rcut<0,x & flip), task_both_right=(good,x & both),
        R_post_flip_all=(a.R*a.Rcut<0,x), R_post_nonzero=(a.R!=a.Rcut,x),
        post_exposed=((a.full>a.end) | (a.old_full>a.old_end),x),
        both_right_total_wrong=(good & task_right & wrong,x & both),
        task_right_total_wrong=(task_right & wrong,x & flip),
        task_wrong_total_right=((a.sy*a.task<0)&(a.sy*a.utility>0),x & flip),
        drive_conflict=(a.drive*a.sy<0,x & flip),
        goal_correct_risk_not_worse=((a.sy*a.goal>0) & (a.sy*a.risk<=0) & wrong, x & flip),
        benefit_positive_direction=(rescue,x & (a.utility>0)),
        harm_positive_direction=(loss,x & (a.utility>0)))
    return result


def analyze(path, model, rows):
    source = path/model
    files = sorted(source.glob('act_*.csv'))
    if not files:
        return
    raw = pd.concat([pd.read_csv(f, dtype={'scenario_id':str}) for f in files], ignore_index=True)
    # Q3 is observable iff a fourth physical action exists. A first incident
    # alone is not a valid reason for omitting a Q3 query.
    assert raw.Q3real.notna().eq(raw.full>raw.t+3).all() and raw.Q3wm.notna().eq(raw.Q3real.notna()).all()
    assert raw.R.eq(raw.Rcut)[raw.full==raw.end].all()
    np.testing.assert_allclose(raw.near+raw['tail'],raw.drive,atol=1e-6)
    np.testing.assert_allclose(raw.goal+raw.taskacc+raw.timeout,1,atol=1e-6)
    base = raw[raw.h==0]
    assert base.map_id.nunique() == len(files)*48 and (base.end > base.t).all()
    assert (base.groupby('map_id').end.nunique()==1).all()
    assert len(base) == sum((base[base.t == 0].end>t).sum() for t in [0,20,40,60])
    a = paired(raw)
    a.to_csv(source/'action_pairs.csv', index=False)
    maps = np.sort(base.map_id.unique())
    weights = np.random.default_rng(1401).multinomial(len(maps), np.ones(len(maps))/len(maps), size=N_BOOT).astype(float)
    print(model, len(files), 'blocks', len(maps), 'maps', len(base), 'states')
    ids = np.searchsorted(maps, base.map_id)
    m = dict(after_event=(base.full>base.end, True), post_R=(base.R-base.Rcut,base.y.isin([1,2])),
             post_positive=(base.R>base.Rcut,base.y.isin([1,2])), R=(base.R,True), Rcut=(base.Rcut,True))
    m['wm_minus_real_mae'] = (abs(base.Q3wm-base.R3)-abs(base.Q3real-base.R3),True)
    m['q0_minus_drive_mae'] = (abs(base.q0-base.R)-abs(base.drive-base.R),True)
    for name, truth in [('q0',base.R),('drive',base.R),('r0',base.R0),('Q3real',base.R3),('Q3wm',base.R3),
                        ('goal',base.y.eq(0)),('risk',base.y.isin([1,2])),('timeout',base.y.eq(3))]:
        delta = base[name]-truth
        m[name+'_pred'] = (base[name], True)
        m[name+'_truth'] = (truth, base[name].notna())
        m[name+'_bias'] = (delta, True)
        m[name+'_mae'] = (abs(delta), True)
        m[name+'_mse'] = (delta**2, True)
    for name, mask in {**slices(base), **outcomes(base.y)}.items():
        summarize(rows, model, 0, name, ids, weights, {k:(v,mask & ok) for k,(v,ok) in m.items()})
    for h in [1,3]:
        u = a[a.h==h]
        # Matched contrast includes all attempted signs and retains exact
        # zero-change branches, so clipping cannot select different subsets.
        plus, minus = (u[u.axis.eq(k)].set_index(KEY).sort_index() for k in ['grad+','grad-'])
        assert plus.index.equals(minus.index)
        contrast = {k:(plus[k]-minus[k], True) for k in ['sy','ay','ty','R','Rcut','utility','s_utility','l2']}
        summarize(rows,model,h,'grad+_minus_grad-',np.searchsorted(maps,plus.index.get_level_values(0)),weights,contrast)
        groups = dict(**slices(u), **outcomes(u.old), **{k:u.axis.eq(k) for k in u.axis.unique()})
        groups['pre3_clean'] = (u.end>u.t+3) & (u.old_end>u.t+3)
        groups['full_h'] = (u.full>=u.t+h) & (u.old_full>=u.t+h)
        for name, mask in groups.items():
            z = u[mask]
            summarize(rows, model, h, name, np.searchsorted(maps,z.map_id), weights, metrics(z))


if __name__ == '__main__':
    target = Path(sys.argv[1] if len(sys.argv)>1 else 'out')
    rows = []
    for model in ['D300','C275','C300']:
        analyze(target, model, rows)
    result = pd.DataFrame(rows)
    result.to_csv(target/'action_stats.csv',index=False)
    sel = ['nonzero','rank_q0','rank_drive','rank_goal','rank_risk','rank_utility','q_up_loss','both_right_total_wrong','net_safe','net_accident']
    print(result[(result.group.eq('all') & result.metric.isin(sel)) |
                 (result.group.isin(['grad+','grad-']) & result.metric.isin(['net_safe','net_accident']))].to_string(index=False))
