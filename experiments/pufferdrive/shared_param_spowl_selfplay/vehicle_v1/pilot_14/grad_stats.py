"""Pilot14-P0. Use python -B grad_stats.py after copying out/{D300,C300} from the server.

All gradients point uphill. The 'all32' rows describe the 32 individual steps,
not 32 independent samples. 'step32' describes only the last step. Radius is
the cumulative parameter displacement from the original checkpoint. 'pooled'
retains every repeat, including the identical momentum-only controls.
"""
from math import acos, degrees
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent / 'out'


def describe(df, keys, values):
    """Between-batch or between-sequence spread, with undefined angles omitted."""
    g = df.groupby(keys, sort=False)[values]
    table = g.agg(['mean', 'std', 'median', 'min', 'max'])
    for q, label in [(.25, 'p25'), (.75, 'p75')]:
        tmp = g.quantile(q)
        tmp.columns = pd.MultiIndex.from_product([tmp.columns, [label]])
        table = pd.concat([table, tmp], axis=1)
    table.columns = ['_'.join(k) for k in table.columns]
    return table


def angle(cos):
    return cos.clip(-1, 1).map(lambda x: degrees(acos(x)), na_action='ignore')


def gradients(folder):
    c = pd.read_csv(folder / 'components.csv')
    p = pd.read_csv(folder / 'pairs.csv')
    # Re-running the append-based raw diagnostic would silently multiply batches.
    assert not c.duplicated(['batch', 'subset', 'component']).any()
    assert not p.duplicated(['batch', 'subset', 'x', 'y']).any()
    c['angle_adam'] = angle(c.cos_adam)
    c['proj_adam'] = (c.norm * c.cos_adam).where(c.norm != 0, 0.)
    c['adam_negative'] = c.dot_adam.lt(0).where(c.cos_adam.notna()).astype(float)
    keys = ['subset', 'component']
    z = c.groupby(keys, sort=False)
    stats = z.agg(batches=('batch', 'size'), states=('n', 'sum'), defined_adam=('cos_adam', 'count'),
                  negative_adam=('adam_negative', 'sum'), conflict_adam=('adam_negative', 'mean'),
                  max_relative_residual=('error', 'max'))
    # proj_total is <g_i,g_total>/||g_total||². proj_adam is <g_i,delta>/||delta||.
    stats = stats.join(describe(c, keys, ['norm','share','proj_total','proj_adam','dot_adam','cos_adam','angle_adam']))
    stats.to_csv(folder / 'grad_components.csv')

    # The post-accident task vector is exactly zero. Recover the dot product
    # of post-accident process gradients with clean task gradients by subtraction.
    norms = c.pivot(index='batch', columns=['subset','component'], values='norm')
    assert (norms['post'][['goal','risk','task']] == 0).all().all()
    dot = p.pivot(index='batch', columns=['subset','x','y'], values='dot')
    dot = dot['all'] - dot['pre']
    extra = []
    for (x, y), values in dot.items():
        if x in ('goal','risk','task'):
            x, y = y, x
        if x not in ('near','q','qonly','survival','drive') or y not in ('goal','risk','task'):
            continue
        denom = norms['post',x] * norms['pre',y]
        cs = (values / denom.where(denom > 0)).clip(-1, 1)
        extra.append(pd.DataFrame(dict(subset='post_vs_pre', x=x, y=y, dot=values, cos=cs, deg=angle(cs))).reset_index())
    p = pd.concat([p, *extra], ignore_index=True)
    # Exclude zero-norm pairs even if the subtracted dot has floating-point noise.
    p['dot'] = p['dot'].where(p.cos.notna())
    p['negative'] = p['dot'].lt(0).where(p.cos.notna()).astype(float)
    p['neg_mass'] = (-p['dot']).clip(lower=0)
    p['abs_dot'] = p['dot'].abs()
    p['negative_dot'] = p['dot'].where(p['dot'] < 0)
    keys = ['subset','x','y']
    stats = p.groupby(keys, sort=False).agg(batches=('batch','size'), defined=('cos','count'),
        negative=('negative','sum'), conflict_rate=('negative','mean'), negative_strength=('neg_mass','mean'),
        mean_when_negative=('negative_dot','mean'), sum_negative_magnitude=('neg_mass','sum'),
        sum_absolute_dot=('abs_dot','sum'))
    stats['negative_mass_fraction'] = stats.sum_negative_magnitude / stats.sum_absolute_dot.where(stats.sum_absolute_dot > 0)
    stats = stats.join(describe(p, keys, ['dot','cos','deg']))
    stats.to_csv(folder / 'grad_pairs.csv')
    print(folder.name, 'max residual', c.error.max())
    print(stats.loc['all'][['cos_median','deg_median','negative','defined','conflict_rate']].loc[
        [('drive','task'),('q','goal'),('q','risk'),('near','goal'),('goal','risk'),('task','total')]])

    # Each gradient here is at the checkpoint. These are pre-Adam ablations.
    rows = []
    previous = norms['all','total']
    for arm, name, removed in [('C1','qonly','qonly'), ('C2','q','survival'), ('D','drive','near')]:
        a, b = norms['all','total'], norms['all',name]
        inner = p.query("subset == 'all' and x == @name and y == 'total'").set_index('batch')['dot']
        residual = (a*a + b*b - 2*inner).clip(lower=0).pow(.5)
        # Previous means B for C1, C1 for C2, C2 for D. The side connecting
        # the vectors is exactly the norm of the newly removed contribution.
        cs = (residual**2 + previous**2 - norms['all',removed]**2) / (2 * previous * residual)
        rows.append(pd.DataFrame(dict(arm=arm, relative_norm=residual/a, angle_previous=angle(cs),
            angle_B=angle((a*a-inner)/(a*residual)))).reset_index())
        previous = residual
    cuts = pd.concat(rows, ignore_index=True)
    describe(cuts, ['arm'], ['angle_B','angle_previous','relative_norm']).to_csv(folder / 'grad_cuts.csv')


def updates(folder, files):
    a = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    assert not a.duplicated(['rep','arm','step']).any()
    assert a.groupby(['rep','arm']).step.apply(lambda s: sorted(s) == list(range(1,33))).all()
    ref = ['pre','change','radius','action','dot_task','improve','newscore']
    b = a[a.arm == 'B'][['rep','step',*ref]]
    a = a.merge(b, on=['rep','step'], suffixes=['','_B'], validate='many_to_one', how='left')
    assert a.radius_B.notna().all()
    for key in ['pre','change','radius','action']:
        a[key+'_ratio_B'] = a[key] / a[key+'_B'].where(a[key+'_B'] > 0)
    for key in ['dot_task','improve','newscore']:
        a[key+'_minus_B'] = a[key] - a[key+'_B']
    # Original uncut score evaluated with the same draw at initial, pre and post parameters.
    a['gain_from_initial'] = a.newscore - a.initial
    a['sat_change'] = a.sat - a.sat_before
    a['task_oppose'] = a.dot_task.lt(0).where(a.angle_task.notna()).astype(float)
    a['grad_oppose'] = a.angle_grad.gt(90).where(a.angle_grad.notna()).astype(float)
    a['history_aligned'] = a.angle_mom.lt(90).where(a.angle_mom.notna()).astype(float)
    a['improved'] = (a.improve > 0).astype(float)
    a['clipped'] = (a.post < a.pre * (1 - 1e-5)).astype(float)
    fields = ['pre','post','change','radius','angle_B','angle_task','angle_grad','angle_mom',
              'gtask','dot_task','action','sat_before','sat','sat_change','score','newscore','improve',
              'gain_from_initial','pre_ratio_B','change_ratio_B','radius_ratio_B','action_ratio_B',
              'dot_task_minus_B','improve_minus_B','newscore_minus_B']
    a = pd.concat([a[a.step==1].assign(period='step1'), a[a.step==32].assign(period='step32'),
                   a.assign(period='all32')], ignore_index=True)
    a = pd.concat([a, a.assign(rep='pooled')], ignore_index=True)
    keys = ['period','arm','rep']
    rates = a.groupby(keys, sort=False).agg(n=('step','size'), clips=('clipped','sum'),
        task_opposition=('task_oppose','mean'), grad_opposition=('grad_oppose','mean'),
        aligned_history=('history_aligned','mean'), improved_rate=('improved','mean'))
    stats = rates.join(describe(a, keys, fields))
    stats.to_csv(folder / 'adam_summary.csv')
    for t in ['step1','step32']:
        print(folder.name, t)
        print(stats.xs((t,'pooled'), level=('period','rep'))[
            ['pre_mean','change_mean','radius_ratio_B_mean','angle_B_mean','angle_task_mean',
             'angle_grad_mean','angle_mom_mean','gain_from_initial_mean']].to_string())


if __name__ == '__main__':
    for model in ['D300','C300']:
        directory = OUT / model
        if (directory / 'pairs.csv').exists():
            gradients(directory)
        files = sorted(directory.glob('update_*_*.csv'))
        if files:
            updates(directory, files)
