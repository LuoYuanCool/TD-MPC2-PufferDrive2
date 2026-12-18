"""CPU analysis of committed default-Actor cells. No model load or simulation."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import stats02 as old  # Only metric definitions and numerical kernels. No old writers.

ROOT = Path(__file__).resolve().parent
P2 = ROOT.parent / 'pilot_02_mppi'
OUT = ROOT / 'tables'
STEPS = (315000, 320000, 325000, 330000)
GROUPS = ('R0', 'R1')
BASE = {'T1A': ('T1', 310000), 'DA': ('D', 300000)}
DRAWS = old.SEARCH['bootstrap']
assert DRAWS['draws'] == 20000 and DRAWS['unit'] == 'scenario'


@lru_cache(None)
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(2**20), b''):
            h.update(data)
    return h.hexdigest()


def cell(cohort, group, step):
    current = group in GROUPS
    root = ROOT if current else P2
    source = ROOT.parent / 'pilot_01' if group == 'D' else root
    ckpt = source / group / 'checkpoints' / f'step-{step:08d}.pt'
    path = root / 'eval' / group / str(step) / cohort / 'A_all'
    vehicles = path / 'vehicles.csv'
    manifest = ROOT.parent / 'manifests' / f'{cohort}.json'
    data = json.loads((path / 'summary.json').read_text())
    ident = data['identity']
    expected = dict(experiment=f'vehicle_v1/{source.name}', checkpoint=str(ckpt),
                    group=group, cohort=cohort, step=step, seed=1, eval_seed=old.SEARCH['evaluation_seed'],
                    mode='A', scope='all', preference='default', route='Global',
                    weight_hash=digest(ckpt), manifest_hash=digest(manifest))
    if current:
        expected['planning'] = False
        assert all(data[k] == step for k in ('actor_updates', 'readout_updates', 'gradient_updates')), path
        assert str(ROOT / 'eval03.py') in ident['code'], path
        assert all(digest(Path(p)) == v for p, v in ident['code'].items()), path
    else:
        expected['code'] = json.loads((P2 / 'configs/frozen.json').read_text())['files']
    assert not data['planner'] and all(ident[k] == v for k, v in expected.items()), path
    assert data['checks']['vehicles.csv'] == digest(vehicles), path

    d = pd.read_csv(vehicles, dtype={'scenario_id': str}).set_index(old.KEY).sort_index()
    scenes = json.loads(manifest.read_text())['scenes']
    keys = {(s['scenario_id'], t) for s in scenes for t in s['track_ids']}
    assert d.index.is_unique and set(d.index) == keys and len(scenes) == 256, path
    assert len(d) == dict(fixed=1462, independent=1471, fresh=1578)[cohort], path
    assert (d[['w_progress', 'w_comfort', 'w_risk']] == 1).all().all(), path
    assert (d.incident == (d.collision | d.offroad)).all(), path
    assert (d.incident == (d.first_incident_tick >= 0)).all(), path
    assert (d.safe_success == (d.success & ~d.incident)).all(), path
    assert (d.dnf == (d.timeout & ~d.incident)).all(), path
    d['safe'] = d.safe_success
    d['first_off'], d['first_col'] = d.first_event == 2, d.first_event == 1
    assert (d.first_off | d.first_col).equals(d.incident) and d.first_event.isin([0, 1, 2]).all(), path
    assert not ((d.first_off & ~d.offroad) | (d.first_col & ~d.collision)).any(), path
    assert (d[old.O].sum(axis=1) == 1).all(), path
    d['out'] = d[old.O].idxmax(axis=1)
    d['long_stop'], d['speed'], d['km'] = d.long_stationary, d.average_speed, d.distance_m / 1000
    d['segments'] = d.collision_events + d.offroad_events
    d['events_per_km'], d['return_ddr'] = d.segments, d.ddr_v4_return
    assert np.isfinite(d[old.METRICS]).all().all(), path
    counts = data['summaries']['all_agents']
    assert counts['n_vehicles'] == len(d) and counts['n_scenes'] == 256, path
    for field in ('safe_success', 'incident', 'dnf', 'collision', 'offroad', 'long_stationary'):
        assert counts['n_' + field] == d[field].sum(), (path, field)
    info = {k: v for k, v in expected.items() if k != 'code'}
    info.update(summary=str(path / 'summary.json'), vehicles=str(vehicles), vehicles_hash=digest(vehicles),
                summary_hash=digest(path / 'summary.json'), n=len(d))
    return d, info


def label(group, step):
    return group if step == STEPS[-1] else f'{group}_{step // 1000}K'


def load(baseline):
    records, index = {}, []
    for cohort in old.SETS:
        models = BASE.copy()
        if not baseline:
            for step in STEPS if cohort == 'fixed' else STEPS[-1:]:
                models.update({label(g, step): (g, step) for g in GROUPS})
        rows = records[cohort] = {}
        for name, (group, step) in models.items():
            d, info = cell(cohort, group, step)
            if rows:
                pd.testing.assert_frame_equal(rows['T1A'][old.CHECK], d[old.CHECK], check_exact=True)
            rows[name] = d
            index.append(dict(label=name, **info))
    pooled = records['pooled'] = {}
    for name in records['fresh']:
        pooled[name] = pd.concat({c: records[c][name] for c in old.SETS}, names=['cohort'])
    a = pooled['T1A']
    long = a.start_goal_distance >= 100
    assert (len(a), a.safe.sum(), a.incident.sum(), a.dnf.sum(), a.first_off.sum(),
            long.sum(), a[long].safe.sum()) == (4511, 4081, 297, 133, 111, 878, 794)
    return records, pd.DataFrame(index)


def comparisons(step):
    r0, r1 = [label(g, step) for g in GROUPS]
    return [(r1, r0), (r0, 'T1A'), (r1, 'T1A')]


def transitions(a, b):
    # a is the old policy. All rows have already been aligned by scenario and track.
    counts = {f'{x}_to_{y}': int(((a.out == x) & (b.out == y)).sum()) for x in old.O for y in old.O}
    assert sum(counts.values()) == len(a)
    counts.update(col_to_off=int((a.first_col & b.first_off).sum()),
                  off_to_col=int((a.first_off & b.first_col).sum()),
                  rescued=int((~a.safe & b.safe).sum()), lost=int((a.safe & ~b.safe).sum()))
    assert counts['rescued'] - counts['lost'] == b.safe.sum() - a.safe.sum()
    return counts


def vehicle_tables(cohort, rows, pairs):
    fields = old.CHECK + ['out', 'first_event', 'first_incident_tick', 'success', 'timeout'] + old.METRICS
    fields.remove('events_per_km')  # the estimator uses summed segments / summed kilometres
    raw = [d[fields].reset_index().assign(cohort=cohort, label=k) for k, d in rows.items()]
    changes = []
    for new, ref in pairs:
        a, b = rows[ref], rows[new]
        changes.append(a[old.CHECK].assign(
            cohort=cohort, label=f'{new}-{ref}', old=a.out, new=b.out, rescued=~a.safe & b.safe,
            lost=a.safe & ~b.safe, first_event_old=a.first_event, first_event_new=b.first_event,
            collision_old=a.collision, collision_new=b.collision,
            offroad_old=a.offroad, offroad_new=b.offroad).reset_index())
    return raw, changes


def estimate(d, mask, scene, weights):
    nscenes = int(scene.max()) + 1
    matrix = np.zeros((nscenes, len(old.METRICS) + 3))
    subset = d.loc[mask]
    values = np.c_[subset[old.METRICS].to_numpy(float), np.ones(len(subset)), subset.km, np.zeros(len(subset))]
    np.add.at(matrix, scene[mask], values)
    matrix[:, -1] = 1 / nscenes
    # Keep total km and segment counts as totals, even for the descriptive pooled row.
    if weights is None:
        total = matrix.sum(axis=0)
        total[-1] = 1
        return old.div(total), None, total[:8]
    return old.calc(matrix, weights)


def analyse(records):
    rng = np.random.default_rng(DRAWS['seed'])
    weights = rng.multinomial(256, np.full(256, 1/256), size=DRAWS['draws']).astype(float)
    metrics, paired, flows, raw, changes = [], [], [], [], []
    for cohort, rows in records.items():
        a = rows['T1A']
        steps = STEPS if cohort == 'fixed' else STEPS[-1:]
        pairs = [pair for step in steps for pair in comparisons(step)]
        if cohort != 'pooled':
            v, t = vehicle_tables(cohort, rows, pairs)
            raw.extend(v)
            changes.extend(t)
        # Pooled counts are descriptive only. The resampling unit is a whole scenario within one set.
        levels = ['cohort', 'scenario_id'] if cohort == 'pooled' else 'scenario_id'
        scene = a.groupby(level=levels, sort=True).ngroup().to_numpy()
        assert scene.max() + 1 == (768 if cohort == 'pooled' else 256)
        masks = dict(all=np.ones(len(a), bool), long=a.start_goal_distance >= 100,
                     short=a.start_goal_distance < 100, target=a.is_target,
                     outside_target=a.is_target & ~a.starts_inside_goal_radius, peers=~a.is_target)
        for population, mask in masks.items():
            mask = np.asarray(mask)
            base = dict(cohort=cohort, population=population, n=int(mask.sum()))
            estimates = {k: estimate(d, mask, scene, None if cohort == 'pooled' else weights)
                         for k, d in rows.items()}
            movement = {f'{new}-{ref}': transitions(rows[ref].loc[mask], rows[new].loc[mask])
                        for new, ref in pairs}
            windows = [(base, estimates, pairs, movement)]
            if cohort == 'fixed':
                # Average within each bootstrap draw to keep the same scene multiplicities at all three nodes.
                means = {'T1A': estimates['T1A']}
                for g in GROUPS:
                    vals = [estimates[label(g, step)] for step in STEPS[-3:]]
                    means[g] = tuple(np.mean(v, axis=0) for v in zip(*vals))
                means_flow = {}
                for i, (new, ref) in enumerate(comparisons(STEPS[-1])):
                    items = [movement['-'.join(comparisons(step)[i])] for step in STEPS[-3:]]
                    means_flow[f'{new}-{ref}'] = pd.DataFrame(items).mean().to_dict()
                windows.append((dict(base, cohort='fixed_last3'), means, comparisons(STEPS[-1]), means_flow))
            for key, cells, effects, moves in windows:
                for name, (pt, _, counts) in cells.items():
                    if key['cohort'] == 'fixed_last3' and name == 'T1A':
                        continue
                    metrics.append(dict(**key, label=name, **dict(zip(old.METRICS, pt)),
                                        **{k + '_n': v for k, v in zip(old.METRICS, counts)}))
                for new, ref in effects:
                    effect = f'{new}-{ref}'
                    flows.append(dict(**key, label=effect, **moves[effect]))
                    if cohort == 'pooled':
                        continue
                    point, draws, net = [x - y for x, y in zip(cells[new], cells[ref])]
                    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
                    for j, k in enumerate(old.METRICS):
                        paired.append(dict(**key, label=effect, metric=k, unit=old.UNITS[j],
                                           difference=point[j], net=net[j] if j < len(net) else '',
                                           low=lo[j], high=hi[j]))
    return dict(metrics=pd.DataFrame(metrics), paired=pd.DataFrame(paired),
                transitions=pd.DataFrame(flows), vehicles=pd.concat(raw, ignore_index=True),
                vehicle_transitions=pd.concat(changes, ignore_index=True))


def choose(metrics, index):
    pooled = metrics[metrics.cohort == 'pooled'].set_index(['population', 'label'])
    checks = {}
    for group in GROUPS:
        a = pooled.loc['all', group]
        checks[group] = dict(success=bool(a.safe_n > 4081), incidents=bool(a.incident_n <= 297),
                             first_off=bool(a.first_off_n <= 111),
                             long_success=bool(pooled.loc[('long', group), 'safe_n'] >= 794))
    eligible = [g for g in GROUPS if all(checks[g].values())]
    winner = max(eligible, key=lambda g: (pooled.loc[('all', g), 'safe_n'], g == 'R0'), default='T1A')
    ckpt, = index.loc[index.label == winner, 'checkpoint'].unique()
    return dict(recommended=winner, checkpoint=ckpt, checks=checks, eligible=eligible,
                bootstrap=DRAWS, primary='R1-R0', endpoint=STEPS[-1])


def table(header, rows):
    bar = ['---'] + ['---:'] * (len(header) - 1)
    return '\n'.join('|' + '|'.join(map(str, row)) + '|' for row in [header, bar, *rows])


def report(data, decision):
    frame = data['metrics'].set_index(['cohort', 'population', 'label'])
    flow = data['transitions'].set_index(['cohort', 'population', 'label'])
    pairs = data['paired'].set_index(['cohort', 'population', 'label', 'metric'])

    def count(x):
        return f'{x:,.0f}' if float(x).is_integer() else f'{x:,.2f}'

    def scores(c, k, title):
        a = frame.loc[c, 'all', k]
        long, short = [frame.loc[c, pop, k] for pop in ('long', 'short')]
        success = lambda r: f'{count(r.safe_n)}/{int(r.n):,}'
        return [title, f'{success(a)}（{a.safe:.2f}%）', *[count(v) for v in (
            a.incident_n, a.dnf_n, a.first_col_n, a.first_off_n, a.collision_n, a.offroad_n)],
            success(long), success(short)]

    def interval(c, k, metric, pop='all'):
        r = pairs.loc[c, pop, k, metric]
        return f'{r.difference:+.2f} [{r.low:+.2f}, {r.high:+.2f}]'

    names = {'R0': 'R0 330K', 'R1': 'R1 330K', 'T1A': 'T1A 310K', 'DA': 'D 300K'}
    contrasts = ['-'.join(p) for p in comparisons(STEPS[-1])]
    headers = ['无事故到达', '事故', '无事故超时', '首碰撞', '首出界', '任意碰撞', '任意出界', '长途成功', '中短途成功']
    pooled = [scores('pooled', k, name) for k, name in names.items()]
    net = []
    for effect in contrasts:
        new, ref = effect.split('-')
        t = flow.loc['pooled', 'all', effect]
        a = frame.loc['pooled', 'all', new] - frame.loc['pooled', 'all', ref]
        changes = [a.safe_n, a.incident_n, a.dnf_n, a.first_col_n, a.first_off_n, a.collision_n, a.offroad_n]
        for pop in ('long', 'short'):
            changes.append(frame.loc[('pooled', pop, new), 'safe_n'] - frame.loc[('pooled', pop, ref), 'safe_n'])
        net.append([effect.replace('-', '−'), count(t.rescued), count(t.lost), *[f'{v:+.0f}' for v in changes]])
    winner = decision['recommended']
    failures = {'success': '无事故到达未超过 4,081', 'incidents': '事故超过 297',
                'first_off': '首出界超过 111', 'long_success': '长途成功少于 794'}
    reasons = []
    for group, checks in decision['checks'].items():
        reason = '、'.join(failures[k] for k, ok in checks.items() if not ok)
        reasons.append(f"{group} {reason or '满足全部条件'}")
    delta = int(flow.loc[('pooled', 'all', 'R1-R0'), 'rescued'] - flow.loc[('pooled', 'all', 'R1-R0'), 'lost'])
    direction = '新增目标未提高合计成功数。' if delta <= 0 else '新增目标在本次同预算对照中提高了合计成功数。'
    lines = [
        '# 第三轮确定性 Actor 闭环结果',
        f"**推荐 {names[winner]}**\n\n`{decision['checkpoint']}`",
        f'同预算主比较 R1−R0 的无事故到达净变化为 {delta:+d} 辆。{direction}'
        '两支都从 T1A 310K 独立续训，D 300K 仅作历史参照。',
        table(['三套合计', *headers], pooled),
        table(['合计差值', '救回', '损失', *headers], net),
        '。'.join(reasons) + '。按 330K 终点筛选，要求成功超过 4,081、事故至多 297、首出界至多 111、'
        '长途成功至少 794。合格者以成功数排序，同分优先 R0。均未达标则保留 T1A。'
        '91% 和 92% 的目标分别是 4,106 和 4,151 辆。',
        '## 分场景集的终点结果',
        table(['场景集与模型', *headers], [scores(c, k, f'{c} · {k}') for c in old.SETS for k in names]),
        '所有场景都用默认偏好的确定性 Actor 控制全车，关闭规划。首生机动车按集合、scenario_id 和 track_id 对齐。'
        '无事故到达、事故与无事故超时互斥。'
        '同帧到达与事故计事故。首碰撞和首出界按首次事故分类，任意碰撞和任意出界可重叠。'
        '长途指起点距目标至少 100 m。救回指同一车辆从事故或无事故超时转为无事故到达，损失为反向变化。',
        '## 配对变化与 95% 区间',
        '各集 256 个场景，每集按场景有放回抽样 20,000 次。每次保留场景内全部车辆，模型与各层共享抽样，'
        '重算各层分母和总里程。区间取配对差第 2.5 和 97.5 百分位，率差单位为百分点。'
        '合计按车辆等权，仅作描述。训练只有种子 1，三套场景均已用于历史评估。',
    ]
    effects = []
    for k in contrasts:
        for c in [*old.SETS, 'fixed_last3']:
            t = flow.loc[c, 'all', k]
            title = 'fixed 末三均值' if c == 'fixed_last3' else c
            effects.append([k.replace('-', '−') + ' · ' + title, count(t.rescued), count(t.lost),
                            *[interval(c, k, v) for v in ('safe', 'incident', 'dnf', 'first_col', 'first_off')],
                            interval(c, k, 'safe', 'long'), interval(c, k, 'safe', 'short')])
    lines.append(table(['配对差值', '救回', '损失', *headers[:5], *headers[-2:]], effects))
    nodes = [scores('fixed', label(g, s), f'{g} {s // 1000}K') for g in GROUPS for s in STEPS]
    nodes.extend(scores('fixed_last3', g, g + ' 末三均值') for g in GROUPS)
    lines.extend([
        '## fixed 各节点与末三均值',
        table(['节点', *headers], nodes),
        '末三均值取 320K、325K、330K 的等权平均。固定集分母仍为 1,462 辆，'
        '配对区间按同一次场景抽样先算各节点差值再平均。末三均值仅用于观察稳定性。',
        ' · '.join(f'[{title}](../tables/{name}.csv)' for title, name in [
            ('评估索引', 'evaluation_index'), ('逐车结局', 'vehicles'), ('逐车转移', 'vehicle_transitions'),
            ('各层指标', 'metrics'), ('配对区间', 'paired'), ('转移表', 'transitions')])
        + ' · [筛选记录](../tables/selection.json)',
    ])
    return '\n\n'.join(lines) + '\n'


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--baseline', action='store_true', help='verify and print the six old cells without writes')
    args = cli.parse_args()
    records, index = load(args.baseline)
    if args.baseline:
        assert len(index) == 6
        for c, rows in records.items():
            for name, d in rows.items():
                long = d.start_goal_distance >= 100
                print(c, name, len(d), {k: int(d[k].sum()) for k in old.METRICS[:7]},
                      'long', int(d[long].safe.sum()), '/', int(long.sum()))
        return
    assert len(index) == 18
    data = analyse(records)
    data['evaluation_index'] = index
    decision = choose(data['metrics'], index)
    markdown = report(data, decision)
    OUT.mkdir(exist_ok=True)
    (ROOT / 'reports').mkdir(exist_ok=True)
    for name, frame in data.items():
        path = OUT / f'{name}.csv'
        frame.to_csv(path, index=False)
        print(path, len(frame))
    (OUT / 'selection.json').write_text(json.dumps(decision, indent=2, allow_nan=False) + '\n')
    (ROOT / 'reports/driving.md').write_text(markdown)
    print(markdown)


if __name__ == '__main__':
    main()
