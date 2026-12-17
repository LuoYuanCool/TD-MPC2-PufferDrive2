"""Vehicle pilot reporting. Read committed evaluations only, with no policy or simulator import."""
import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parent
FLEETS = ('fixed', 'independent', 'fresh')
GROUPS = ('B', 'D', 'Dplus')
NAMES = {'common': '公共前缀', 'B': 'B', 'D': 'D', 'Dplus': 'D+'}
STATES = ('safe_success', 'incident', 'dnf')
METRICS = ('safe_success_rate', 'incident_rate', 'dnf_rate', 'collision_rate', 'offroad_rate',
           'long_safe_rate', 'events_per_km', 'average_speed', 'long_stationary_rate')
LABELS = ('无事故到达', '事故', '无事故超时', '碰撞', '出界', '长途无事故到达', '事故段/km', '均速 m/s', '长停')
FINAL = 300000


def write(path, value):
    with NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as f:
        f.write(value)
    Path(f.name).replace(path)


def write_csv(name, rows):
    if not rows:
        return
    buf = io.StringIO()
    out = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    write(ROOT / name, buf.getvalue())


def table(header, rows):
    def line(row):
        assert len(row) == len(header)
        return '| ' + ' | '.join(map(str, row)) + ' |'
    return '\n'.join([line(header), line(['---'] * len(header)), *map(line, rows)])


def read_json(path):
    return json.loads(path.read_text())


def directory(group, step, cohort):
    return (ROOT / group / 'evaluations' if cohort == 'fixed' else ROOT / cohort / group) / str(step)


def curve_row(summary, milestone):
    s = summary['all_agents']
    row = dict(group=summary['group'], cohort=summary['cohort'], step=summary['step'], **milestone)
    row.update({k: v for k, v in s.items() if not isinstance(v, dict)})
    for tag, fields in (('long', 'long'), ('all_outside', 'outside'), ('target_all', 'target'),
                        ('target_outside', 'target_outside')):
        data = summary[tag]
        row.update({fields + '_n': data['n_vehicles'], fields + '_safe': data['n_safe_success'],
                    fields + '_safe_rate': data['safe_success_rate']})
    assert sum(row['n_' + key] for key in STATES) == row['n_vehicles']
    return row


def load_runs(cfg, partial):
    runs, stats = {}, {}
    for group in ('common', *GROUPS):
        log = ROOT / group / 'logs'
        path = log / 'complete.json'
        if not path.exists() and partial:
            continue
        counts = read_json(path)
        parent = counts['initial_counts']
        end = 100000 if group == 'common' else FINAL
        if (counts['route'], counts['gradient_updates'], counts['new_updates']) != (
                group, end, cfg['formal_new_updates'][group]):
            raise ValueError(f'Incomplete or mismatched training log {path}')
        if group != 'common' and parent['gradient_updates'] != 100000:
            raise ValueError(f'Missing common parent record in {path}')
        weights = ROOT / group / f'checkpoints/resume-{end:08d}.pt'
        if not weights.is_file():
            raise FileNotFoundError(weights)
        t = {k: counts[k] for k in ('gradient_updates', 'new_updates', 'train_seconds', 'eval_seconds',
                                   'checkpoint_seconds', 'wall_seconds', 'downtime_seconds')}
        for key in ('agent_transitions', 'training_agent_transitions', 'replay_committed_transitions',
                    'total_world_steps', 'training_world_steps'):
            t[key] = counts[key] - parent.get(key, 0)
            if group != 'common' and parent[key] != read_json(ROOT / 'common/logs/complete.json')[key]:
                raise ValueError(f'Inconsistent fork counter {group} {key}')
        t['full_checkpoint'] = str(weights.relative_to(ROOT))
        stats[group] = t
        milestones = {}
        for entry in (log / 'milestones.jsonl').read_text().splitlines():
            item = json.loads(entry)
            step = item['gradient_updates']
            if step in milestones:
                raise ValueError(f'Duplicate milestone {group}@{step}')
            milestones[step] = item
        for step in cfg['milestones']:
            if (group == 'common') != (step <= 100000):
                continue
            for cohort in FLEETS if step == FINAL else ('fixed',):
                directory_ = directory(group, step, cohort)
                summary = read_json(directory_ / 'default_actor.json')
                required = dict(experiment=cfg['experiment'], group=group, step=step, checkpoint_updates=step,
                                cohort=cohort, training_seed=1, mode='default_actor', evaluation_seed=cfg['eval_seed'])
                if any(summary[k] != v for k, v in required.items()):
                    raise ValueError(f'Unexpected evaluation identity {directory_}')
                if not (directory_ / 'default_actor_all_vehicles.csv').is_file():
                    raise FileNotFoundError(directory_)
                runs[group, step, cohort] = curve_row(summary, milestones[step])
    return runs, stats


def status(runs, stats):
    rows = []
    for name in ('common', *GROUPS):
        if name not in stats:
            rows.append([NAMES[name], '未完成', '—', '—', '—', '—', '—'])
            continue
        t = stats[name]
        step = t['gradient_updates']
        last = runs[name, step, 'fixed']
        rows.append([NAMES[name], f"已完成至 {step:,}", f"{t['new_updates']:,}",
                     f"{t['agent_transitions']:,}", f"{t['wall_seconds']/3600:.3f}",
                     f"{last['n_safe_success']}/{last['n_vehicles']}", f"`{t['full_checkpoint']}`"])
    progress = sum(t['new_updates'] for t in stats.values())
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')
    full = '全程已完成，详见 [研究报告](REPORT.md)。' if (ROOT / 'REPORT.md').exists() else '按组结算，进行中的更新未计入。'
    write(ROOT / 'STATUS.md', f"""# 机动车首轮筛选 · Seed 1

北京时间 {stamp}，已完成组累计正式更新 {progress:,} / 700,000。{full}

{table(('阶段', '状态', '新增更新', '新增车辆交互', '墙钟 h', '固定集无事故到达', '完整断点'), rows)}

公共前缀含 10K 随机热身。各分支从同一 100K 断点独立恢复，300K 行已包含 independent 和 fresh 两套复评。详见 [学习曲线](learning_curve.csv)。
""")


def parse_bool(text):
    return {'True': True, 'False': False, '1': True, '0': False}[text]


def population(group, cohort):
    rows = {}
    with (directory(group, FINAL, cohort) / 'default_actor_all_vehicles.csv').open() as f:
        for row in csv.DictReader(f):
            key = (row['scenario_id'], int(row['track_id']))
            if key in rows:
                raise ValueError(f'Duplicate vehicle {group} {cohort} {key}')
            p = [parse_bool(row[k]) for k in STATES]
            if sum(p) != 1 or p[2] and not parse_bool(row['timeout']):
                raise ValueError(f'Invalid first-life outcome {key}')
            rows[key] = (row, p.index(True))
    return rows


def scene_values(rows, keys, ids):
    """Pool all cars in each sampled scene. Numerators and denominators travel together."""
    totals = np.zeros((len(ids), len(METRICS) + 3))
    for key in keys:
        r, result = rows[key]
        long = float(r['start_goal_distance']) >= 100
        counts = [result == k for k in range(3)]
        totals[ids[key[0]]] += [*counts, parse_bool(r['collision']), parse_bool(r['offroad']),
                                long and result == 0, int(r['collision_events']) + int(r['offroad_events']),
                                float(r['average_speed']), parse_bool(r['long_stationary']),
                                1, long, float(r['distance_m']) / 1000]
    return totals


def metrics(t):
    denom = t[..., [-3, -3, -3, -3, -3, -2, -1, -3, -3]]
    values = t[..., :len(METRICS)]
    return np.divide(values, denom, out=np.full_like(values, np.nan), where=denom > 0)


def paired(cohort, runs, bootstrap):
    rows = {g: population(g, cohort) for g in GROUPS}
    keys = sorted(rows['B'])
    ids = {sid: i for i, sid in enumerate(sorted({k[0] for k in keys}))}
    assert len(ids) == 256
    for group in GROUPS:
        if sorted(rows[group]) != keys:
            raise ValueError(f'Unpaired IDs {cohort} {group} {sorted(set(rows[group]) ^ set(keys))}')
        for key in keys:
            for field in ('map_id', 'agent_slot', 'entity_index', 'start_goal_distance', 'reset_event',
                          'v0', 'is_target', 'starts_inside_goal_radius'):
                if rows[group][key][0][field] != rows['B'][key][0][field]:
                    raise ValueError(f'Unpaired vehicle frame {group} {cohort} {key} {field}')
    # Identical scene weights across all three models, with replacement.
    n, rng = len(ids), np.random.default_rng(bootstrap['seed'])
    reps = bootstrap['reps']
    samples = {g: np.empty((reps, len(METRICS)), dtype=float) for g in GROUPS}
    matrices = {g: scene_values(rows[g], keys, ids) for g in GROUPS}
    for begin in range(0, reps, 1000):
        w = rng.multinomial(n, np.full(n, 1/n), size=min(1000, reps-begin)).astype(float)
        for g in GROUPS:
            samples[g][begin:begin+len(w)] = metrics(w @ matrices[g])
    central = {g: metrics(t.sum(0)) for g, t in matrices.items()}
    for g in GROUPS:
        np.testing.assert_allclose(central[g], [runs[g, FINAL, cohort][m] for m in METRICS], atol=1e-10)
    differences, transitions, vehicles = [], [], []
    for newer, older in (('D', 'B'), ('Dplus', 'D')):
        label = NAMES[newer] + '−' + NAMES[older]
        table3 = np.zeros((3, 3), dtype=int)
        changes = samples[newer] - samples[older]
        for key in keys:
            prev, curr = rows[older][key][1], rows[newer][key][1]
            table3[prev, curr] += 1
            vehicles.append(dict(cohort=cohort, comparison=label, scenario_id=key[0], track_id=key[1],
                                 source=STATES[prev], destination=STATES[curr]))
        transitions.append(dict(cohort=cohort, comparison=label, n_vehicles=len(keys),
                                **{f'{b}_to_{a}': table3[i, j] for i, b in enumerate(STATES)
                                   for j, a in enumerate(STATES)}))
        for col, name in enumerate(METRICS):
            unit = 'pp' if name.endswith('_rate') else ('m/s' if name == 'average_speed' else 'events/km')
            scale = 100 if unit == 'pp' else 1
            valid = changes[np.isfinite(changes[:, col]), col]
            low, high = np.quantile(valid, [.025, .975]) * scale
            differences.append(dict(cohort=cohort, comparison=label, metric=name, units=unit,
                                    left=scale*central[newer][col], right=scale*central[older][col],
                                    difference=scale*(central[newer][col] - central[older][col]),
                                    ci_low=low, ci_high=high, n_scenarios=n, valid_draws=len(valid)))
    return differences, transitions, vehicles


def brier(cohort):
    folder = directory('Dplus', FINAL, cohort)
    data = read_json(folder / 'default_actor.json')['matched_brier']
    lookup = {(r['model'], r['depth']): r for r in data}
    assert len(lookup) == len(data) == 6 and (folder / 'matched_events.npz').is_file()
    assert len({(r['frames'], r['incident_count'], r['reached_count'], r['clean_goal_count']) for r in data}) == 1
    return [dict(cohort=cohort, **r) for r in data]


def five_nodes(runs):
    def average(group, metric):
        return np.mean([runs[group, t, 'fixed'][metric] for t in range(260000, 300001, 10000)])
    return {g: dict(group=g, **{m: average(g, m) for m in METRICS}) for g in GROUPS}


def display(row):
    return [f"{100*row[k]:.2f}%" if k.endswith('_rate') else f"{row[k]:.3f}" for k in METRICS]


def learning_plot(runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    for ax, metric, label, scale in zip(axes, ('ddr_v4_return', 'safe_success_rate'),
                                       ('Mean DDR-v4 return', 'Safe arrival (%)'), (1, 100)):
        for g in ('common', *GROUPS):
            data = [(s, row) for (group, s, c), row in runs.items()
                    if c == 'fixed' and (g == group or (group == 'common' and s == 100000))]
            data.sort()
            ax.plot([s/1000 for s, _ in data], [r[metric]*scale for _, r in data],
                    label='Shared' if g == 'common' else NAMES[g], c='0.35' if g == 'common' else None)
        ax.set(xlabel='Gradient updates (K)', ylabel=label)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(frameon=False)
    path = ROOT / 'learning_curve.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)


def screening(runs, means):
    """Follow the specified decision order. No weighted score or significance threshold."""
    by_cohort = {c: {g: runs[g, FINAL, c] for g in GROUPS} for c in FLEETS}
    fixed = by_cohort['fixed']
    best = max(fixed[g]['n_safe_success'] for g in GROUPS)
    tops = [g for g in GROUPS if fixed[g]['n_safe_success'] == best]
    if len(tops) != 1:
        opening = f"固定集最高无事故到达数为 {best}，{'、'.join(NAMES[g] for g in tops)} 并列。没有唯一赢家。"
    else:
        lead = tops[0]
        refs = [g for g in GROUPS if g != lead]
        gaps = []
        for group in refs:
            for k, label in [('n_incident', '事故'), ('n_dnf', '无事故超时')]:
                diff = fixed[lead][k] - fixed[group][k]
                if diff > 0:
                    gaps.append(f'较 {NAMES[group]} 多 {diff} 辆{label}')
        replications, comparators = [], []
        for c in FLEETS[1:]:
            values = by_cohort[c]
            gap = values[lead]['n_safe_success'] - max(values[g]['n_safe_success'] for g in refs)
            replications.append(gap)
            comparators.append(NAMES[max(refs, key=lambda g: values[g]['n_safe_success'])])
        opening = (f"固定集 300K 无事故到达最多的是 **Vehicle-{NAMES[lead]}**，"
                   f"{best}/{fixed[lead]['n_vehicles']} 辆，末五节点平均 {100*means[lead]['safe_success_rate']:.2f}%。"
                   f"在 independent 与 fresh 上，该组与各自最高的其他组（{comparators[0]}、{comparators[1]}）分别相差 "
                   f"{replications[0]:+d} 和 {replications[1]:+d} 辆。")
        if len(set(comparators)) == 1:
            opening = opening.replace(f"与各自最高的其他组（{comparators[0]}、{comparators[1]}）分别相差", f"与 {comparators[0]} 分别相差")
        if gaps:
            opening += '固定集存在代价，' + '，'.join(gaps) + '。按预定标准没有明确赢家。'
        elif min(replications) <= 0:
            opening += '固定集事故率和无事故超时率均未增加，复评未能同时保持无事故到达领先。暂不认定有明确赢家。'
        else:
            opening += f'固定集事故率和无事故超时率均未增加，两套复评无事故到达均领先。**本轮优先保留 Vehicle-{NAMES[lead]}。**'
    notes = []
    for g in tops:
        r = fixed[g]
        incident, timeout = r['n_incident'], r['n_dnf']
        if incident == timeout == 0:
            focus = '本组未观测到事故或超时，下一步应优先验证跨种子稳定性。'
        elif incident >= timeout:
            key = '碰撞' if r['n_collision'] >= r['n_offroad'] else '出界'
            focus = f'失败以事故为主，下一步优先核查首个{key}前的风险读出与实际动作响应。'
        else:
            focus = (f"无事故超时更多。{r['n_long_stationary']} 辆车有长停，"
                     f"{r['n_timeout_2_3m']} 辆超时车末端距目标 2–3 m。"
                     '下一步优先按首次长停位置与距终点距离拆解超时，区分交通阻塞和接近目标后的停滞。')
        notes.append(f"固定集 {NAMES[g]} 中有 {incident} 辆发生事故、{timeout} 辆无事故超时。"
                     f"碰撞涉及 {r['n_collision']} 辆，出界涉及 {r['n_offroad']} 辆。{focus}")
    return opening, '\n\n'.join(notes)


def distance_breakdown():
    counts, summary = [], []
    for cohort in FLEETS:
        vehicles = {g: population(g, cohort) for g in GROUPS}
        b, d = vehicles['B'], vehicles['D']
        keys = b.keys()
        assert all(v.keys() == keys for v in vehicles.values())
        by_dist = {}
        for group, rows in vehicles.items():
            for long in (False, True):
                selected = [(r, p) for r, p in rows.values() if (float(r['start_goal_distance']) >= 100) == long]
                rec = dict(cohort=cohort, group=group, start_distance_m='>=100' if long else '<100',
                           n=len(selected), **{name: sum(p == i for _, p in selected) for i, name in enumerate(STATES)},
                           **{name: sum(parse_bool(r[name]) for r, _ in selected) for name in ('collision','offroad')})
                counts.append(rec)
                by_dist[group, long] = rec
        changes = [by_dist['D', long]['safe_success'] - by_dist['B', long]['safe_success'] for long in (False, True)]
        off = {g: {k for k in keys if parse_bool(vehicles[g][k][0]['offroad'])} for g in ('B','D')}
        summary.append([cohort, *(f"{n:+d}" for n in (*changes, sum(changes))),
                        *(by_dist[g, True]['dnf'] for g in ('B','D')), len(off['D']-off['B']), len(off['B']-off['D'])])
    write_csv('distance_outcomes.csv', counts)
    return table(('场景','中短途安全到达 D−B','长途安全到达 D−B','合计','B 长途无事故超时','D 长途无事故超时','仅 D 出界','仅 B 出界'), summary)


def report(cfg, runs, stats, means, diffs, transitions, scores):
    opening, focus = screening(runs, means)
    interpretation = ROOT / 'interpretation.md'
    distance_table = distance_breakdown()
    if interpretation.exists():
        focus = interpretation.read_text().strip().replace('{distance_table}', distance_table)
    rows = []
    for g in GROUPS:
        rows.append([NAMES[g], '300K', *display(runs[g, FINAL, 'fixed'])])
        rows.append([NAMES[g], '末五均值', *display(means[g])])
    absolute = table(('组别', '更新', *LABELS), rows)
    check = []
    for c in FLEETS:
        for g in GROUPS:
            r = runs[g, FINAL, c]
            check.append([c, NAMES[g], f"{r['n_safe_success']}/{r['n_vehicles']}",
                          f"{r['long_safe']}/{r['long_n']}", f"{r['target_outside_safe']}/{r['target_outside_n']}",
                          *display(r), f"{r['distance_km']:.2f}", r['reentry_overlaps']])
    all_sets = table(('场景', '组别', '无事故到达数', '长途', '圈外指定车', *LABELS, '总 km', '回场重叠'), check)

    def interval(value):
        return f"{value['difference']:+.2f} [{value['ci_low']:+.2f}, {value['ci_high']:+.2f}]"
    pair_rows, detail = [], []
    for r in transitions:
        ref, c = r['comparison'], r['cohort']
        by_name = {x['metric']: x for x in diffs if (x['comparison'], x['cohort']) == (ref, c)}
        pair_rows.append([c, ref, *[interval(by_name[m]) for m in METRICS[:3]],
                          r['incident_to_safe_success'], r['incident_to_dnf'], r['safe_success_to_dnf'],
                          r['safe_success_to_incident'], r['dnf_to_incident'], r['dnf_to_safe_success']])
        detail.append([c, ref, *[interval(by_name[m]) for m in METRICS[3:]]])
    core = table(('场景', '差值', *LABELS[:3], '事故→成功', '事故→超时', '成功→超时',
                  '成功→事故', '超时→事故', '超时→成功'), pair_rows)
    rest = table(('场景', '差值', *LABELS[3:]), detail)
    comparisons = []
    for pair in ('D−B', 'D+−D'):
        fixed = {r['metric']: r for r in diffs if r['cohort'] == 'fixed' and r['comparison'] == pair}
        seen = [r['difference'] for r in diffs if r['metric'] == 'safe_success_rate' and r['comparison'] == pair]
        safe = fixed['safe_success_rate']
        if safe['ci_low'] <= 0 <= safe['ci_high']:
            note = '固定集区间覆盖零，无法确定差异方向，也不能据此判定等效。'
        else:
            note = '固定集区间未覆盖零，仍需独立训练种子验证。'
        comparisons.append(f"**{pair}** 的固定集无事故到达率差 {safe['difference']:+.2f} 个百分点，"
                           f"事故率差 {fixed['incident_rate']['difference']:+.2f} 个百分点，"
                           f"无事故超时率差 {fixed['dnf_rate']['difference']:+.2f} 个百分点。"
                           f"两套复评的无事故到达率差依次为 {seen[1]:+.2f}、{seen[2]:+.2f} 个百分点。{note}")
    scores_by_key = {(r['cohort'], r['model'], r['depth']): r for r in scores}
    events = []
    for c in FLEETS:
        for h in range(3):
            row = scores_by_key[c, 'Dplus', h]
            other = scores_by_key[c, 'D', h]
            cells = [c, h, f"{row['frames']}/{row['available_frames']}", row['incident_count'], row['reached_count']]
            for label in ('incident_brier', 'reached_brier', 'clean_goal_brier'):
                cells += [f"{other[label]:.6f}", f"{row[label]:.6f}", f"{row[label]-other[label]:+.6f}"]
            events.append(cells)
    calibration = table(('集合', '深度', '可比帧/全部', '事故帧', '到达帧', '事故 D', '事故 D+', '差',
                         '到达 D', '到达 D+', '差', '当帧干净到达 D', '当帧干净到达 D+', '差'), events)
    summary_brier = []
    for label, var in (('事故', 'incident_brier'), ('到达', 'reached_brier')):
        counts = [sum(scores_by_key[c, 'Dplus', h][var] < scores_by_key[c, 'D', h][var] for c in FLEETS)
                  for h in range(3)]
        summary_brier.append(f"{label} Brier 在深度 0、1、2 分别有 {counts[0]}、{counts[1]}、{counts[2]} 套场景降低。")

    def cost_line(t):
        return [f"{t[k]:,}" for k in ('new_updates', 'total_world_steps', 'agent_transitions',
                                       'training_agent_transitions', 'replay_committed_transitions')] + [
            f"{t[k]/3600:.3f}" for k in ('train_seconds', 'eval_seconds', 'checkpoint_seconds', 'wall_seconds')]
    total = {k: sum(t[k] for t in stats.values()) for k in stats['common'] if k != 'full_checkpoint'}
    times = [[NAMES[g], *cost_line(t), f"`{t['full_checkpoint']}`"] for g, t in stats.items()]
    times.append(['合计', *cost_line(total), '—'])
    runtime = table(('阶段', '新增更新', '场景步', '车辆步', '热身后车辆步', '首生入池转移', '训练 h',
                     '评估 h', '存盘 h', '墙钟 h', '完整断点'), times)
    extra = (ROOT / 'mechanism.md').read_text().strip()
    return f"""# 机动车全车共享策略首轮筛选 · Seed 1

{opening}

**训练与复评全部完成。** 公共前缀和三个独立分支合计 {total['new_updates']:,} 次正式更新，固定集 72 个模型节点，两套复评共 6 次。全程只用确定性默认 Actor 评估。单个训练种子仅用于筛选。

## 固定集驾驶表现

{absolute}

末五节点按 260K、270K、280K、290K、300K 等权平均。长途指初始目标距离 ≥100 m。长停指首生中速度连续 ≥3 秒低于 0.5 m/s。均速先在每辆车的首生动作帧上取平均，再对车辆等权平均。事故段统计连续同类型事故的起点，每公里分母是车队总行驶里程。

![固定集原始节点学习曲线](learning_curve.png)

## 性能瓶颈与下一步

{focus}

训练和评估共用已验收的隔离环境。原始日志中有 8 个连续有效帧存在明显位置跳变，按预定规则保留差分速度。首帧及缺帧后回场首帧的背景速度未知，置零并单列统计。详见[速度异常明细](../manifests/velocity_xy_exceptions.csv)。

## 全部 300K 节点

{all_sets}

每套 256 场景。所有比例针对受控机动车首生，包含目标圈内起步车辆。无事故到达、事故和无事故超时互斥，碰撞与出界可重叠。同帧事故与到达按事故计，重置时的事故单列，主指标从第一个真实动作开始。回场重叠统计首生期间与重入背景轨迹的重叠次数，保留原碰撞判定。详见[环境验收](../ACCEPTANCE.md)。

## 同场景、同车差值

{comparisons[0]}

{comparisons[1]}

{core}

{rest}

按场景 ID 与轨迹 ID 配对，差值为左组减右组，转移从右组到左组。成功与超时仅指无事故车辆。比例差用百分点，均速和每公里事故段均用原单位。括号内为 {cfg['bootstrap']['reps']:,} 次场景聚类配对 Bootstrap 的 95% 百分位区间，每次共同保留同场景全部车辆与三个模型，重算各分母。区间只反映场景抽样波动。[完整逐车转移](vehicle_changes.csv) · [九格计数](transitions.csv) · [差值与区间](paired.csv)。

## 联合事件头的同帧校准

{calibration}

{''.join(summary_brier)}差为 D+ 减 D，越低越好。同一套 D+ 300K 首生轨迹上，各模型分别编码。目标帧 t 只有在同车至少已有两个真实动作时才入选。深度 0 用真实观测编码，深度 1、2 从 t−1、t−2 的真实编码按记录动作递推。三者均输入同一条实际动作 a_t，预测其后继事件，保留合法末动作。事故取两个事故类别之和，到达取两个到达类别之和，当帧干净到达单取未伴随同期事故的到达类别。该表按帧计分，行驶时间长的车辆贡献更多帧。预测精度变化不能单独证明闭环收益。

## 对照与训练成本

公共起点为从零初始化、10K 随机热身和 B 训练至 100K 的完整断点。三个分支各自新增 200K 次更新。B、D 都保留完整三步收益梯度和显式风险项，D 打开风险经后继隐状态的跨步梯度。D+ 仅从第 100001 次起增加同车历史动作递推的事件监督，真实与可用预测深度分担权重。这里只检验从 100K 之后启用的效果。

冻结熵系数为 {cfg['entropy_coef']:.8g}，见[选取依据](configs/entropy.json)。沿用 16 并行场景、批量 256、三步展开、连续 Classic、90 步、1126 维输入、DDR-v4 Global、V10-I 和 154/2048 预算常数。[冻结训练配置](configs/experiment.json) · [父断点恢复验证](reports/parent_check.json)。

{runtime}

按阶段统计新增交互和耗时，公共前缀只计一次。场景步和车辆步含热身，首生入池转移按采集器实际提交计数。墙钟为训练任务进程内计时，含初始化、评估和存盘，排队及停机另计。三组过程日志、逐段时间与累计计数见各自 `logs/`。

{extra}

## 产物与复跑

- [学习曲线](learning_curve.csv) · [末五节点均值](last_five.csv) · [训练用量](training_cost.csv) · [同帧预测](brier.csv)。
- 固定集逐车文件位于 `<组>/evaluations/<步数>/default_actor_all_vehicles.csv`，复评位于 `<集合>/<组>/300000/default_actor_all_vehicles.csv`，D+ 同目录的 `matched_events.npz` 保存可比帧索引、事件、动作与预测。磁盘目录 Dplus 对应 D+。
- 断点见上表，另保留每组 `checkpoints/final.pt`。在原机使用下列命令恢复既有队列。已完成节点跳过。

```bash
cd {ROOT.parent}
./cpu.sh env.py && ./cpu.sh manifest.py && ./cpu.sh old_results.py &&
./cpu.sh pilot_01/pilot_test.py --cpu && ./cpu.sh acceptance.py &&
cd pilot_01 && ./launch.sh
```

仅重算统计和报告可在 `pilot_01/` 执行 `../cpu.sh telemetry.py && ../cpu.sh results.py`。
"""


def main(partial=False):
    cfg = read_json(ROOT / 'configs/experiment.json')
    runs, stats = load_runs(cfg, partial)
    if not runs:
        status(runs, stats)
        return
    write_csv('learning_curve.csv', [r for (_, _, c), r in runs.items() if c == 'fixed'])
    write_csv('training_cost.csv', [dict(group=g, **v) for g, v in stats.items()])
    status(runs, stats)
    if partial:
        return
    assert len(runs) == 78 and sum(t['new_updates'] for t in stats.values()) == 700000
    write_csv('reevaluation.csv', [r for (_, _, c), r in runs.items() if c != 'fixed'])
    means = five_nodes(runs)
    write_csv('last_five.csv', list(means.values()))
    differences, transitions, vehicles, predictions = [], [], [], []
    for c in FLEETS:
        d, t, v = paired(c, runs, cfg['bootstrap'])
        differences.extend(d)
        transitions.extend(t)
        vehicles.extend(v)
        predictions.extend(brier(c))
    write_csv('paired.csv', differences)
    write_csv('transitions.csv', transitions)
    write_csv('vehicle_changes.csv', vehicles)
    write_csv('brier.csv', predictions)
    learning_plot(runs)
    write(ROOT / 'REPORT.md', report(cfg, runs, stats, means, differences, transitions, predictions))
    status(runs, stats)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--partial', action='store_true', help='Status of completed groups only')
    main(cli.parse_args().partial)
