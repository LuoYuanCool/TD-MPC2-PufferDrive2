"""Read the nine earlier Actor cells and the 39 new ones. No simulation or model load."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import stats03 as prev
from stats03 import old, digest, table

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'tables'
SETS = tuple(old.SETS)
DRAWS = prev.DRAWS
BRANCHES = ('M25', 'A0')
STEPS = (340000, 345000, 350000)
HISTORY = {'T0A': ('T0', 310000), 'T1A': ('T1', 310000), 'R0': ('R0', 330000)}
RAW = ('M25_raw', 'A0_raw')
CANDIDATES = (*RAW, 'M25_ema', 'A0_ema')
EFFECTS = (RAW, ('M25_ema', 'M25_raw'), ('A0_ema', 'A0_raw'),
           *((name, 'R0') for name in CANDIDATES))
SUFFIXES = ('_340K', '_345K', '', '_avg')
LIMITS = dict(success=4138, incidents=268, first_off=91, long_success=834)
COUNTS = ('safe', 'incident', 'dnf', 'first_col', 'first_off', 'collision', 'offroad')


def draw_weights():
    rng = np.random.default_rng(DRAWS['seed'])
    return rng.multinomial(256, np.full(256, 1/256), size=DRAWS['draws']).astype(float)


def pairs(suffix):
    return [(a + suffix, b if b == 'R0' else b + suffix) for a, b in EFFECTS]


def compare_key(pair):
    return '-'.join(pair)


def cell(cohort, group, step, variant):
    path = ROOT / 'eval' / group / str(step) / cohort / variant / 'A_all'
    vehicles = path / 'vehicles.csv'
    manifest = ROOT.parent / 'manifests' / f'{cohort}.json'
    ckpt = ROOT / group / 'checkpoints' / f'step-{step:08d}.pt'
    data = json.loads((path/'summary.json').read_text())
    ident = data['identity']
    expected = dict(experiment='vehicle_v1/pilot_04_collection', checkpoint=str(ckpt),
                    group=group, cohort=cohort, step=step, seed=1, eval_seed=old.SEARCH['evaluation_seed'],
                    mode='A', scope='all', preference='default', route='Global', variant=variant,
                    planning=False, weight_hash=digest(ckpt), manifest_hash=digest(manifest))
    if variant == 'ema':
        shadow = ckpt.with_name(f'ema-{step:08d}.pt')
        expected.update(ema_checkpoint=str(shadow), ema_hash=digest(shadow), ema_count=step-330000)
    assert not data['planner'] and all(ident[k] == v for k,v in expected.items()), path
    assert all(data[k]==step for k in ('actor_updates','readout_updates','gradient_updates')), path
    assert str(ROOT/'eval04.py') in ident['code'] and str(ROOT/'ema04.py') in ident['code'], path
    assert all(digest(Path(p)) == v for p,v in ident['code'].items()), path
    assert data['checks']['vehicles.csv']==digest(vehicles), path

    # Identity, map, slot and all initial fields are also matched to the checked R0 manifest below.
    d = pd.read_csv(vehicles, dtype={'scenario_id':str}).set_index(old.KEY).sort_index()
    assert d.index.is_unique and (d[['w_progress','w_comfort','w_risk']]==1).all().all(), path
    assert (d.incident == (d.collision | d.offroad)).all(), path
    assert (d.incident == (d.first_incident_tick >= 0)).all(), path
    assert (d.safe_success == (d.success & ~d.incident)).all(), path
    assert (d.dnf == (d.timeout & ~d.incident)).all(), path
    d['safe'] = d.safe_success
    d['first_off'], d['first_col'] = d.first_event==2, d.first_event==1
    assert (d.first_off | d.first_col).equals(d.incident) and d.first_event.isin([0,1,2]).all(), path
    assert not ((d.first_off & ~d.offroad) | (d.first_col & ~d.collision)).any(), path
    assert (d[old.O].sum(axis=1)==1).all(), path
    d['out'] = d[old.O].idxmax(axis=1)
    d['long_stop'], d['speed'], d['km'] = d.long_stationary, d.average_speed, d.distance_m/1000
    d['segments'] = d.collision_events + d.offroad_events
    d['events_per_km'], d['return_ddr'] = d.segments, d.ddr_v4_return
    assert np.isfinite(d[old.METRICS]).all().all(), path
    counts = data['summaries']['all_agents']
    assert counts['n_vehicles']==len(d) and counts['n_scenes']==256, path
    for field in ('safe_success','incident','dnf','collision','offroad','long_stationary'):
        assert counts['n_'+field]==d[field].sum(), (path,field)
    expected.update(summary=str(path/'summary.json'), vehicles=str(vehicles), vehicles_hash=digest(vehicles),
                    summary_hash=digest(path/'summary.json'), n=len(d), seconds=data['seconds'], historical=False)
    return d, expected


def load(baseline=False):
    records, index = {}, []
    for cohort in SETS:
        rows = records[cohort] = {}
        for label, (group, step) in HISTORY.items():
            d, meta = prev.cell(cohort, group, step)
            rows[label] = d
            index.append(dict(label=label, variant='raw', historical=True,
                              seconds=json.loads(Path(meta['summary']).read_text())['seconds'], **meta))
        if not baseline:
            inputs = [('A0_raw_330K', 'A0', 330000, 'raw')]
            for step,suffix in zip(STEPS, SUFFIXES):
                for name in CANDIDATES:
                    group, variant = name.split('_')
                    inputs.append((name+suffix, group, step, variant))
            for label, group, step, variant in inputs:
                d, meta = cell(cohort, group, step, variant)
                rows[label] = d
                index.append(dict(label=label, **meta))
        for d in rows.values():
            pd.testing.assert_frame_equal(rows['R0'][old.CHECK], d[old.CHECK], check_exact=True)
    pooled = records['pooled'] = {}
    for name in records['fixed']:
        pooled[name] = pd.concat({c: records[c][name] for c in SETS}, names=['cohort'])
    a = pooled['R0']
    long = a.start_goal_distance >= 100
    assert (len(a), a.safe.sum(), a.incident.sum(), a.dnf.sum(), a.first_off.sum(),
            long.sum(), a[long].safe.sum()) == (4511, 4138, 268, 105, 91, 878, 834)
    index = pd.DataFrame(index)
    assert len(index)==(9 if baseline else 48)
    if not baseline:
        assert index[~index.historical].variant.value_counts().to_dict()==dict(raw=21, ema=18)
    return records, index


def mean_cell(values):
    # Average ratios AFTER each resampling. The total km can vary by actor and step.
    return tuple(None if col[0] is None else np.mean(col,axis=0) for col in zip(*values))


def scene_totals(values, scene, count):
    data = np.zeros((count,values.shape[1]))
    np.add.at(data, scene, values)
    return data


def stability(rows, estimates, group, mask, key):
    labels = [group+s for s in SUFFIXES[:3]]
    flags = [rows[l].safe.to_numpy()[mask] for l in labels]
    f1, f2 = flags[0]!=flags[1], flags[1]!=flags[2]
    rates = [estimates[l][0][0] for l in labels]
    return dict(**key, label=group, safe_340=rates[0], safe_345=rates[1], safe_350=rates[2],
                range_pp=float(np.ptp(rates)), flip_340_345_n=int(f1.sum()), flip_345_350_n=int(f2.sum()),
                flip_340_345_pct=100*f1.mean(), flip_345_350_pct=100*f2.mean(),
                flip_mean_pct=50*(f1.mean()+f2.mean()), flip_any_pct=100*(f1|f2).mean())


def analyze(records):
    weights = draw_weights()
    metrics, transitions, paired, stability_rows, vehicles, changes = [], [], [], [], [], []
    observed = [('T1A','T0A'), ('R0','A0_raw_330K')] + [p for s in SUFFIXES[:3] for p in pairs(s)]
    averages = pairs('_avg')
    for cohort, rows in records.items():
        pooled = cohort=='pooled'
        if not pooled:
            v,t = prev.vehicle_tables(cohort, rows, observed)
            vehicles.extend(v)
            changes.extend(t)
        w = None if pooled else weights
        a = rows['R0']
        levels = ['cohort','scenario_id'] if pooled else 'scenario_id'
        scene = a.groupby(level=levels, sort=True).ngroup().to_numpy()
        nscenes = int(scene.max()+1)
        assert nscenes == (768 if pooled else 256)
        masks = dict(all=np.ones(len(a),bool), long=a.start_goal_distance>=100, short=a.start_goal_distance<100)
        for population, mask in masks.items():
            mask = np.asarray(mask)
            key = dict(cohort=cohort, population=population, n=int(mask.sum()))
            base = {k: prev.estimate(d,mask,scene,w) for k,d in rows.items()}
            for name in CANDIDATES:
                base[name+'_avg'] = mean_cell([base[name+s] for s in SUFFIXES[:3]])
                stability_rows.append(stability(rows, base, name, mask, key))
            for label, (point,_,counts) in base.items():
                metrics.append(dict(**key, label=label, **dict(zip(old.METRICS, point)),
                                    **{k+'_n':v for k,v in zip(old.METRICS,counts)}))

            frames = {k:d.loc[mask] for k,d in rows.items()}
            moves, grouped = {}, {}
            for effect in observed:
                new,ref = effect
                x,y = frames[ref],frames[new]
                moves[effect] = prev.transitions(x,y)
                actions = np.c_[~x.safe & y.safe, x.safe & ~y.safe]
                grouped[effect] = scene_totals(actions, scene[mask], nscenes)
            for i, effect in enumerate(averages):
                nodes = [pairs(s)[i] for s in SUFFIXES[:3]]
                moves[effect] = pd.DataFrame([moves[p] for p in nodes]).mean().to_dict()
                grouped[effect] = np.mean([grouped[p] for p in nodes],axis=0)
            for effect in observed + averages:
                new,ref = effect
                point = base[new][0]-base[ref][0]
                net = base[new][2]-base[ref][2]
                low = high = np.full(len(old.METRICS), np.nan)
                counts_ci = np.full((2,2),np.nan)
                if w is not None:
                    low,high = np.nanpercentile(base[new][1]-base[ref][1],[2.5,97.5],axis=0)
                    counts_ci = np.percentile(w @ grouped[effect], [2.5,97.5], axis=0)
                move = moves[effect]
                assert np.isclose(move['rescued']-move['lost'],net[0])
                units = dict(**key, label=compare_key(effect), new=new, ref=ref)
                transitions.append(dict(**units,**move, rescued_low=counts_ci[0,0],rescued_high=counts_ci[1,0],
                                        lost_low=counts_ci[0,1],lost_high=counts_ci[1,1]))
                for j,m in enumerate(old.METRICS):
                    paired.append(dict(**units, metric=m, unit=old.UNITS[j], difference=point[j],
                                       net=net[j] if j<len(net) else '', low=low[j], high=high[j]))
    return dict(metrics=pd.DataFrame(metrics),paired=pd.DataFrame(paired),transitions=pd.DataFrame(transitions),
                stability=pd.DataFrame(stability_rows),vehicles=pd.concat(vehicles,ignore_index=True),
                vehicle_transitions=pd.concat(changes,ignore_index=True))


def select(data):
    frame = data['metrics'].set_index(['cohort','population','label'])
    idx = data['evaluation_index']
    def count(name,field='safe_n',pop='all'):
        return int(frame.loc[('pooled',pop,name),field])
    checks = {}
    for name in CANDIDATES:
        checks[name] = dict(success=count(name)>LIMITS['success'], incidents=count(name,'incident_n')<=LIMITS['incidents'],
                            first_off=count(name,'first_off_n')<=LIMITS['first_off'],
                            long_success=count(name,pop='long')>=LIMITS['long_success'])
    eligible = [k for k in CANDIDATES if all(checks[k].values())]
    def pick(choices):
        return max(choices, key=lambda k:(count(k),k.startswith('A0_'),k.endswith('_raw')), default='R0')
    raw = pick([k for k in RAW if k in eligible])
    winner = pick(eligible)
    highest = pick(CANDIDATES)
    leaders = [k for k in CANDIDATES if count(k)==count(highest)]
    chosen = idx[idx.label==winner]
    assert len(chosen)==3
    group,step,variant,ckpt = (chosen[k].unique().item() for k in ('group','step','variant','checkpoint'))
    ema = chosen.ema_checkpoint.unique().item() if variant=='ema' else None
    resume = Path(ckpt).with_name(f'resume-{step:08d}.pt')
    assert resume.is_file(), resume

    def net(c,p):
        return round(float(frame.loc[(c,'all',p[0]),'safe_n']-frame.loc[(c,'all',p[1]),'safe_n']),8)
    flags = {}
    for i,pair in enumerate(EFFECTS):
        by_set = {}
        avg_pair = pairs('_avg')[i]
        for c in (*SETS,'pooled'):
            final, avg = net(c,pair), net(c,avg_pair)
            by_set[c] = dict(endpoint=final, mean=avg, opposite=final*avg<0)
        improved = [c for c in SETS if by_set[c]['endpoint']>0]
        flags[compare_key(pair)] = dict(opposite=by_set['pooled']['opposite'], improved_sets=improved,
                                        by_set=by_set, only_one_improved=len(improved)==1)
    return dict(recommended=winner,raw_recommended=raw,group=group,step=step,variant=variant,checkpoint=ckpt,
                ema_checkpoint=ema,resume=str(resume),highest=highest,highest_ties=leaders,checks=checks,
                eligible=eligible,limits=LIMITS,stage_goal=4151,flags=flags,bootstrap=DRAWS,
                primary_collection='M25_raw-A0_raw',primary_ema='M25_ema-M25_raw',endpoint=350000)


def report(data, decision):
    metrics = data['metrics'].set_index(['cohort','population','label'])
    intervals = data['paired'].set_index(['cohort','population','label','metric'])
    flow = data['transitions'].set_index(['cohort','population','label'])
    swings = data['stability'].set_index(['cohort','population','label'])
    cohorts = ('pooled',*SETS)
    def name(c):
        return '三套合计' if c=='pooled' else c
    def title(label):
        return label.replace('_raw','-raw').replace('_ema','-EMA').replace('_avg',' 末三均值').replace('_',' ')
    def count(x):
        return f'{x:,.0f}' if float(x).is_integer() else f'{x:,.2f}'
    def change(x):
        return f'{x:+,.0f}' if float(x).is_integer() else f'{x:+,.2f}'
    def score(c,k):
        a = metrics.loc[c,'all',k]
        long,short = [metrics.loc[c,p,k] for p in ('long','short')]
        def safe(v):
            return f'{count(v.safe_n)}/{int(v.n):,}'
        return [name(c),title(k), f'{safe(a)} ({a.safe:.2f}%)', *[count(a[j+'_n']) for j in COUNTS[1:]],
                f'{a.speed:.2f}', safe(long),safe(short)]
    def interval(c, pair, field='safe',pop='all'):
        p = intervals.loc[(c,pop,compare_key(pair),field)]
        ci = '' if c=='pooled' else f' [{p.low:+.2f}, {p.high:+.2f}]'
        return f'{p.difference:+.2f}{ci}'
    def delta(c, pair, tag):
        k = compare_key(pair)
        t = flow.loc[c,'all',k]
        def net(pop):
            return change(float(intervals.loc[(c,pop,k,'safe'),'net']))
        return [name(c),tag,interval(c,pair),net('all'),count(t.rescued),count(t.lost),net('long'),net('short')]
    def net_row(pair):
        ref = metrics.loc['pooled','all',pair[1]]
        a = metrics.loc['pooled','all',pair[0]]-ref
        t = flow.loc['pooled','all',compare_key(pair)]
        return [title(pair[0])+' − '+title(pair[1]), *[change(a[j+'_n']) for j in COUNTS],
                f'{a.speed:+.2f}', count(t.rescued), count(t.lost)]
    def safety(c, pair, tag):
        return [name(c),tag,*[interval(c,pair,v) for v in COUNTS[1:]],interval(c,pair,'speed')]
    def exceptions(pair):
        info = decision['flags'][compare_key(pair)]
        labels = [name(c) for c, v in info['by_set'].items() if v['opposite']]
        remarks = []
        if labels:
            remarks.append('350K 与末三均值方向相反的有'+'、'.join(labels))
        if info['only_one_improved']:
            remarks.append(f"仅 {info['improved_sets'][0]} 在 350K 有改善")
        return (' − '.join(title(x) for x in pair)+'，'+'。'.join(remarks)+'。') if remarks else ''
    def stable(c,k):
        r = swings.loc[(c,'all',k)]
        return [name(c), title(k), *(f'{v:.2f}%' for v in (r.safe_340,r.safe_345,r.safe_350)),
                f'{r.range_pp:.2f}',f'{r.flip_340_345_n:.0f}/{r.n:.0f} ({r.flip_340_345_pct:.2f}%)',
                f'{r.flip_345_350_n:.0f}/{r.n:.0f} ({r.flip_345_350_pct:.2f}%)',f'{r.flip_mean_pct:.2f}%']

    score_head = ['样本','策略','无事故到达','事故','无事故超时','首碰撞','首出界','任意碰撞','任意出界','均速 m/s','长途成功','中短途成功']
    delta_head = ['样本','对照','成功率差 [95% CI]','净增','救回','损失','长途净增','中短途净增']
    effects = [*EFFECTS]
    checks = decision['checks']
    reason = dict(success='成功未超过 4,138',incidents='事故超过 268',
                  first_off='首出界超过 91',long_success='长途成功低于 834')
    def criterion(k):
        return '、'.join(reason[v] for v,ok in checks[k].items() if not ok) or '符合'
    best = '、'.join(title(k) for k in decision['highest_ties'])
    text = ['# 第四轮纯 Actor 闭环与配对结果',
            '仅评价默认偏好、确定性均值动作和首生机动车。全车关闭规划。T1A、T0A 为两条路线在 310K 的历史结果，'
            'R0 为 M25 路线在 330K 的已有结果。每套场景通过场景 ID、车辆 ID 及初始状态逐车对齐。'
            '无事故到达、事故和无事故超时互斥，同帧到达和事故计事故。首次事故按首碰撞或首出界计，'
            '任意碰撞和任意出界可以同时发生。长途起点距目标至少 100 m。',
            '每套 256 个场景各重采样 20,000 次。场景内车辆整组保留，同一模型及其他模型、节点、分层共用同一张抽样表。'
            '率差单位为百分点，置信区间取配对差的 2.5% 和 97.5% 分位数。三套合计按车等权，只做描述。'
            '救回是从事故或无事故超时转为成功，损失为反向变化。'
            '所有均值取 340K、345K、350K 等权平均，区间在每次配对抽样中先平均节点差。均值中的车辆数可为小数。',
            '## 采集方式对照',
            '主比较为 350K M25-raw 减 A0-raw。两组各自从 D 300K 累积 50K 更新，比较混合采集和随机 Actor 采集的完整历史。'
            '本设计无法单独识别 330K 后开关规划采集的效果。310K、330K 和末三均值供参考。',
            table(delta_head,[delta(c,p,t) for c in cohorts for p,t in [
                (('T1A','T0A'),'310K'),(('R0','A0_raw_330K'),'330K'),*( (pairs(s)[0],t) for s,t in zip(
                    SUFFIXES,('340K','345K','350K','末三均值')) )]]),
            f"仅在 350K 两份 raw 权重中按相对 R0 的预定条件筛选，默认策略为 **{title(decision['raw_recommended'])}**。"
            '直接比较两条训练路径的优劣仍看上表差值。',
            '## 同分支 EMA 减 raw',
            '主要比较为 M25 在 350K 的推理权重差异，A0 提供补充。'
            'EMA 只用于推理，因此两种权重在每个比较中共享同一条训练轨迹。',
            table(delta_head,[delta(c, pairs(s)[i], g+' '+tag)
                for i,g in enumerate(BRANCHES,1) for c in cohorts
                for s,tag in zip(SUFFIXES,('340K','345K','350K','末三均值'))]),
            table(['样本','策略','340K','345K','350K','极差 pp','340→345K 翻转','345→350K 翻转','相邻均值'],
                  [stable(c,k) for c in cohorts for k in CANDIDATES]),
            '翻转比例为相邻节点间无事故到达状态发生变化的车辆数除以该样本中的车辆总数。'
            '三点极差与翻转只刻画这一段的输出变化，不能据此判定训练过程更稳定。']
    for group in BRANCHES:
        r,e = [swings.loc[('pooled','all',group+'_'+v)] for v in ('raw','ema')]
        delta_end = e.safe_350-r.safe_350
        delta_span = e.range_pp-r.range_pp
        delta_flip = e.flip_mean_pct-r.flip_mean_pct
        note = ''
        if (delta_span<0 or delta_flip<0) and delta_end<=0:
            note = '部分波动指标下降，但 350K 合计成功数没有提高。'
        text.append(f'{group} 合计，EMA 使成功率极差变化 {delta_span:+.2f} 个百分点，'
                    f'相邻翻转率均值变化 {delta_flip:+.2f} 个百分点，350K 成功率变化 {delta_end:+.2f} 个百分点。{note}')

    text.extend(['## 350K 终点与 R0 部署筛选',
            table(score_head,[score(c,k) for c in cohorts for k in ('R0',*CANDIDATES)]),
            table(delta_head,[delta(c,p,title(p[0])+' − R0') for c in cohorts for p in EFFECTS[3:]]),
            table(['合计差值','无事故到达','事故','无事故超时','首碰撞','首出界','任意碰撞','任意出界','均速 m/s','救回','损失'],
                  [net_row(p) for p in effects]),
            f"350K 成功数最高的候选为 **{best}**。只有达到下列预定条件的候选才替代 R0。"
            '无事故到达超过 4,138、事故不超过 268、首出界不超过 91、长途成功至少 834。'
            '合格候选按成功数排序，同分优先 A0，再优先 raw。4,151 辆是 92% 阶段目标。',
            table(['候选','成功数','距 4,151 辆','事故变化','首出界变化','长途成功变化','筛选结果'],[
                [title(k),count(metrics.loc[('pooled','all',k),'safe_n']),
                change(metrics.loc[('pooled','all',k),'safe_n']-4151),
                change(metrics.loc[('pooled','all',k),'incident_n']-268),
                change(metrics.loc[('pooled','all',k),'first_off_n']-91),
                change(metrics.loc[('pooled','long',k),'safe_n']-834),criterion(k)] for k in CANDIDATES]),
            f"按四份 350K 推理权重筛选，推荐 **{title(decision['recommended'])}**。"
            '仅有 Seed 1，三套场景均参加过历史评估，这次选择也使用了这三套场景。'
            '结论仅限本次训练与场景，泛化需另用未参加选择的场景检验。',
            '## 方向不一致检查',
            '\n\n'.join(filter(None,map(exceptions,effects))) or
            '各对照均未出现 350K 结果与末三节点平均差符号相反，或仅一套场景在 350K 提高成功数的情况。',
            '## 350K 安全性与通行的配对区间',
            table(['样本','对照','事故','无事故超时','首碰撞','首出界','任意碰撞','任意出界','均速 m/s'],
                  [safety(c,p,' − '.join(title(k) for k in p)) for c in SETS for p in effects]),
            '各节点均速为逐车平均速度的车辆等权均值。全部比例差及分层配对区间见下表文件。'
            '三套合计不设推断区间。车辆转移及其救回、损失计数区间见转移表。',
            ' · '.join(f'[{title}](../tables/{name}.csv)' for title,name in [
                ('评估索引','evaluation_index'),('逐车结局','vehicles'),('逐车变化','vehicle_transitions'),
                ('各层指标','metrics'),('配对差和区间','paired'),('转移表','transitions'),('翻转率和极差','stability')])
            +' · [筛选结果](../tables/selection.json)'])
    return '\n\n'.join(text)+'\n'


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--baseline',action='store_true',help='Only check the nine historical cells, without writing.')
    args = cli.parse_args()
    records, index = load(args.baseline)
    if args.baseline:
        for cohort, rows in records.items():
            print(cohort, {k: (int(v.safe.sum()), int(v.incident.sum()), int(v.dnf.sum())) for k,v in rows.items()})
        return
    data = analyze(records)
    data['evaluation_index'] = index
    decision = select(data)
    md = report(data, decision)
    OUT.mkdir(exist_ok=True)
    (ROOT/'reports').mkdir(exist_ok=True)
    output = [(OUT/f'{k}.csv', v.to_csv(index=False)) for k,v in data.items()]
    output += [(OUT/'selection.json',json.dumps(decision,ensure_ascii=False,allow_nan=False,indent=2)+'\n'),
               (ROOT/'reports/driving.md',md)]
    for path, text in output:
        temp = path.with_suffix(f'.{os.getpid()}.tmp')
        temp.write_text(text,encoding='utf-8')
        temp.replace(path)
        print(path)
    print('Selected',decision['recommended'],'highest',decision['highest'])


if __name__=='__main__':
    main()
