"""Read only completed raw training logs and the 39 new Actor evaluation summaries."""
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P2, P3 = ROOT.parent / 'pilot_02_mppi', ROOT.parent / 'pilot_03_actor'
PATHS = {
    'M25': ((P2/'T1', 300000, 310000), (P3/'R0', 310000, 330000), (ROOT/'M25', 330000, 350000)),
    'A0': ((P2/'T0', 300000, 310000), (ROOT/'A0', 310000, 350000))
}
WIDTH, H, HALF, EPS = 16, 3, 128, 1e-5
POOLS = ('global', 'recent')


def read(logs, key):
    with (logs / (key + '.jsonl')).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def frac(a, b):
    return a/b if b else None


def add(rows):
    assert rows and all(row.keys() == rows[0].keys() for row in rows)
    return {k: sum(r[k] for r in rows) for k in rows[0]}


def sample_counts(logs, start, end):
    # train_marks.StampRing records all three outgoing transitions and a histogram
    # of replaced actions per sampled window. Never infer sample shares from resets.
    fields = ('new', 'selected', 'clean', 'called', 'valid', 'changed', 'nonzero')
    total = {p: dict.fromkeys((*fields, 'hist0', 'hist1', 'hist2', 'hist3'), 0) for p in POOLS}
    steps = []
    for row in read(logs, 'samples'):
        steps.append(row['first_update'])
        for pool in POOLS:
            batch = row[pool]
            assert len(batch['hist']) == WIDTH
            for i, hist in enumerate(batch['hist']):
                assert len(hist) == H+1 and sum(hist) == HALF
                assert sum(j*n for j, n in enumerate(hist)) == batch['changed'][i]
                for j, n in enumerate(hist):
                    total[pool][f'hist{j}'] += n
            for key in fields:
                assert len(batch[key]) == WIDTH
                total[pool][key] += sum(batch[key])
    assert steps == list(range(start+1, end+1, WIDTH))
    return total


def summarize_sampling(totals, updates):
    pools = {p: add([a[p] for a in totals]) for p in POOLS}
    pools['combined'] = add(list(pools.values()))
    result = {}
    for pool, counts in pools.items():
        hist = [counts.pop(f'hist{i}') for i in range(H+1)]
        windows = sum(hist)
        assert windows == updates * HALF * (2 if pool == 'combined' else 1)
        n = windows * H
        result[pool] = dict(windows=windows, transitions=n, replaced_steps_histogram=hist,
                            any_replaced_fraction=(windows-hist[0])/windows, **counts,
                            **{k+'_fraction': v/n for k,v in counts.items()})
    return result


def rates(logs, start, end):
    records = list(read(logs, 'optimizer'))
    assert records[0]['step'] == start and records[-1]['step'] == end
    groups = {k:v['lr'] for k,v in records[0]['groups'].items()}
    for row in records:
        assert groups == {k:v['lr'] for k,v in row['groups'].items()}
    main, = set(v for k,v in groups.items() if k.startswith('model.') and k!='model.0')
    return dict(encoder=groups['model.0'], main=main, actor=groups['actor.0'], readout=groups['readout.0'])


def segment(folder, start, end, mixed):
    logs = folder/'logs'
    done = json.loads((logs/'complete.json').read_text())
    initial = done['initial_counts']
    assert done['group'] == folder.name
    assert initial['gradient_updates'] == initial['readout_updates'] == start
    assert initial['vector_steps'] * WIDTH == initial['total_world_steps'] == start+10000
    assert done['gradient_updates'] == done['readout_updates'] == done['pid_totals']['n'] == end
    assert done['final_metrics']['actor_update_count'] == end
    assert done['vector_steps'] * WIDTH == done['total_world_steps'] == end+10000
    assert done['new_updates'] == done['new_world_steps'] == end-start
    c = dict.fromkeys(('new_scenes','selected','first_life_steps','eligible','planning_batches',
                       'calls','accepted','valid','nonzero','changed'), 0)
    collection_steps = []
    planner_seconds, agent_steps = 0., 0
    for row in read(logs, 'collection'):
        collection_steps.append(row['first_update'])
        agent_steps += row['all']['n']
        c['new_scenes'] += len(row['resets'])
        c['selected'] += sum(s['selected'] for s in row['resets'])
        c['first_life_steps'] += row['first']['n']
        c['eligible'] += row['eligible']
        planner_seconds += row['planning_seconds']
        if row['calls'] is not None:
            plan = row['calls']
            c['planning_batches'] += 1
            c['calls'] += len(plan['delta'])
            c['valid'] += sum(plan['valid'])
            c['accepted'] += sum(plan['accept'])
            c['changed'] += sum(delta > EPS for delta in plan['delta'])
            c['nonzero'] += sum(delta > 0 for delta in plan['delta'])
            assert len(plan['delta']) == row['primary']['called']
            assert sum(delta > EPS for delta in plan['delta']) == row['primary']['changed']
        else:
            assert row['primary']['called'] == row['primary']['changed'] == 0
    assert collection_steps == list(range(start+1, end+1, WIDTH))
    assert c['calls'] == (c['eligible'] if mixed else 0)
    assert math.isclose(planner_seconds, done['planning_seconds'])
    assert agent_steps == done['new_agent_transitions'] == done['agent_transitions']-initial['agent_transitions']
    # Committed complete first lives may have started before the segment. Count
    # all of their frames as Replay writes but not as new agent interactions.
    writes = sum(row['safety']['n'] for row in read(logs, 'committed'))
    assert writes == done['new_replay_transitions'] == (
        done['replay_committed_transitions']-initial['replay_committed_transitions'])
    counts = {k:done[k] for k in ('new_updates','new_world_steps','new_agent_transitions','new_replay_transitions')}
    counts.update(new_vector_steps=len(collection_steps),
                  completed_first_lives=done['pid']['vehicles']-initial['pid_readings']['vehicles'])
    timing = {k:done[k] for k in ('train_seconds','planning_seconds','readout_seconds','checkpoint_seconds',
                                  'wall_seconds','downtime_seconds','eval_seconds')}
    current = folder.parent == ROOT
    timing.update({k:done[k] if current else 0. for k in ('ema_seconds','ema_io_seconds')})
    ema_count = done['ema_count'] if current else 0
    assert ema_count == max(0, end-330000)
    samples = sample_counts(logs, start, end)
    if not mixed:
        assert all(s['called'] == s['changed'] == 0 for s in samples.values())
    return dict(group=folder.name, start=start, end=end, log_dir=str(logs), counts=counts,
                collection=c, sample_counts=samples, timing=timing, ema_count=ema_count,
                learning_rates=rates(logs,start,end))


def aggregate(segments):
    counts, collection, timing = [add([part[k] for part in segments]) for k in ('counts','collection','timing')]
    assert all(a['end']==b['start'] for a,b in zip(segments, segments[1:]))
    assert all(part['learning_rates']==segments[0]['learning_rates'] for part in segments)
    collection.update(selected_fraction=frac(collection['selected'],collection['new_scenes']),
                      changed_fraction=frac(collection['changed'],collection['calls']),
                      changed_first_fraction=frac(collection['changed'],collection['first_life_steps']))
    sampling = summarize_sampling([s['sample_counts'] for s in segments], counts['new_updates'])
    return dict(start=segments[0]['start'], end=segments[-1]['end'], counts=counts, collection=collection,
                sampling=sampling, learning_rates=segments[0]['learning_rates'], timing=timing,
                ema_count=sum(s['ema_count'] for s in segments))


def evaluations(group):
    rows = []
    for step in (330000,340000,345000,350000):
        if step==330000 and group=='M25':
            continue
        for cohort in ('fixed','independent','fresh'):
            for variant in (('raw',) if step==330000 else ('raw','ema')):
                path = ROOT/'eval'/group/str(step)/cohort/variant/'A_all/summary.json'
                summary = json.loads(path.read_text())
                ident = summary['identity']
                assert (ident['step'],ident['group'],ident['cohort'],ident['variant'])==(step,group,cohort,variant)
                rows.append(dict(step=step,cohort=cohort,variant=variant,seconds=summary['seconds']))
    result = {'cells': rows, 'total_seconds': sum(r['seconds'] for r in rows)}
    for variant in ('raw','ema'):
        selected = [r for r in rows if r['variant']==variant]
        result[variant+'_seconds'] = sum(r['seconds'] for r in selected)
        result[variant+'_cells'] = len(selected)
    return result


def analyze(group):
    segments = [segment(folder,a,b,group=='M25') for folder,a,b in PATHS[group]]
    return dict(current=aggregate(segments[-1:]), cumulative=aggregate(segments),
                segments=segments,evaluation=evaluations(group))


def report(data):
    lines = ['# 第四轮采集与训练成本', '',
        'M25 沿 T1、R0 继续混合采集，A0 沿 T0 继续随机 Actor 采集。累计从共同的 D 300K 后算起，'
        '本轮从各自导入节点算起。两种范围互相包含，不能相加。', '',
        '|路径|区间|更新 / 场景步|向量步|全部车辆步|首生车辆步|完成首生数|Replay 写入转移|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    parts = [(f"{g} {'累计' if kind=='cumulative' else '本轮'}",r[kind])
             for g,r in data.items() for kind in ('current','cumulative')]
    for name,row in parts:
        n = row['counts']
        lines.append(f"|{name}|{row['start']//1000}K–{row['end']//1000}K|"
                     f"{n['new_updates']:,} / {n['new_world_steps']:,}|{n['new_vector_steps']:,}|"
                     f"{n['new_agent_transitions']:,}|{row['collection']['first_life_steps']:,}|"
                     f"{n['completed_first_lives']:,}|{n['new_replay_transitions']:,}|")
    lines.extend(['', '交互按实际执行时刻计，写入按完整首生结束时刻计，包含跨起点轨迹的历史部分。'
        '新回合抽签按场景重置计，规划调用按实际车帧计。A0 仅保留抽签标记。'
        '实际替换要求归一化动作两维最大绝对差超过 1e−5。', '',
        '|路径|抽中 / 新回合|合格车帧|规划批次|调用车帧|接受|实际替换|替换 / 首生车辆步|',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for name,row in parts:
        c = row['collection']
        lines.append(f"|{name}|{c['selected']} / {c['new_scenes']} ({c['selected_fraction']:.2%})|"
                     f"{c['eligible']:,}|{c['planning_batches']:,}|{c['calls']:,}|{c['accepted']:,}|"
                     f"{c['changed']:,}|{c['changed_first_fraction']:.2%}|")
    lines.extend(['','## 训练样本中的实际替换', '',
        '每次更新抽取全池和近期各 128 个三步窗口。按实际抽样次数统计，允许跨池重叠。'
        '窗口比例指至少含一次替换的窗口数除以窗口总数。转移比例按窗口内全部三步计。'
        '采样可能命中此前阶段的替换转移，旧标记边界仍为 310,000 世界步。','',
        '|路径|池|窗口数|含替换窗口|调用转移占比|替换转移占比|',
        '|---|---|---:|---:|---:|---:|'])
    for name,row in parts:
        for pool,title in (('global','全池'),('recent','近期'),('combined','合并')):
            s = row['sampling'][pool]
            lines.append(f"|{name}|{title}|{s['windows']:,}|{s['any_replaced_fraction']:.3%}|"
                         f"{s['called_fraction']:.3%}|{s['changed_fraction']:.3%}|")
    lines.extend(['','## 实际学习率','',
        '|路径|编码器|主模型其余组|Actor|读出|','|---|---:|---:|---:|---:|'])
    for g,r in data.items():
        lr = r['current']['learning_rates']
        lines.append(f"|{g}|{lr['encoder']:g}|{lr['main']:g}|{lr['actor']:g}|{lr['readout']:g}|")
    lines.extend(['','## 耗时（秒）','',
        '|路径|训练|其中规划|其中读出|EMA 更新次数|EMA 更新|EMA 额外写盘|完整存档|训练进程墙钟|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for name,row in parts:
        t = row['timing']
        lines.append(f"|{name}|{t['train_seconds']:.2f}|{t['planning_seconds']:.2f}|{t['readout_seconds']:.2f}|"
                     f"{row['ema_count']:,}|{t['ema_seconds']:.2f}|{t['ema_io_seconds']:.2f}|"
                     f"{t['checkpoint_seconds']:.2f}|{t['wall_seconds']:.2f}|")
    lines.extend(['', '规划和读出已包含在训练时间中。EMA 更新按 CUDA 事件计，额外保存按写盘计，'
        '与训练计时可重叠，不重复相加。累计墙钟取各历史训练进程记录之和，含第二轮进程内评估。'
        '共用 GPU 负载可能不同，训练耗时差不能全部归于规划。', '',
        '|路径|新增 raw 配置|raw 评估|新增 EMA 配置|EMA 评估|新增评估合计|',
        '|---|---:|---:|---:|---:|---:|'])
    for g,r in data.items():
        e = r['evaluation']
        lines.append(f"|{g}|{e['raw_cells']}|{e['raw_seconds']:.2f}|{e['ema_cells']}|"
                     f"{e['ema_seconds']:.2f}|{e['total_seconds']:.2f}|")
    lines.extend(['','新增评估耗时取各闭环配置 summary.json 的 seconds 之和，不含独立进程启动、'
                  '初始化动作核对及复用的历史结果。', '', '[训练统计与逐配置时间](../tables/training.json)', ''])
    return '\n'.join(lines)


def main():
    data = {g:analyze(g) for g in PATHS}
    assert sum(r['current']['counts']['new_updates'] for r in data.values()) == 60000
    assert all(r['cumulative']['counts']['new_updates']==50000 for r in data.values())
    assert sum(r['evaluation']['raw_cells'] for r in data.values()) == 21
    assert sum(r['evaluation']['ema_cells'] for r in data.values()) == 18
    for target,text in [('tables/training.json',json.dumps(data,allow_nan=False,indent=2)+'\n'),
                        ('reports/training.md',report(data))]:
        path=ROOT/target
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(text)
        tmp.replace(path)
        print(path)


if __name__=='__main__':
    main()
