"""CPU-only accounting for the two completed T1 continuations."""
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
START, END, WIDTH = 310_000, 330_000, 16
WORLD0 = 320_000
EPS = 1e-5


def read(logs, name):
    with (logs / f'{name}.jsonl').open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def learning_rates(logs):
    records = read(logs, 'optimizer')
    assert any(row['step'] == END for row in records), logs
    rates = {k: g['lr'] for k, g in records[0]['groups'].items()}
    for row in records:
        assert START <= row['step'] <= END
        assert {k: g['lr'] for k, g in row['groups'].items()} == rates, (logs, row['step'])
    others = {v for k, v in rates.items() if k.startswith('model.') and k != 'model.0'}
    assert len(others) == 1, rates
    return dict(encoder=rates['model.0'], model=others.pop(),
                actor=rates['actor.0'], readout=rates['readout.0'])


def analyze(group):
    logs = ROOT / group / 'logs'
    done = json.loads((logs / 'complete.json').read_text(encoding='utf-8'))
    initial = done['initial_counts']
    assert done['group'] == group
    assert initial['gradient_updates'] == initial['readout_updates'] == START
    assert initial['vector_steps'] * WIDTH == initial['total_world_steps'] == WORLD0
    assert done['gradient_updates'] == done['readout_updates'] == done['pid_totals']['n'] == END
    assert done['final_metrics']['actor_update_count'] == END
    assert done['new_updates'] == done['new_world_steps'] == END - START
    assert done['vector_steps'] * WIDTH == done['total_world_steps'] == WORLD0 + END - START

    # Only these action records are from the current rollout. Replay markers
    # in samples/committed still use train_marks.OLD_WORLD = 310000.
    rows = read(logs, 'collection')
    assert [r['first_update'] for r in rows] == list(range(START + 1, END + 1, WIDTH)), logs
    resets = [s for r in rows for s in r['resets']]
    selected = sum(s['selected'] for s in resets)
    plans = [r['calls'] for r in rows if r['calls'] is not None]
    deltas = [d for p in plans for d in p['delta']]
    calls = len(deltas)
    changed = sum(d > EPS for d in deltas)
    assert calls == sum(r['eligible'] for r in rows) == sum(r['primary']['called'] for r in rows)
    assert sum(r['primary']['changed'] for r in rows) == changed
    assert calls > 0 and resets, logs
    assert math.isclose(sum(r['planning_seconds'] for r in rows), done['planning_seconds'])
    collection = dict(new_scenes=len(resets), selected=selected, selected_fraction=selected / len(resets),
                      first_life_steps=sum(r['first']['n'] for r in rows), planning_batches=len(plans),
                      calls=calls, valid=sum(sum(p['valid']) for p in plans),
                      accepted=sum(sum(p['accept']) for p in plans), nonzero=sum(d > 0 for d in deltas),
                      changed=changed, changed_fraction=changed / calls, change_threshold=EPS)

    # A life can cross the restore boundary. Its full trajectory is written
    # on completion while only its suffix contributes new collected actions.
    episodes = read(logs, 'episodes')
    inherited = 0
    for episode in episodes:
        elapsed = episode['world_steps'] - WORLD0
        assert 0 < elapsed <= END - START and elapsed % WIDTH == 0
        inherited += max(0, episode['episode_length'] - elapsed // WIDTH)
    transitions = sum(e['episode_length'] for e in episodes)
    assert transitions == done['new_replay_transitions'] == (
        done['replay_committed_transitions'] - initial['replay_committed_transitions'])
    assert sum(r['all']['n'] for r in rows) == done['new_agent_transitions'] == (
        done['agent_transitions'] - initial['agent_transitions'])
    counts = {k: done[k] for k in ('gradient_updates', 'total_world_steps', 'vector_steps', 'new_updates',
                                    'new_world_steps', 'new_agent_transitions', 'new_replay_transitions')}
    counts.update(new_vector_steps=len(rows), replay_inherited_steps=inherited,
                  replay_current_steps=transitions - inherited)

    feedback = read(logs, 'feedback')
    vehicles = sum(r['new_vehicles'] for r in feedback)
    incidents = sum(r['new_incidents'] for r in feedback)
    pid = done['pid']
    assert vehicles == len(episodes) == pid['vehicles'] - initial['pid_readings']['vehicles']
    assert incidents == sum(r['incident'] for r in read(logs, 'committed'))
    training = dict(vehicles=vehicles, incidents=incidents, incident_rate=incidents / vehicles,
                    feedback_batches=len(feedback), final_window=pid['window_n'], final_p_obs=pid['p_obs'],
                    mean_lambda_eff=sum(r['lambda_eff'] for r in rows) / len(rows),
                    final_lambda_eff=pid['lambda_eff'])
    timing = {k: done[k] for k in ('train_seconds', 'planning_seconds', 'readout_seconds',
                                    'checkpoint_seconds', 'wall_seconds', 'downtime_seconds')}
    timing['updates_per_train_second'] = done['new_updates'] / done['train_seconds']
    return dict(counts=counts, collection=collection, training=training,
                learning_rates=learning_rates(logs), timing=timing)


def report(results):
    lines = [
        '# 第三轮训练与采集记录', '',
        '两组均从 T1 的 310,000 次更新独立续训。起点含热身共 320,000 个世界步，向量步为 20,000。', '',
        '|组|总更新 / 总世界步|新增更新 / 世界步|新增向量步|新增车辆步|新增首生车辆步|写入 Replay|其中起点前采集|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for group, data in results.items():
        n = data['counts']
        lines.append(f"|{group}|{n['gradient_updates']:,} / {n['total_world_steps']:,}|"
                     f"{n['new_updates']:,} / {n['new_world_steps']:,}|{n['new_vector_steps']:,}|"
                     f"{n['new_agent_transitions']:,}|{data['collection']['first_life_steps']:,}|"
                     f"{n['new_replay_transitions']:,}|{n['replay_inherited_steps']:,}|")
    lines += ['', '回合数仅计本轮场景重置后的抽签。规划调用按本轮实际车帧计，含延续中的已抽中回合。'
              '实际替换指归一化动作两维最大绝对差超过 1e−5。Replay 的 OLD_WORLD 仍为 310,000，'
              '因此采集量直接取本轮执行日志。', '',
              '|组|新回合|抽中（占比）|规划批次|调用车帧|有效|接受|差异非零|实际替换（占调用）|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for group, data in results.items():
        c = data['collection']
        lines.append(f"|{group}|{c['new_scenes']}|{c['selected']}（{c['selected_fraction']:.2%}）|"
                     f"{c['planning_batches']}|{c['calls']:,}|{c['valid']:,}|{c['accepted']:,}|"
                     f"{c['nonzero']:,}|{c['changed']:,}（{c['changed_fraction']:.2%}）|")
    lines += ['', '反馈按训练中完成首生的车辆统计。学习率取各组优化器日志。', '',
              '|组|反馈车辆|事故（占比）|平均 / 终点 λ|编码器|其余主模型|Actor|读出|',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for group, data in results.items():
        f, lr = data['training'], data['learning_rates']
        lines.append(f"|{group}|{f['vehicles']:,}|{f['incidents']}（{f['incident_rate']:.2%}）|"
                     f"{f['mean_lambda_eff']:.6g} / {f['final_lambda_eff']:.6g}|"
                     f"{lr['encoder']:g}|{lr['model']:g}|{lr['actor']:g}|{lr['readout']:g}|")
    lines += ['', '训练计时包含规划与读出。墙钟时间取训练进程记录，独立测评另计。', '',
              '|组|训练秒|规划秒|读出秒|存档秒|进程墙钟秒|更新/训练秒|',
              '|---|---:|---:|---:|---:|---:|---:|']
    for group, data in results.items():
        t = data['timing']
        lines.append(f"|{group}|{t['train_seconds']:.2f}|{t['planning_seconds']:.2f}|{t['readout_seconds']:.2f}|"
                     f"{t['checkpoint_seconds']:.2f}|{t['wall_seconds']:.2f}|{t['updates_per_train_second']:.2f}|")
    return '\n'.join(lines + ['', '[训练统计明细](../tables/training.json)', ''])


def main():
    results = {group: analyze(group) for group in ('R0', 'R1')}
    outputs = {'tables/training.json': json.dumps(results, indent=2, allow_nan=False) + '\n',
               'reports/training.md': report(results)}
    for name, content in outputs.items():
        path = ROOT / name
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(content, encoding='utf-8')
        tmp.replace(path)
        print(path)


if __name__ == '__main__':
    main()
