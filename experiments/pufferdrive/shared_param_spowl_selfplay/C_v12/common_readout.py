"""C_v12 post-run diagnostic. Frozen readouts and R trajectories. No simulator or training."""
import csv
import io
import json
from time import monotonic

import numpy as np
import torch

from evaluate import (ROOT, GROUPS, PROBES, EARLY, N_CARS, EVAL_SEED,
                      setup, folder, load_agent, readout_metrics)
from common_sp import atomic_write_text


def flat(group, step, cohort, m):
    row = dict(group=group, seed=int(group[1]), method=group[0], step=step, cohort=cohort)
    for k in ('frames', 'drive_mae', 'drive_pred', 'drive_true'):
        row[k] = m[k]
    for e in ('incident', 'safe_goal'):
        row.update({e + '_' + k: v for k, v in m[e].items()})
    return row


def metadata(group, step, cohort='fixed'):
    d = json.loads((folder(group, step, cohort) / 'default_actor.json').read_text())
    if (d['experiment'], d['group'], d['step'], d['cohort'], d['evaluation_seed']) != (
            'C_v12', group, step, cohort, EVAL_SEED):
        raise ValueError(f'Wrong readout evaluation {group}, {step}, {cohort}')
    return d


def own_rows():
    for group in sorted(GROUPS):
        if group[0] == 'R':
            continue
        for step in PROBES:
            for cohort in (N_CARS if step == 300000 else ['fixed']):
                m = metadata(group, step, cohort)
                assert m['all_agents']['frames'] == m['readout']['frames']
                yield flat(group, step, cohort, m['readout'])


@torch.inference_mode()
def compare(agent, read, x, group, step):
    """At t+h compare two encodings using the same R action and next-step outcomes."""
    valid = x['valid']
    assert valid[:, 0].all() and not (valid[:, 1:] & ~valid[:, :-1]).any()
    assert not (valid[:, 1:] & (x['reached'] | x['true_time_limit'])[:, :-1]).any()
    assert (x['obs'][valid][:, -2] > .5 / 90).all()
    classes = 2 * (x['event'] != 0).astype(np.uint8) + x['reached'].astype(np.uint8)
    rows = []
    for h in range(4):
        live = valid[:, h]
        if not live.any():
            break
        o = torch.as_tensor(x['obs'][live, h], device=agent.device)
        fresh = agent.model.encode(o, None)
        if h:
            # Shrink the previous active slice before propagation. Never include padding.
            keep = torch.as_tensor(live[valid[:, h-1]], device=agent.device)
            z = agent.model.next(z[keep], a[keep], None)
        else:
            z = fresh
        a = torch.as_tensor(x['action'][live, h], device=agent.device)
        sources = [('real', fresh)]
        if h:
            sources.append(('imagined', z))
        for source, feature in sources:
            y = torch.cat(read(feature, a), -1).cpu().numpy()
            m = readout_metrics(y, x['drive_true'][live, h], classes[live, h])
            rows.append(dict(**flat(group, step, 'fixed', m), reference='R'+group[1],
                             anchors=len(live), coverage=float(live.mean()), h=h, source=source))
    return rows


def reference_rows():
    for seed in (1, 2, 3):
        ref = f'R{seed}'
        for step in EARLY:
            m = metadata(ref, step)['reference']
            with np.load(folder(ref, step) / m['file'], allow_pickle=False) as f:
                x = dict(f)
            assert (int(x['seed']), int(x['step'])) == (seed, step)
            assert x['valid'].sum(0).tolist() == m['valid_by_horizon']
            for method in ('ABD' if seed == 1 else 'BD'):
                group = f'{method}{seed}'
                ag, _, read = load_agent(group, step, diagnostic=True)
                yield from compare(ag, read, x, group, step)
                del ag, read


def save_csv(name, rows):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(ROOT / 'analysis' / name, buf.getvalue())


def summary(records, method, step, cohort='fixed', **filters):
    rows = [r for r in records if r['step'] == step and r['method'] == method
            and r['cohort'] == cohort and all(r[k] == v for k, v in filters.items())]
    assert len(rows) == (1 if method == 'A' else 3)
    # Each seed's decision frames contribute equally within that run, then seeds equally.
    keys = ('drive_mae', 'drive_pred', 'drive_true', 'incident_pred', 'incident_true',
            'incident_brier', 'safe_goal_pred', 'safe_goal_true', 'safe_goal_brier')
    d = {k: np.mean([r[k] for r in rows]) for k in keys}
    d['frames'] = sum(r['frames'] for r in rows)
    return d


def report(own, shared, seconds):
    out = [
        '## 过程奖励与当步事件读出', '',
        'A 仅 Seed 1，B 和 D 各 3 个 Seed。每次运行内按首生决策帧等权，再对训练种子等权平均。'
        '帧数为所列运行合计，包含事故后仍能驾驶的帧。R 无独立读出。'
        '过程奖励为 DDR-v4 扣除终点项。当步事故包括事故与到达同帧，干净到达只要求当步到达且当步无事故。'
        '两者均为单步事件。首生事故概率与累计成本另计。', '',
        '### 各组自身策略的真实轨迹', '',
        '预测和实测按该顺序并列，事件均值用百分比。各组访问的状态和动作可能不同。', '',
        '| 场景 | 更新 K | 组 | 帧数 | 过程均值 | 过程 MAE | 事故 % | 事故 Brier | 干净到达 % | 到达 Brier |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for cohort, label in [('fixed', '固定'), ('independent', '复评一'), ('fresh', '复评二')]:
        for step in (PROBES if cohort == 'fixed' else [300000]):
            for method in 'ABD':
                d = summary(own, method, step, cohort)
                out.append(f"| {label} | {step//1000} | {method} | {d['frames']:,} | "
                           f"{d['drive_pred']:.5f} / {d['drive_true']:.5f} | {d['drive_mae']:.5f} | "
                           f"{d['incident_pred']:.2%} / {d['incident_true']:.2%} | {d['incident_brier']:.5f} | "
                           f"{d['safe_goal_pred']:.2%} / {d['safe_goal_true']:.2%} | {d['safe_goal_brier']:.5f} |")
    out.extend(['', '### 同一批 R 轨迹上的早期读出', '',
                '各 Seed 各节点从 R 的固定集真实首生决策帧中均匀无放回抽取至多 4,096 个起点。'
                '同 Seed 的想象组分别用自己的编码器和读出处理完全一致的原始输入。h 表示已有多少次动力学递推。'
                'h=0 用起点真实观测，h=1 至 3 仅取 t+h 时同一车辆首生仍有有效动作的样本。'
                '每格先列真实观测重编码的误差，再列从 t 按 R 实际动作开环展开 h 步的误差。'
                '两者均输入真实动作 a(t+h)，对照当步执行后产生的真实标签。各 h 有效帧数不同。', '',
                '| 更新 K | 组 | h | 帧数 | 过程 MAE | 事故 Brier | 到达 Brier |',
                '|---:|---|---:|---:|---:|---:|---:|'])
    for step in EARLY:
        for method in 'ABD':
            for h in range(4):
                d = summary(shared, method, step, h=h, source='real')
                metrics = ['drive_mae', 'incident_brier', 'safe_goal_brier']
                values = [f'{d[k]:.5f}' for k in metrics]
                if h:
                    p = summary(shared, method, step, h=h, source='imagined')
                    assert d['frames'] == p['frames']
                    values = [f"{v} / {p[k]:.5f}" for v, k in zip(values, metrics)]
                out.append(f"| {step//1000} | {method} | {h} | {d['frames']:,} | " + ' | '.join(values) + ' |')
    out.extend(['', '共同输入控制了各策略访问状态不同的影响。读出误差无法单独验证梯度方向。'
                f'离线复算用时 {seconds:.1f} 秒，无训练更新或新增环境交互。'
                '逐 Seed 的样本数、正例数、实测率、预测均值和误差见'
                '[各自轨迹](analysis/readout.csv)与[共同轨迹](analysis/readout_common.csv)。', ''])
    return '\n'.join(out)


def main():
    start = monotonic()
    setup('C_v12/common_readout')
    own, shared = list(own_rows()), list(reference_rows())
    save_csv('readout.csv', own)
    save_csv('readout_common.csv', shared)
    atomic_write_text(ROOT / 'reports/readout.md', report(own, shared, monotonic() - start))
    print(f'C_v12 readout diagnostics complete, {len(own)} own and {len(shared)} common rows')


if __name__ == '__main__':
    main()
