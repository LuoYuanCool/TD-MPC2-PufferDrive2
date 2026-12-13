"""Native, first-action-only C/D ranking experiment. Run separately at 200K and 300K."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent/'C_v6'), str(ROOT.parent)]
from common_sp import EVAL_SEED, BOOTSTRAP_DRAWS, VAL_MAP_IDS_PATH
from common_sp import atomic_write_json, atomic_write_text, enforce_strict_fp32

SOURCES = ('C', 'D', 'Global100', 'Global200', 'C_sample1', 'C_sample2', 'D_sample1', 'D_sample2')
LANE_FIELDS = ('obs_all', 'ddr_lives', 'conditions', 'life_ordinal', 'previous_event', 'initial_speeds', 'v_base')
STRATA = {'long_start': '长途起点', 'near_goal': '首次接近', 'all': '合计'}


def fleet(cfg, maps):
    import cv6_env
    return cv6_env.CV6Env(cfg.drive_validation_dir, len(maps), EVAL_SEED, cfg.drive_workers,
                          map_ids=maps, evaluation=True, condition_mode='default', route='Global')


def capture(env, i, actions):
    """One lane of the existing CV6Env.save format, plus exact reference first actions."""
    from all_agents_env import ARRAYS, native_copy
    return (native_copy(env.ptrs[i]), {k:getattr(env.envs[i], k).copy() for k in ARRAYS},
            {k:getattr(env, k)[i].copy() for k in LANE_FIELDS}, actions[i].copy())


def references(cfg, agent, maps, offset):
    """Clean first-life decision states only. Each car may contribute once per stratum."""
    from cv6_model import policy_actions
    env = fleet(cfg, maps)
    snapshots = []
    try:
        active = env.active_mask.astype(bool)
        alive, clean = active.copy(), active.copy()
        distance = env.init_distances.copy()
        outside = distance >= env.cfg['goal_radius']
        seen = np.zeros_like(active)
        for t in range(env.max_steps):
            lanes = alive.any(1)
            if not lanes.any():
                break
            torch.manual_seed(EVAL_SEED + offset*1000 + t)
            actions = np.zeros((*active.shape, 2), np.float32)
            acted = active & lanes[:, None]
            actions[acted] = policy_actions(agent, env.actor_observations()[acted], deterministic=True)
            long_start = alive & (t == 0) & (distance >= 100)
            near = alive & clean & outside & ~seen & (distance <= 3)
            seen |= near
            for i in np.flatnonzero((long_start | near).any(1)):
                lane = capture(env, i, actions)
                for s in np.flatnonzero((long_start | near)[i]):
                    row = env.slot_identity(i, s)
                    row.update(tick=t, distance_m=float(distance[i, s]),
                               stratum='long_start' if t == 0 and long_start[i, s] else 'near_goal')
                    snapshots.append((row, lane))
            out = env.step_all_agents(actions, lanes)
            clean &= (out['events'] == 0)
            alive &= ~(out['terminated'] | out['truncated'])
            distance = out['kinematics']['goal_distance_m']
        return snapshots, int(active.sum())
    finally:
        env.close()


def restore(env, batch):
    """Branch maps are already open. Restore all mutable native and lifecycle state."""
    from all_agents_env import native_copy
    for i, (row, (scene, arrays, fields, _)) in enumerate(batch):
        if env.track_ids[i, row['agent_slot']] != row['track_id']:
            raise ValueError('Snapshot target changed')
        native_copy(env.ptrs[i], scene)
        env.envs[i].tick = env.ticks[i] = row['tick']
        for name, value in arrays.items():
            getattr(env.envs[i], name)[:] = value
        for name, value in fields.items():
            getattr(env, name)[i] = value


def candidate_actions(agents, observations, reference, seed):
    """Common action set in normalized Classic controls, scored on each model's own latent."""
    from cv7_model import task_scores, policy_actions
    obs = torch.as_tensor(observations, device=agents['C'].device)
    samples, latents = {}, {}
    for name in ('C', 'D'):
        model = agents[name].model
        z = latents[name] = model.encode(obs, None)
        torch.manual_seed(seed)  # identical Normal noise for paired C and D draws
        samples[name+'_sample1'], info = model.pi(z, None)
        samples[name+'_sample2'], _ = model.pi(z, None)
        samples[name] = info['mean']
    samples['Global100'] = torch.as_tensor(reference, device=obs.device)
    historical = policy_actions(agents['Global200'], observations, deterministic=True)
    samples['Global200'] = torch.as_tensor(historical, device=obs.device)
    actions = torch.stack([samples[k] for k in SOURCES], 1).clamp(-1, 1)
    preds = []
    for name in ('C', 'D'):
        z = latents[name].repeat_interleave(len(SOURCES), dim=0)
        score, p, _ = task_scores(agents[name], z, actions.flatten(0, 1))
        preds.append(score)
        if name == 'D':
            preds.append(p)
    values = torch.cat(preds, dim=-1).view(len(obs), len(SOURCES), 3)
    if not (torch.isfinite(actions).all() and torch.isfinite(values).all()):
        raise FloatingPointError('Nonfinite ranking prediction or action')
    return actions.cpu().numpy(), values.cpu().numpy()


def rollout(env, agent, slots, first_actions, enabled):
    """Finish every enabled target's first life, retaining its first incident even if it arrives later."""
    from cv6_model import policy_actions
    target = (np.arange(env.size), slots)
    active = env.active_mask.astype(bool)
    live = enabled.copy()
    length = np.zeros(env.size, int)
    first_event = np.zeros(env.size, int)
    reached = np.zeros(env.size, bool)
    for k in range(1, env.max_steps + 1):
        if not live.any():
            break
        if k == 1:
            actions = first_actions
        else:
            # Same tensor shape, slot order and RNG stream across forks even after different endings.
            actions = np.zeros_like(first_actions)
            actions[active] = policy_actions(agent, env.actor_observations()[active], deterministic=True)
        out = env.step_all_agents(actions, live)
        event = out['events'][target]
        first_event = np.where(live & (first_event == 0), event, first_event)
        length[live] = k
        reached |= live & out['reached'][target]
        live &= ~(out['terminated'][target] | out['truncated'][target])
    if live.any():
        raise ValueError('Unfinished ranking branch')
    return length, first_event, reached


def branches(cfg, agents, batch, seed):
    from all_agents_env import rng_copy
    slots = np.array([r['agent_slot'] for r, _ in batch])
    targets = (np.arange(len(batch)), slots)
    base_actions = np.stack([s[3] for _, s in batch])
    env = fleet(cfg, [r['map_id'] for r, _ in batch])
    records = [[] for _ in batch]
    try:
        restore(env, batch)
        actions, predictions = candidate_actions(agents, env.actor_observations()[targets], base_actions[targets], seed)
        # Keep all source identities when tanh saturation makes actions exactly equal.
        equal = (actions[:, :, None, :] == actions[:, None, :, :]).all(-1)
        representative = equal.argmax(-1)
        libc_state = rng_copy()
        for j in range(len(SOURCES)):
            enabled = representative[:, j] == j
            if not enabled.any():
                continue
            restore(env, batch)
            rng_copy(libc_state)
            torch.manual_seed(seed + 1)
            first = base_actions.copy()
            first[targets] = actions[:, j]
            length, event, reached = rollout(env, agents['Global100'], slots, first, enabled)
            for i in np.flatnonzero(enabled):
                sources = '|'.join(n for n, match in zip(SOURCES, equal[i, j]) if match)
                n = int(length[i])
                safe = bool(reached[i] and not event[i])
                category = 90 + int(event[i]) if event[i] else (n if safe else 93)
                records[i].append(dict(sources=sources, longitudinal=float(actions[i,j,0]),
                    steer=float(actions[i,j,1]), steps=n, reached=bool(reached[i]), safe=safe,
                    true_class=category, true_score=.99**(n-1) if safe else 0.,
                    C_score=float(predictions[i,j,0]), D_score=float(predictions[i,j,1]),
                    D_p_safe=float(predictions[i,j,2])))
    finally:
        env.close()
    return records


def compare(row, candidates):
    truth = np.array([r['true_score'] for r in candidates])
    safe = truth > 0
    p = np.array([r['D_p_safe'] for r in candidates])
    i, j = np.triu_indices(len(truth), k=1)
    sign = np.sign(truth[i] - truth[j])
    valid = sign != 0
    out = dict(row, n_actions=len(truth), n_pairs=len(i), n_distinct=int(valid.sum()),
               n_tied=int((~valid).sum()), all_tied=int(not valid.any()),
               outcome_change=int(len({max(90, r['true_class']) for r in candidates}) > 1),
               safe_change=int(safe.any() and not safe.all()), score_change=int(valid.any()),
               brier_sum=float(((p-safe)**2).sum()), oracle_score=float(truth.max()))
    for name in ('C', 'D'):
        pred = np.array([r[name+'_score'] for r in candidates])
        top = pred == pred.max()
        actual = next(r['true_score'] for r in candidates if name in r['sources'].split('|'))
        benefit = float(truth[top].mean()) - actual
        order = sign[valid] * np.sign(pred[i[valid]] - pred[j[valid]])
        out[name+'_correct'] = float((order > 0).sum() + .5*(order == 0).sum())
        out[name+'_top_score'] = float(truth[top].mean())
        out[name+'_actor_score'] = float(actual)
        out[name+'_gain'] = benefit
        out[name+'_abs_error_sum'] = float(abs(pred-truth).sum())
        out[name+'_gain_distinct'] = benefit * int(valid.any())
    return out


def estimate(values):
    valid = values[1:][np.isfinite(values[1:])]
    return dict(estimate=float(values[0]) if np.isfinite(values[0]) else None,
                ci95=np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
                valid_resamples=len(valid))


def summarize(states):
    """Resample entire scenarios. Numerators and denominators always move together."""
    keys = ['n_actions','n_pairs','n_distinct','n_tied','all_tied','outcome_change',
            'safe_change','score_change','brier_sum','oracle_score']
    for group in ('C','D'):
        keys.extend(group+'_'+k for k in ('correct','top_score','actor_score','gain',
                                          'abs_error_sum','gain_distinct'))
    scene_ids, inverse = np.unique([r['scenario_id'] for r in states], return_inverse=True)
    matrix = np.zeros((len(scene_ids), 1+len(keys)))
    np.add.at(matrix, inverse, [[1] + [r[k] for k in keys] for r in states])
    draws = np.random.default_rng(EVAL_SEED).multinomial(
        len(scene_ids), np.full(len(scene_ids), 1/len(scene_ids)), BOOTSTRAP_DRAWS)
    totals = np.vstack([matrix.sum(0), draws @ matrix]).T
    counts = dict(zip(['n_states', *keys], totals))

    def ratio(key, denom='n_states'):
        a, b = counts[key], counts[denom]
        return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)

    values = {}
    for name in ('C','D'):
        values[name] = dict(concordance=ratio(name+'_correct', 'n_distinct'),
            top_score=ratio(name+'_top_score'), actor_score=ratio(name+'_actor_score'),
            gain=ratio(name+'_gain'), score_mae=ratio(name+'_abs_error_sum', 'n_actions'),
            gain_distinct=ratio(name+'_gain_distinct', 'score_change'))
    values['D_minus_C'] = {k:values['D'][k] - values['C'][k] for k in values['C']}
    metrics = {g:{k:estimate(v) for k,v in data.items()} for g,data in values.items()}
    shared = dict(tie_rate=ratio('n_tied','n_pairs'), all_tied_rate=ratio('all_tied'),
                  outcome_change=ratio('outcome_change'), safe_change=ratio('safe_change'),
                  score_change=ratio('score_change'), oracle_score=ratio('oracle_score'),
                  D_brier=ratio('brier_sum','n_actions'))
    return dict(n_scenarios=len(scene_ids), **{k:int(counts[k][0]) for k in
        ('n_states','n_actions','n_pairs','n_distinct','n_tied','all_tied')},
        metrics=metrics, shared={k:estimate(v) for k,v in shared.items()})


def csv_rows(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def reliability(directory, candidates):
    """P_safe calibration under the shared counterfactual continuation, separate from own-policy data."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4.5), layout='constrained')
    ax.plot([0,1], [0,1], '--', color='0.6')
    bins = []
    for name in STRATA:
        rows = [r for r in candidates if name == 'all' or r['stratum'] == name]
        p = np.array([r['D_p_safe'] for r in rows])
        y = np.array([r['safe'] for r in rows])
        bucket = np.minimum((10*p).astype(int), 9)
        points = []
        for b in range(10):
            select = bucket == b
            x = float(p[select].mean()) if select.any() else None
            z = float(y[select].mean()) if select.any() else None
            bins.append(dict(stratum=name, low=b/10, high=(b+1)/10, n=int(select.sum()),
                             n_safe=int(y[select].sum()), predicted=x, observed=z))
            if x is not None:
                points.append((x,z))
        if points and name != 'all':
            ax.plot(*zip(*points), 'o-', markersize=4, label=name.replace('_',' '))
    ax.set(xlabel='Predicted safe arrival probability', ylabel='Observed safe arrivals',
           title=f'D {int(directory.name)//1000}K / shared Global100 continuation',
           xlim=(-.02,1.02), ylim=(-.02,1.02))
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(directory/'counterfactual_calibration.png', dpi=160)
    plt.close(fig)
    csv_rows(directory/'counterfactual_calibration.csv', bins)


def report(summary):
    step = summary['step']
    def fmt(x):
        if x['estimate'] is None:
            return '—'
        return f"{x['estimate']:.4f} [{x['ci95'][0]:.4f}, {x['ci95'][1]:.4f}]"

    lines = [
        f'### 真实首步动作排序 · {step//1000}K（{"主要" if step==200000 else "补充"}）', '',
        '固定 256 场景。取 Global 100K 全车默认 Actor 首生初距 ≥100 m 的起点，另取圈外出发、首次距终点 ≤3 m 且尚无事故并能继续动作的状态。'
        '同一车可进入两层。每个快照比较 C、D、Global 100K 和 Global 200K 的均值动作以及 C、D 各两次策略采样，按实际动作去重。'
        '首步仅更换该车动作，随后所有车按 Global 100K 默认确定性策略续跑至该车首生结束。事故优先，真实得分为安全到达时的 0.99^(k−1)，否则为零。','',
        '| 状态 | 场景 | 状态数 | 候选数 | 全候选同分状态 | 同分动作对 | 可变结局 | 可改变安全到达 | D Brier |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for tag, title in STRATA.items():
        row = summary['strata'][tag]
        q = row['shared']
        tie = q['tie_rate']['estimate']
        text = f' ({tie:.1%})' if tie is not None else ''
        lines.append(f"| {title} | {row['n_scenarios']} | {row['n_states']} | {row['n_actions']} | "
            f"{row['all_tied']} | {row['n_tied']}/{row['n_pairs']}{text} | "
            f"{q['outcome_change']['estimate']:.2%} | {q['safe_change']['estimate']:.2%} | {fmt(q['D_brier'])} |")
    lines += ['', '可变结局按安全到达、碰撞、出界、无事故超时四类判定。分数相同的动作对从一致率分母排除，预测平局计半。'
              '预测并列最优时对并列项实际得分等权平均。Actor 基准使用各模型自身均值首步。分数与增益按状态等权，MAE 和 Brier 按去重候选等权。'
              '区间为 20,000 次同场景配对重采样的 95% 百分位区间。','',
              '| 状态 | 模型 | 可区分动作对一致率 | 预测最优的真实得分 | Actor 真实得分 | 选优收益 | 真实得分 MAE |',
              '|---|---|---:|---:|---:|---:|---:|']
    for tag, title in STRATA.items():
        for name, stats in summary['strata'][tag]['metrics'].items():
            cells = [fmt(stats[k]) for k in ('concordance','top_score','actor_score','gain','score_mae')]
            lines.append(f"| {title} | {name.replace('_minus_', ' − ')} | " + ' | '.join(cells) + ' |')
    lines += ['', '这里的排序与概率误差针对共同续跑策略。D 与 C 都在各自策略下训练，共同续跑可能造成分布偏移。'
              '解释默认策略的概率校准时应使用默认 Actor 闭环数据。单次训练的场景区间不支持跨随机种子的推断。', '',
              f'[逐候选记录](analysis/ranking/{step}/candidates.csv) · '
              f'[状态统计](analysis/ranking/{step}/states.csv) · '
              f'[反事实概率校准图](analysis/ranking/{step}/counterfactual_calibration.png)', '']
    return '\n'.join(lines)


def run(step):
    import common_sp
    common_sp.CACHE_DIR = Path(os.environ.get('TORCHINDUCTOR_CACHE_DIR','/tmp/cv7_eval'))
    common_sp.ensure_cache_env()
    from evaluate import global_checkpoint, load_policy, load_cv7
    import cv6_env
    cv6_env.BUILD = ROOT/'build/native'
    directory = ROOT/'analysis/ranking'/str(step)
    directory.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    enforce_strict_fp32(EVAL_SEED, label=f'C_v7/ranking/{step}')
    agents = {}
    for k in (100000, 200000):
        agent, cfg, _ = load_policy(global_checkpoint(k), 'Global', k, 'actor_only')
        agents[f'Global{k//1000}'] = agent
    for group in ('C', 'D'):
        agents[group], _, _ = load_cv7(ROOT/group/'checkpoints'/f'step-{step:08d}.pt', group, step)
    maps = json.loads(VAL_MAP_IDS_PATH.read_text())
    snapshots, candidates, states = [], [], []
    n_vehicles = 0
    with torch.no_grad():
        for offset in range(0, len(maps), cfg.drive_envs):
            rows, n = references(cfg, agents['Global100'], maps[offset:offset+cfg.drive_envs], offset)
            snapshots.extend(rows)
            n_vehicles += n
        if len(maps) != 256 or n_vehicles != 1802:
            raise ValueError('Unexpected fixed cohort')
        snapshots.sort(key=lambda pair: pair[0]['tick'])
        print(f'{len(snapshots)} snapshots from {n_vehicles} vehicles', flush=True)
        # All counterfactual branches for the same state occupy the same lane.
        for offset in range(0, len(snapshots), 64):
            batch = snapshots[offset:offset+64]
            outcomes = branches(cfg, agents, batch, EVAL_SEED + 2*offset)
            for (row, _), records in zip(batch, outcomes):
                candidates.extend({**row, **r} for r in records)
                states.append(compare(row, records))
            print(f'{len(states)}/{len(snapshots)} states, {len(candidates)} candidates', flush=True)
    csv_rows(directory/'states.csv', states)
    csv_rows(directory/'candidates.csv', candidates)
    reliability(directory, candidates)
    protocol = json.loads((ROOT/'configs/analysis_protocol.json').read_text())['real_ranking']
    summary = dict(step=step, seed=EVAL_SEED, protocol=protocol, bootstrap_draws=BOOTSTRAP_DRAWS,
                   resampling_unit='scenario_id', n_vehicles=n_vehicles, strata={})
    for key in STRATA:
        summary['strata'][key] = summarize([row for row in states if key=='all' or row['stratum']==key])
    summary['elapsed_seconds'] = monotonic()-start
    atomic_write_text(directory/'ranking.md', report(summary))
    atomic_write_json(directory/'summary.json', summary)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--step', type=int, choices=(200000,300000), required=True)
    run(cli.parse_args().step)
