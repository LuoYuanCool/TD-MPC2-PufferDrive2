"""First-life motion diagnostics on the fixed validation fleet. No policy or simulator calls."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_cv6 import (ROOT, OUT, CV5, KEY, DISTANCES, ROUTES, STEPS, paired_inputs, read)

SPEC = json.loads((ROOT/'configs/frame_diagnostics.json').read_text())
HIGH = SPEC['initial_high_speed_mps']
FIG = ROOT / 'figures'
COLORS = {'C_v4':'#575965', 'Global':'#007F83', 'Deadline':'#CC5834'}
PANEL = ['<50', '50–100', '≥100', 'all']
DISPLAY = ['<50', '50–100', '≥100', 'All']


def safe_mean(values):
    return np.mean(values) if len(values) else np.nan


def read_fixed(route, step, old):
    base = (ROOT/'matched_cv4/C_v4' if route == 'C_v4' else ROOT/route/'evaluations') / str(step)
    meta = json.loads((base/'default_actor.json').read_text())
    if meta['route'] != route or meta['checkpoint_updates'] != step or meta['evaluation_seed'] != 20261119:
        raise ValueError('Wrong route, step or seed for frame diagnostics')
    if not np.isclose(meta['dt'], .1):
        raise ValueError('Unexpected native time step')
    cars = pd.read_csv(base/'default_actor_all_vehicles.csv', dtype={'scenario_id':str},
                       float_precision='round_trip').set_index(KEY,verify_integrity=True)
    paired_inputs(cars.sort_index(), old)
    np.testing.assert_allclose(cars.v0, old.reindex(cars.index).v0, atol=2e-5, rtol=1e-6)
    with np.load(base/'default_actor_frames.npz') as data:
        lengths, starts = data['lengths'], data['starts']
        np.testing.assert_array_equal(data['scenario_id'], cars.index.get_level_values(0))
        np.testing.assert_array_equal(data['track_id'], cars.index.get_level_values(1))
        np.testing.assert_array_equal(lengths, cars.episode_length)
        np.testing.assert_array_equal(starts, np.cumsum(lengths)-lengths)
        frames = {field:data[field].astype('f8') for field in data if field not in (*KEY,'starts','lengths')}
    if {len(x) for x in frames.values()} != {int(lengths.sum())}:
        raise ValueError('Not all frame traces have identical coverage')
    np.testing.assert_allclose(frames['v_ref'], np.minimum.reduce(
        [frames[k] for k in ('v_free','v_curve','v_lead')]), atol=1e-6)
    np.testing.assert_allclose(np.add.reduceat(frames['speed'], starts) / lengths, cars.average_speed, atol=1e-6)
    np.testing.assert_allclose(np.add.reduceat(frames['speed_reward'],starts), cars.component_speed, atol=1e-5)
    frames['car'] = np.repeat(np.arange(len(cars)), lengths)
    frames['tick'] = np.arange(len(frames['speed'])) - starts[frames['car']] + 1
    return cars, frames


def compare_replay(cars, archived):
    frame = cars.reindex(archived.index)
    fields = ['success', 'collision', 'offroad', 'timeout', 'collision_frames', 'offroad_frames', 'episode_length']
    agreement = frame[fields].eq(archived[fields]).add_suffix('_match')
    agreement['result_match'] = agreement[['success_match','collision_match','offroad_match','timeout_match']].all(axis=1)
    agreement['outcome_and_length_match'] = agreement.result_match & agreement.episode_length_match
    agreement['abs_legacy_speed_diff'] = (frame.average_speed_legacy - archived.average_speed).abs()
    agreement['abs_end_goal_distance_diff'] = (frame.end_goal_distance - archived.end_goal_distance).abs()
    agreement.to_csv(OUT/'cv4_trace_alignment.csv')
    return agreement


def frame_diagnostics(cars, frames, route, step):
    rows, refs = [], []
    d0 = cars.start_goal_distance.to_numpy()
    for band,(lo,hi) in DISTANCES.items():
        cars_mask = (d0 >= lo) & (d0 < hi)
        selected = cars[cars_mask]
        mask = cars_mask[frames['car']]
        n = int(mask.sum())
        f = {k:v[mask] for k,v in frames.items()}
        def ref(name):
            return f[name]
        at_free = f['v_ref'] == f['v_free']
        at_curve = (f['v_ref'] == f['v_curve']) & ~at_free
        at_lead = (f['v_ref'] == f['v_lead']) & ~at_free
        tie = at_curve & at_lead
        if not (at_free | at_curve | at_lead).all():
            raise ValueError('Unassigned speed limiter')
        raw, cap = f['raw_progress'], f['p_max']
        high = selected[selected.v0 >= HIGH]
        low = selected[selected.v0 < HIGH]
        drop = lambda d: (d.speed_change_first_1s_mps <= -SPEC['drop_mps']) & (d.action_long_first_1s < 0)
        high_full = high[high.episode_length >= 10]
        clean_full = high_full[~(high_full.collision | high_full.offroad)]
        row = dict(model=route, step=step, band=band, n=len(selected), frames=n,
                   mean_v0=selected.v0.mean(), mean_speed=selected.average_speed.mean(),
                   mean_speed_legacy=selected.average_speed_legacy.mean(),
                   mean_accel_first_1s=selected.accel_first_1s_mps2.mean(),
                   mean_action_first_1s=selected.action_long_first_1s.mean(),
                   mean_delta_speed_first_1s=selected.speed_change_first_1s_mps.mean(),
                   mean_speed_first_3s=selected.speed_first_3s_mps.mean(),
                   n_high=len(high), high_active_decel_n=int(drop(high).sum()),
                   high_active_decel_rate=drop(high).mean(),
                   high_first_longitudinal_action_negative=(high.action_long_first_1s < 0).mean(),
                   high_delta_speed_first_1s=high.speed_change_first_1s_mps.mean(),
                   high_mean_speed_first_3s=high.speed_first_3s_mps.mean(),
                   high_mean_speed=high.average_speed.mean(),
                   high_mean_v0=high.v0.mean(),
                   high_complete_1s_n=len(high_full), high_complete_1s_decel_rate=drop(high_full).mean(),
                   high_clean_complete_1s_n=len(clean_full),high_clean_complete_1s_decel_rate=drop(clean_full).mean(),
                   low_initial_delta_speed_first_1s=low.speed_change_first_1s_mps.mean(),
                   high_mean_accel_first_1s=high.accel_first_1s_mps2.mean(),
                   limit_free=safe_mean(at_free), limit_curve=safe_mean(at_curve & ~tie),
                   limit_lead=safe_mean(at_lead & ~tie), limit_curve_lead_tie=safe_mean(tie),
                   mean_v_free=safe_mean(f['v_free']), mean_v_curve=safe_mean(f['v_curve']),
                   mean_v_lead=safe_mean(f['v_lead']), mean_v_ref=safe_mean(f['v_ref']),
                   mean_positive_cap=safe_mean(cap), cap_hit_rate=safe_mean((raw > 0) & (raw >= cap)),
                   positive_cap_hit_rate=safe_mean((cap > 0) & (raw >= cap)),
                   zero_cap_blocked_rate=safe_mean((cap == 0) & (raw > 0)),
                   speed_reward_total=float(f['speed_reward'].sum()), speed_reward_per_life=selected.component_speed.mean(),
                   long_action_saturation=safe_mean(abs(f['action_long']) > SPEC['longitudinal_saturation']),
                   long_positive_saturation=safe_mean(f['action_long'] > SPEC['longitudinal_saturation']),
                   long_negative_saturation=safe_mean(f['action_long'] < -SPEC['longitudinal_saturation']))
        for speed in SPEC['speed_thresholds_mps']:
            row[f'frames_gt_{speed}'] = int((f['speed'] > speed).sum())
            row[f'frame_rate_gt_{speed}'] = safe_mean(f['speed'] > speed)
        rows.append(row)
        for key in ('v_free','v_curve','v_lead','v_ref','p_max','speed'):
            if n:
                quantiles = np.quantile(f[key], [.05,.25,.5,.75,.95])
                refs.append(dict(model=route, step=step, band=band, field=key, frames=n, mean=f[key].mean(),
                                 std=f[key].std(), minimum=f[key].min(), maximum=f[key].max(),
                                 **dict(zip(('p05','p25','p50','p75','p95'), quantiles))))
    return rows, refs


def ppo_summary(archive):
    rows = []
    for band,(lo,hi) in DISTANCES.items():
        d = archive[(archive.start_goal_distance >= lo) & (archive.start_goal_distance < hi)]
        rows.append(dict(model='2B-PPO', step=2_000_158_720,band=band,n=len(d),frames=d.episode_length.sum(),
                         mean_v0=d.v0.mean(), mean_speed_legacy=d.average_speed.mean(),
                         n_high=(d.v0>=HIGH).sum(), high_mean_v0=d[d.v0>=HIGH].v0.mean(),
                         speed_reward_total=d.component_speed.sum(), speed_reward_per_life=d.component_speed.mean()))
    return rows


def evolution(cars, f, route, step, common3):
    def describe(speed, name, tick, init):
        return dict(model=route, step=step, group=name, tick=tick, seconds=tick/10, n=len(speed),
                    mean_speed=safe_mean(speed), mean_initial_speed=safe_mean(init),
                    mean_delta_speed=safe_mean(speed-init),
                    p25=np.quantile(speed,.25) if len(speed) else None,
                    median=np.quantile(speed,.5) if len(speed) else None,
                    p75=np.quantile(speed,.75) if len(speed) else None)
    v0 = cars.v0.to_numpy()
    curve = []
    high = v0 >= HIGH
    populations = [('high',high,90), ('high_long', high&(cars.start_goal_distance.to_numpy()>=100),90)]
    if common3 is not None:
        populations.append(('high_common3s', high & cars.index.isin(common3),30))
    for name,selected,last in populations:
        curve.append(describe(v0[selected], name, 0, v0[selected]))
        mask = selected[f['car']]
        for t in range(1,last+1):
            keep = mask & (f['tick']==t)
            curve.append(describe(f['speed'][keep], name, t, v0[f['car'][keep]]))
    return curve


def style(ax):
    ax.grid(axis='y', linestyle=':', linewidth=.75, color='#94A3B8', alpha=.6)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#BAC6D2')
    ax.tick_params(labelsize=9, length=3, color='#9DADBC')


def plot_speed(curves):
    fig, axes = plt.subplots(1,3, figsize=(12.5,4.4))
    curves = curves[curves.step==200000]
    for ax,(name, var, title) in zip(axes, [
            ('high','mean_speed','Mean speed while active (m/s)'),
            ('high','n','First lives contributing'),
            ('high_common3s','mean_delta_speed','Same cars: speed change (m/s)')]):
        for route,color in COLORS.items():
            g = curves[(curves.group == name) & (curves.model==route)]
            ax.plot(g.seconds,g[var],label=route, color=color, linewidth=2.1)
        ax.set_title(title, fontsize=11, loc='left', pad=10)
        ax.set_xlabel('Elapsed time (s)', fontsize=10)
        ax.set_xlim(0,3 if name=='high_common3s' else 9)
        style(ax)
    axes[0].legend(frameon=False,fontsize=9)
    axes[-1].axhline(0,color='#707A84',lw=.75)
    n=curves[(curves.group=='high_common3s')&(curves.tick==0)].n.iloc[0]
    fig.suptitle('High-speed starts (≥15 m/s) at 200K', x=.05, y=.99, ha='left', fontsize=14, fontweight='bold')
    fig.text(.05,.025,f'Left and center: cars exit at first-life end. Right: {n} matched vehicles observed for ≥3 s under all three policies.',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.96), w_pad=2)
    fig.savefig(FIG/'05_high_speed.png', dpi=185, bbox_inches='tight')
    plt.close(fig)


def plot_references(by_dist):
    data = by_dist[(by_dist.step==200000)&by_dist.band.isin(PANEL)].set_index(['model','band'])
    fig,axes = plt.subplots(1,3,figsize=(13.5,4.5))
    for j,(key,description) in enumerate([('mean_v_ref','Mean reference speed (m/s)'),
                                          ('positive_cap_hit_rate','Positive cap reached (%)')]):
        for pos,(model,color) in enumerate(COLORS.items()):
            y = np.asarray([data.at[(model,k),key] for k in PANEL])
            axes[j].bar(np.arange(len(PANEL))+(pos-1)*.24, y*(100 if j else 1), width=.225,
                        color=color,label=model)
        axes[j].set_xticks(np.arange(len(PANEL)),DISPLAY)
        axes[j].set_xlabel('Initial goal distance (m)')
        axes[j].set_title(description,loc='left',fontsize=11,pad=10)
        style(axes[j])
    axes[0].legend(frameon=False,fontsize=9)
    labels=['Free road','Curvature','Lead vehicle','Tie']
    bottom=np.zeros(3)
    for key,name,color in zip(('free','curve','lead','curve_lead_tie'),labels,
                              ('#2A7796','#E4BC68','#B95E4B','#9D9CAB')):
        y = np.array([100*data.at[(model,'all'),'limit_'+key] for model in COLORS])
        axes[2].bar(np.arange(3),y,width=.65,bottom=bottom,color=color,label=name)
        bottom+=y
    axes[2].set_xticks(np.arange(3),list(COLORS))
    axes[2].set_ylim(0,120)
    axes[2].set_yticks([0,25,50,75,100])
    axes[2].legend(frameon=False,ncol=2,fontsize=8,loc='upper center')
    axes[2].set_title('Binding speed limit, all frames (%)',loc='left',fontsize=11,pad=10)
    style(axes[2])
    fig.suptitle('Reference speeds and progress caps at 200K',x=.05,y=.99,ha='left',fontsize=14,fontweight='bold')
    fig.text(.05,.02,'Frame weighted. C_v4 uses the DDR-v3 formula on the matched trajectory replay. Positive cap excludes zero-speed blocks.',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.96), w_pad=2)
    fig.savefig(FIG/'07_references.png',dpi=185,bbox_inches='tight')
    plt.close(fig)


def write_report(details, curves, match, common):
    allcars = details[(details.step==200000)&(details.band=='all')].set_index('model')
    same3 = curves[(curves.step==200000)&(curves.group=='high_common3s')&(curves.tick==30)].set_index('model')
    n = len(match)
    text = [
        '### 高速起步与参考速度',
        '',
        f'C_v4@200K 补录逐帧运动量后，按场景和车辆 ID 对齐 {n} 辆。'
        f'到达、碰撞、出界及超时一致 {int(match.result_match.sum())}/{n}，'
        f'首生步数一致 {int(match.episode_length_match.sum())}/{n}，两项均一致 {int(match.outcome_and_length_match.sum())}/{n}。'
        f'末端余距最大绝对差 {match.abs_end_goal_distance_diff.max():.3f} m。'
        '历史成绩始终用归档逐车表。下表的 C_v4 只采用本次补录轨迹，按同一帧的速度快照重算 DDR-v3。'
        '冻结 PPO 的历史结果未保存完整逐帧运动及动作，未再仿真。',
        '',
        f'高速起步取首生初速 ≥{HIGH} m/s，共 {int(allcars.at["C_v4","n_high"])} 辆。'
        '主动减速按首秒平均纵向动作小于零、且速度大小下降至少 0.5 m/s 计。'
        '首生不足一秒时取完整首生，另列满一秒及全程无事故且满一秒两种子集。'
        '该定义衡量控制方向和车辆响应，无法单独判定减速是否必要。',
        '',
        '| 200K | 高速主动减速 | 满 1 s | 无事故且满 1 s | 高速首秒平均加速度 m/s² | 高速前 3 s 均速 m/s | 同车 3 s 速度变化 m/s |',
        '|---|---:|---:|---:|---:|---:|---:|'
    ]
    for model in COLORS:
        x = allcars.loc[model]
        text.append(f'| {model} | {int(x.high_active_decel_n)}/{int(x.n_high)} ({x.high_active_decel_rate:.1%}) | '
                    f'{x.high_complete_1s_decel_rate:.1%} (n={int(x.high_complete_1s_n)}) | '
                    f'{x.high_clean_complete_1s_decel_rate:.1%} (n={int(x.high_clean_complete_1s_n)}) | '
                    f'{x.high_mean_accel_first_1s:+.2f} | {x.high_mean_speed_first_3s:.2f} | '
                    f'{same3.at[model,"mean_delta_speed"]:+.2f} |')
    b = allcars.loc['C_v4']
    changes = [f'{r} {(allcars.at[r,"high_active_decel_rate"] - b.high_active_decel_rate)*100:+.1f}'
               for r in ROUTES]
    text.extend([
        '',
        f'相对 C_v4，高速主动减速率变化为 {changes[0]}、{changes[1]} 个百分点。'
        f'同车速度变化只比较三种策略下均能观察 3 秒的 {len(common)} 辆高速起步车辆。'
        '曲线中结束的车辆按真实生命周期退出，未补零。首秒加速度取原生有符号纵向加速度的时间均值，再按车等权。',
        '',
        '![高速起步及同车速度变化](figures/05_high_speed.png)',
        '',
        '| 200K 全车有效帧 | 实际参考均速 m/s | 自由路 / 弯道 / 前车 / 后两者并列 | 正向进展封顶 | 零上限阻断 | 纵向动作饱和 | 单车速度惩罚累计均值 |',
        '|---|---:|---|---:|---:|---:|---:|'
    ])
    for model in COLORS:
        x = allcars.loc[model]
        text.append(f'| {model} | {x.mean_v_ref:.2f} | {x.limit_free:.1%} / {x.limit_curve:.1%} / '
                    f'{x.limit_lead:.1%} / {x.limit_curve_lead_tie:.1%} | {x.positive_cap_hit_rate:.1%} | '
                    f'{x.zero_cap_blocked_rate:.1%} | {x.long_action_saturation:.1%} | {x.speed_reward_per_life:.4f} |')
    text.extend([
        '',
        '弯道与前车参考值在原生函数中已按自由道路速度截顶。等于自由道路上限时归为自由路，低于该上限时才区分弯道、前车或两者并列。'
        '正向封顶指原始进展达到正上限；上限为零且原始进展为正的帧单列为零上限阻断。纵向饱和取动作绝对值超过 0.95。'
        '各比例按首生有效帧计，速度惩罚按车累计后取平均。',
        '',
        '![实际限速因素及正向进展上限](figures/07_references.png)',
        '',
        '分距离的首秒加速度、首三秒速度、10/15/20/25 m/s 超速帧比例、各类限速、累计速度惩罚和动作饱和度见 '
        '[逐帧分层表](analysis/frame_by_distance.csv)。另附[参考速度分布](analysis/reference_distributions.csv)与'
        '[高速起步每帧在场样本数](analysis/initial_speed_curves.csv)。',
    ])
    (OUT/'frame_diagnostics.md').write_text('\n'.join(text)+'\n')


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    old, _ = read('C_v4')
    ppo, _ = read('2B-PPO')
    paired_inputs(old, ppo)
    datasets = [('C_v4',200000)] + [(r,s) for r in ROUTES for s in STEPS]
    trajectories = {}
    rows, refs, profiles = [], [], []
    common = old.index[old.v0 >= HIGH]
    for model, step in datasets:
        cars, frames = read_fixed(model,step,old)
        if model == 'C_v4':
            match = compare_replay(cars,old)
        motion, dist = frame_diagnostics(cars,frames,model,step)
        rows.extend(motion)
        refs.extend(dist)
        if step==200000:
            common = common.intersection(cars.index[(cars.episode_length>=30)&(cars.v0>=HIGH)])
            trajectories[model] = cars,frames
        else:
            profiles.extend(evolution(cars,frames,model,step,None))
    for model, (cars,frames) in trajectories.items():
        profiles.extend(evolution(cars,frames,model,200000,common))
    details = pd.DataFrame(rows + ppo_summary(ppo))
    curves = pd.DataFrame(profiles)
    details.to_csv(OUT/'frame_by_distance.csv',index=False)
    curves.to_csv(OUT/'initial_speed_curves.csv',index=False)
    pd.DataFrame(refs).to_csv(OUT/'reference_distributions.csv',index=False)
    plot_speed(curves)
    plot_references(details)
    write_report(details,curves,match,common)
    print(f'Fixed cohort diagnostics, {len(common)} high-speed vehicles with common 3-second windows. '
          f'C_v4 trace alignment {int(match.outcome_and_length_match.sum())}/{len(match)}.',flush=True)


if __name__ == '__main__':
    main()
