"""CPU summaries of the C/D default shared Actor's own fixed-cohort decisions."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EPS = 1e-6
NAMES = {'all':'全部有效状态', 'initial':'初始', 'short':'<50 m', 'middle':'50–100 m',
         'long':'≥100 m', 'near':'首次接近'}
plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'], 'axes.unicode_minus': False,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'figure.dpi': 120, 'savefig.dpi': 160})


def read(path):
    with np.load(path) as z:
        df = pd.DataFrame({k:z[k] for k in z.files if k != 'probs'})
        if 'probs' not in z:
            return df, None
        p = z['probs'].astype(np.float64)
    if not (np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-6)):
        raise ValueError(f'Invalid predictive distribution in {path}')
    df[['p_collision','p_offroad','p_timeout']] = p[:,90:]
    df['p_safe'] = p[:,:90].sum(1)
    df['expected_k'] = (p[:,:90] @ np.arange(1,91)) / df.p_safe.where(df.p_safe > EPS)
    df['actual_k'] = df.true_class.where(df.safe_success)
    return df, p


def measure(df, probs, group, step, summary, bins, times):
    d = df.start_goal_distance
    subsets = dict(all=d.notna(), initial=df.tick==0, short=d<50, middle=(d>=50)&(d<100),
                   long=d>=100, near=df.first_near)
    for name, mask in subsets.items():
        x = df[mask]
        ids = dict(group=group, step=step, subset=name)
        e = x.score - x.true_score
        stat = dict(**ids, n=len(x), vehicles=x.groupby(['scenario_id','track_id']).ngroups,
                    safe_states=int(x.safe_success.sum()), actual_rate=x.safe_success.mean(),
                    score=x.score.mean(), true_score=x.true_score.mean(),
                    mae_score=e.abs().mean(), mse_score=(e**2).mean(), bias_score=e.mean())
        summary.append(stat)
        if probs is None:
            continue
        k_error = x.expected_k - x.actual_k
        stat.update(p_safe=x.p_safe.mean(), brier=((x.p_safe-x.safe_success)**2).mean(),
                    near_zero_n=int((x.p_safe<=EPS).sum()), near_zero_safe_n=int(((x.p_safe<=EPS)&x.safe_success).sum()),
                    n_time=k_error.count(), actual_steps=x.actual_k[k_error.notna()].mean(),
                    expected_steps=x.expected_k[k_error.notna()].mean(),
                    mae_steps=k_error.abs().mean(), bias_steps=k_error.mean(),
                    corr_steps=x.expected_k.corr(x.actual_k)
                    if x.actual_k[k_error.notna()].nunique()>1 and x.expected_k[k_error.notna()].nunique()>1 else np.nan)
        band = np.minimum(9, (10*x.p_safe).astype(int))
        for b in range(10):
            sample = x[band==b]
            bins.append(dict(**ids, low=b/10, high=(b+1)/10, n=len(sample),
                             predicted=sample.p_safe.mean(), n_safe=sample.safe_success.sum(),
                             observed=sample.safe_success.mean()))
        # Unconditional mass per valid action, including zero arrival mass for failures.
        if len(x):
            mass = probs[mask.to_numpy(),:90].mean(0)
            observed = np.bincount(x.true_class, minlength=94)[1:91]
            for k in range(1,91):
                times.append(dict(**ids, k=k, n=len(x), predicted=mass[k-1],
                                  n_arrivals=observed[k-1], observed=observed[k-1]/len(x)))


def figures(bins, times):
    panels = [('all','全部有效状态'), ('initial','初始状态'), ('near','首次接近终点')]
    styles = {200000:'#2670ac', 300000:'#d06030'}
    fig, axes = plt.subplots(1,3,figsize=(11,3.9),layout='constrained')
    for ax, (subset,title) in zip(axes, panels):
        ax.plot([0,1],[0,1],'--',color='#84939a',lw=1.2)
        for step, group in bins[(bins.subset==subset)&(bins.n>0)].groupby('step'):
            ax.plot(group.predicted, group.observed, 'o-', ms=4, label=f'{step//1000}K', color=styles[step])
        ax.set(title=title, xlabel='平均预测概率', xlim=(-.02,1.02), ylim=(-.02,1.02))
        ax.grid(alpha=.15)
    axes[0].set_ylabel('实际无事故到达率')
    axes[0].legend()
    fig.suptitle('D 组默认策略 · 无事故到达概率校准', fontsize=15)
    fig.savefig(ROOT/'figures/task_calibration.png')
    plt.close(fig)
    steps = sorted(times.step.unique())
    fig, axes = plt.subplots(len(steps),2,figsize=(10,3.1*len(steps)+.5),squeeze=False,layout='constrained')
    for pair,step in zip(axes,steps):
        for ax, (subset, title) in zip(pair, panels[:2]):
            series = times[(times.subset==subset)&(times.step==step)]
            ax.plot(series.k, 100*series.observed, label='实际', color='#27415a')
            ax.plot(series.k, 100*series.predicted, label='预测', color=styles[step])
            ax.set(title=f'{step//1000}K · {title}', xlabel='从当前动作起的步数 k', ylabel='在第 k 步无事故到达 (%)')
            ax.legend()
    fig.suptitle('D 组默认策略 · 安全到达时间分布（含失败样本）', fontsize=14)
    fig.savefig(ROOT/'figures/arrival_time.png')
    plt.close(fig)


def examples(df, step):
    df = df.copy()
    df['life'] = (df.tick==0).cumsum()
    first = df[df.tick==0].copy()
    first['n'] = first.life.map(df.groupby('life').size())
    d = first.start_goal_distance
    cases = {'长距离成功':(d>=100)&first.safe_success, '长距离无事故超时':(d>=100)&(first.true_class==93),
             '短距离成功':(d<50)&first.safe_success, '事故失败':first.true_class.isin([91,92])}
    fig, axes = plt.subplots(2,2,figsize=(11,6.8),layout='constrained')
    examples = []
    for ax,(case, mask) in zip(axes.flat, cases.items()):
        pool = first[mask].sort_values(['n','scenario_id','track_id'])
        if pool.empty:
            ax.set_title(f'{case} · 无样本')
            continue
        item = pool.iloc[len(pool)//2]
        x = df[df.life==item.life].copy()
        x['case'], x['step'] = case, step
        examples.append(x)
        for k, label, color in [('p_safe','无事故到达','#087f65'),('p_collision','碰撞','#be403a'),
                                ('p_offroad','出界','#cd8e19'),('p_timeout','超时','#35639a')]:
            ax.plot(x.tick*.1, x[k], color=color, label=label, marker='.' if len(x)<8 else None)
        ax.set(title=f'{case} · 初距 {item.start_goal_distance:.1f} m · 车辆 {item.track_id}',
               xlabel='首生经过时间 (s)', ylabel='预测概率', ylim=(-.02,1.02))
        ax.grid(alpha=.15)
    axes[0,0].legend(ncol=2, fontsize=9)
    fig.suptitle(f'D 组 {step//1000}K · 截至首个决定性动作前的预测',fontsize=15)
    fig.savefig(ROOT/'figures/task_examples.png')
    plt.close(fig)
    pd.concat(examples).to_csv(ROOT/'analysis/task_examples.csv',index=False)


def before_decision(df, step):
    # Hold the same vehicles from 20 steps before resolution through the decisive action.
    starts = np.flatnonzero(df.tick == 0)
    ends = np.r_[starts[1:], len(df)]
    label = df.true_class.to_numpy()[starts]
    p = df.p_safe.to_numpy()
    records = []
    for name, mask in [('无事故到达',label<=90),('碰撞',label==91),('出界',label==92),('无事故超时',label==93)]:
        stop = ends[mask & (ends-starts>=20)]
        row = dict(step=step, outcome=name, eligible=len(stop), total=int(mask.sum()))
        for k in (20,10,5,1):
            row[f'before_{k}'] = p[stop-k].mean() if len(stop) else np.nan
        row['change_20_to_5'] = row['before_5'] - row['before_20']
        row['drop_rate_20_to_5'] = (p[stop-5]<p[stop-20]).mean() if len(stop) else np.nan
        records.append(row)
    return records


def report(summary, before):
    def num(x):
        return '—' if pd.isna(x) else f'{x:.4f}'

    lines = ['# 默认 Actor 的任务预测校准', '',
             '固定验证集，每行按决策状态等权。每车从首生开始，保留首次事故、到达或超时的动作前状态。事故与到达同帧按失败处理。'
             '初始行每车恰取一次。首次接近取从目标圈外出发后、首次动作前余距不超过 3 m 的有效状态，含起点已在 2–3 m 的车辆。'
             '距离组使用初距。各组采用自身确定性策略，状态分布可能不同，不能用这些误差直接归因候选排序变化。', '',
             '安全到达的真实得分为 0.99^(k−1)，失败为 0。只对 D 的无事故到达概率计算 Brier。', '',
             '|组|节点|范围|车数|状态数|真实得分|预测得分|得分 MAE|得分 MSE|真实到达率(无事故)|预测概率|Brier|',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary.itertuples():
        cols = [r.group,f'{r.step//1000}K',NAMES[r.subset],str(r.vehicles),str(r.n)]
        cols += [num(v) for v in (r.true_score,r.score,r.mae_score,r.mse_score,r.actual_rate,r.p_safe,r.brier)]
        lines.append('|'+'|'.join(cols)+'|')
    lines.extend(['', '![可靠性曲线](../figures/task_calibration.png)', '', '## D 组条件到达步数', '',
                  '仅在实际无事故到达且预测概率超过 1e-6 的样本上计算条件预期步数与真实步数的误差。'
                  '偏差为预测减真实。近零两列分别给出全部近零状态和其中实际安全到达的状态数。', '',
                  '|节点|范围|有效状态|近零|近零且成功|真实步数|条件预期步数|MAE|偏差|Pearson|',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for r in summary[summary.group=='D'].itertuples():
        cols = [f'{r.step//1000}K',NAMES[r.subset],str(int(r.n_time)),str(int(r.near_zero_n)),str(int(r.near_zero_safe_n))]
        cols += [num(v) for v in (r.actual_steps,r.expected_steps,r.mae_steps,r.bias_steps,r.corr_steps)]
        lines.append('|'+'|'.join(cols)+'|')
    lines.extend(['', '![时间分布](../figures/arrival_time.png)', '',
                  '分布图给出全部样本中的逐步无事故到达概率，失败样本贡献零。每类示例按有效状态数、场景 ID 和车辆 ID 升序取中间一条，不依预测结果挑选。', '',
                  '![典型终局](../figures/task_examples.png)', '', '## 决定性事件前的安全到达概率', '',
                  '每行固定同一批至少有 20 步决策的车辆，k=1 为首个决定性动作执行前。'
                  '下降占比指 k=5 时比 k=20 时概率低的车辆占比。短轨迹不进入此项，组间差异受初距和剩余时长影响，不能单独证明策略能提前规避事故。','',
                  '|节点|结局|符合条件/全部|k=20|k=10|k=5|k=1|5−20|下降占比|',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for r in before.itertuples():
        cols = [f'{r.step//1000}K',r.outcome, f'{r.eligible}/{r.total}']
        cols += [num(v) for v in (r.before_20,r.before_10,r.before_5,r.before_1,r.change_20_to_5,r.drop_rate_20_to_5)]
        lines.append('|'+'|'.join(cols)+'|')
    lines.extend(['', '[事件前概率](../analysis/failure_probability.csv) · [分组统计](../analysis/calibration.csv) · [概率分箱](../analysis/probability_bins.csv) · '
                  '[逐步分布](../analysis/time_distribution.csv) · [示例轨迹](../analysis/task_examples.csv)'])
    (ROOT/'reports/calibration.md').write_text('\n'.join(lines)+'\n')


def main():
    stats, bins, times, before = [], [], [], []
    for step in (200000,300000):
        for group in ('C','D'):
            source = ROOT/group/'evaluations'/str(step)
            if not (source/'default_actor.json').exists():
                continue
            df, p = read(source/'task_predictions.npz')
            measure(df, p, group, step, stats, bins, times)
            if group=='D':
                before.extend(before_decision(df, step))
                latest = (df, step)
    if not bins:
        raise SystemExit('No completed D evaluation yet')
    summary, bins, times, before = map(pd.DataFrame,(stats,bins,times,before))
    for name,table in [('calibration',summary),('probability_bins',bins),('time_distribution',times),('failure_probability',before)]:
        table.to_csv(ROOT/'analysis'/f'{name}.csv',index=False)
    figures(bins, times)
    examples(*latest)
    report(summary, before)
    print(summary[summary.subset=='all'][['group','step','n','mae_score','brier','mae_steps']].to_string(index=False))


if __name__ == '__main__':
    main()
