"""CPU summaries from actual branch logs. No checkpoint or simulator required."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from driving_tables import table

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
GROUPS='RDABC'
def read(path):
    return json.loads(path.read_text())
def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def summarize(partial=False):
    metrics,resources,gradients=[],[],[]
    for g in GROUPS:
        path=ROOT/g/'logs'
        if partial and not (path/'complete.json').exists():
            continue
        end=read(path/'complete.json')
        src=end['initial_counts']
        assert end['new_updates']==end['total_world_steps']-src['total_world_steps']==50000
        assert end['readout_updates']==(0 if g=='R' else 50000)
        pid=end['pid_totals']
        base=src['pid_totals']
        n=pid['n']-base['n']
        assert n==50000
        active=pid['active']-base['active']
        assert 0<=active<=n
        data=lines(path/'training.jsonl')
        schedule={j['gradient_updates']:j for j in data if j['gradient_updates']%2000==0}
        st=lines(path/'m1.jsonl')
        assert sorted(schedule)==[r['step'] for r in st]==list(range(252000,300001,2000))
        rows=[]
        b=read(ROOT/g/'configs/calibration.json')['b_P']
        for r in st:
            j=schedule[r['step']]
            empirical=j['empirical']
            m=j['metrics']
            lam=empirical['lambda_eff']
            if g=='R':
                r.update(after_clip=min(20.,r['grad_norm']),p_obs=empirical['p_obs'],d_k=empirical['d_k'],
                         budget=b*empirical['d_k'],b_P=b,reward_applied=r['g_R']/(1+lam),
                         safety_applied=r['g_effective'])
            assert r['lambda_eff']==lam
            for key in ['cos_temporal','cos_reward_full_stop','cos_safety_full_stop','cos_selected']:
                if r.get(key) is not None:
                    r[key]=np.clip(r[key],-1.,1.)
                    r[key.replace('cos_','angle_deg_')]=np.rad2deg(np.arccos(r[key]))
            r.update(model=g,q_obs=empirical['q_obs'],pred_Q=m['pred_Q'],pred_P=m.get('pred_P'),
                     p_clean_actor=m['cost_batch']*b,clip_rate=float(r['grad_norm']>20),
                     constraint_error=empirical['p_obs']-r['budget'],
                     weighted_ratio=r['safety_applied']/r['reward_applied'] if r['reward_applied'] else None,
                     **{k:m.get(k) for k in ('rd_mse','rd_ce','J_D','J_T','J_P','pi_loss','pi_entropy','total_loss')})
            rows.append(r)
        gradients.extend(rows)
        means=pd.DataFrame(rows).mean(numeric_only=True).to_dict()
        means.pop('step')
        feedback=lines(path/'feedback.jsonl')
        new=sum(f['new_vehicles'] for f in feedback)
        assert new==end['mc']['completed']-src['mc']['completed']
        metrics.append(dict(**means,model=g,samples=len(st),active_updates=active,active_fraction=active/n,
            mean_lambda=(pid['sum_lam']-base['sum_lam'])/n,peak_lambda=max(x['lambda_eff'] for x in feedback),
            over_budget_fraction=(pid['violations']-base['violations'])/n,
            actual_completed_accident_rate=sum(f['new_rate']*f['new_vehicles'] for f in feedback)/new,
            actual_completed_mean_cost=sum(f['new_q']*f['new_vehicles'] for f in feedback)/new))
        sec=end['train_seconds']
        resources.append(dict(model=g,updates=n,world_steps=end['total_world_steps']-src['total_world_steps'],
            agent_interactions=end['agent_transitions']-src['agent_transitions'],
            completed_vehicles=new,first_life_transitions=end['replay_committed_transitions']-src['replay_committed_transitions'],
            readout_updates=end['readout_updates'],readout_seconds=end['readout_seconds'],train_seconds=sec,
            updates_per_second=n/sec,peak_allocated_gib=end['peak_gpu_bytes']/2**30,eval_seconds=end['eval_seconds'],
            gpu_wall_hours=(sec+end['eval_seconds'])/3600))
    for name,items in [('gradients',gradients),('mechanism',metrics),('resources',resources)]:
        if items:
            pd.DataFrame(items).to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
    if partial:
        return
    assert len(gradients)==125 and len(metrics)==5
    plot(pd.DataFrame(gradients))
    return pd.DataFrame(metrics).set_index('model'),pd.DataFrame(resources).set_index('model')


def plot(data):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'axes.unicode_minus':False})
    fig,axes=plt.subplots(2,2,figsize=(10,6.4),constrained_layout=True)
    colors=dict(R='#6c757d',D='#1559a3',A='#ce531b',B='#258456',C='#885898')
    for ax,(key,label,en) in zip(axes.flat,[('lambda_eff','实际安全乘子','Effective multiplier'),
        ('safety_applied','实际加权安全梯度范数','Weighted safety norm'),
        ('reward_temporal','收益跨步梯度范数','Reward gradient difference'),
        ('safety_temporal','风险跨步梯度范数','Risk gradient difference')]):
        for g in GROUPS:
            df=data[data.model==g]
            if df[key].notna().any():
                ax.plot(df.step/1000,df[key],label=g,lw=1.4,color=colors[g])
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlabel('累计更新（千次）' if font.exists() else 'Updates (K)')
        ax.set_ylabel(label if font.exists() else en)
        ax.grid(axis='y',color='.9')
    axes[0,0].legend(ncol=5,fontsize=8,frameon=False,handlelength=1.4)
    fig.savefig(ROOT/'figures/gradients.png',dpi=160)
    plt.close(fig)


def describe(m,r):
    st=read(ROOT/'reports/short_test.json')
    init=read(ROOT/'reports/initial_readout.json')
    shared=read(ROOT/'shared/evaluations/250000/default_actor.json')
    return '\n\n'.join([
        '## 反传与真实安全反馈',
        '各组固定 250K 父存档中的事故概率尺度 b_P = '+str(st['b_P'])+'。PID 按新完结首生车刷新最近 2,048 辆反馈。'
        '实测事故率与物理预算 b_P × d_k 在下表按 25 次诊断时点等权平均。新完结车事故率仅按本段新提交的完整轨迹计。'
        '激活比例与平均乘子从每次在线更新的累计计数减去 250K 起点计数得到。',
        table(['组','激活次数 / 50K','平均 λ','峰值 λ','反馈事故率','预算','新完结车事故率','超预算更新比例'],(
            (g,f'{int(x.active_updates):,} ({x.active_fraction:.2%})',f'{x.mean_lambda:.5f}',f'{x.peak_lambda:.5f}',
             f'{x.p_obs:.2%}',f'{x.budget:.2%}',f'{x.actual_completed_accident_rate:.2%}',f'{x.over_budget_fraction:.2%}')
             for g,x in m.iterrows())),
        '每 2K 在同一个真实批次比较 full 与 stop，方向统一取负损失梯度。ΔR 和 ΔP 为各自 full 减 stop 的向量。'
        '风险按 b_P 归一化，未乘 λ。夹角按每次余弦转角度后平均，零向量记缺失。'
        '实际加权安全范数计入 λ/(1+λ)。跨步安全增量只有 C、D 实际启用，A、B 的潜在增量仅作诊断。',
        table(['组','‖ΔR‖','‖ΔP‖','收益 full/stop 角度','安全 full/stop 角度','ΔR/ΔP 角度','实际加权跨步安全范数'],(
            (g,f'{x.reward_temporal:.5f}',f'{x.safety_temporal:.5f}',f'{x.angle_deg_reward_full_stop:.1f}°',
             f'{x.angle_deg_safety_full_stop:.1f}°',f'{x.angle_deg_temporal:.1f}°',f'{x.safety_temporal_applied:.5f}')
             for g,x in m.iterrows() if g!='R')),
        table(['组','实际收益范数','实际安全范数','合成裁剪前','裁剪后','Adam 位移','RunningScale','累计成本 Q 均值'],(
            (g,f'{x.reward_applied:.5f}',f'{x.safety_applied:.5f}',f'{x.grad_norm:.5f}',f'{x.after_clip:.5f}',
             f'{x.adam_step:.5f}',f'{x.scale:.3f}',f'{x.pred_Q:.4f}') for g,x in m.iterrows())),
        'R 使用未展开的原更新，裁剪后范数由 20 的裁剪上限及实测裁剪前范数还原。'
        '累计 Q 是同一成员 PᵢMᵢ 的五头均值，在各自训练状态与当前动作上计算，与真实首生起点的反馈范围不同。'
        '梯度曲线是训练期间的描述统计，各节点有时间相关性。',
        '![训练中的安全反馈与梯度](figures/gradients.png)',
        '## 实现、短测与计算量',
        '使用 Seed 1、单卡、原生 WOMD 10,000 张训练图、Classic 动力学、90 步、16 个并行场景。'
        '所有组只恢复 C_v10/shared/checkpoints/resume_250k.pt，保留 100 万行在线 Replay、近期 20 万行与全池各采 128、原偏好、'
        '任务监督队列、目标网络、Adam、PID 窗口、在途车辆和随机流。各组只隔离 P/M 的 TD 和完整首生监督到共享表征的反传。'
        '即时事故监督仍保留。任务与过程价值沿用原 93 类任务与过程双通道。',
        'R 使用 V10-I 原有局部更新。A 至 D 从实际观测编码重新起步，共享高斯重参数化噪声与当前 Actor。A 双侧断开动力学跨步梯度，'
        'B 只开收益，C 只开首次事故风险，D 两者全开。stop 只截断后继隐状态，保留事件权重及各步策略参数的直接梯度。'
        '过程按 0.95 折扣并在事故后继续，任务按 0.99 折扣且原首生幅度只乘一次。'
        '首次事故概率不折扣，同帧事故到达计事故。累计成本仍按 0.997 学习，仅用于辅助监督和诊断。'
        '单条隐状态路径以事件概率给后续项加权，不能精确表达各事件条件下不同的后继分布。'
        '每次只用局部过程和任务价值更新一次 RunningScale，熵只在起点加入。'
        '读出独立更新后在 Actor 阶段冻结，想象轨迹不进入 Replay、PID 或 Critic 标签。',
        f"短测中 A–D 各项前向与损失最大绝对差分别为 {st['max_abs_values']:.2g} 和 {st['max_abs_loss']:.2g}。"
        f"测试乘子 {st['test_lambda']} 下，裁剪前 g_D−g_B−g_C+g_A 最大绝对值 {st['max_abs_gradient_interaction']:.3g}，"
        f"收益与风险路径差分范数 {st['reward_path']:.5f}、{st['risk_path']:.5f}。零乘子对照最大差 {st['lambda_zero_max_abs']:.2g}。"
        f"恢复后下一批观测和原生动作一致，更新后权重最大差 {st['resume_max_abs_weights']:.2g}。"
        'H0 局部对照已复用同一次抽头，避免第二次随机抽样造成假差异。手算事件、末步边界、监督隔离与 Actor 参数边界通过。'
        '详见[短测](reports/short_test.json)。',
        f"公共读出对 {init['complete_lives']:,} 条完整首生轨迹按训练地图拆分，仅用 {init['train_frames']:,} 个拟合帧。"
        f"两个独立读出合用一个 Adam，预拟合 {init['offline_updates']:,} 次，合计 {init['total_seconds']:.2f} 秒。"
        f"训练池内部留出 {init['heldout_frames']:,} 帧，过程 MAE {init['drive_mae']:.5f}，事故 Brier {init['incident']['brier']:.5f}，"
        f"当步无事故到达 Brier {init['safe_goal']['brier']:.5f}。这些地图仅相对于读出预拟合留出。"
        '在线读出仅使用真实批次的当步标签。两个读出均不反传到主模型。详情见[读出初始化](reports/initial_readout.json)。',
        table(['组','正式更新 / 世界步','车辆交互','提交首生转移','读出更新','读出秒','训练秒','评估秒','更新/秒','峰值 GiB'],(
            (g,f'{int(x.updates):,} / {int(x.world_steps):,}',f'{int(x.agent_interactions):,}',f'{int(x.first_life_transitions):,}',
             f'{int(x.readout_updates):,}',f'{x.readout_seconds:.1f}',f'{x.train_seconds:.1f}',f'{x.eval_seconds:.1f}',
             f'{x.updates_per_second:.2f}',f'{x.peak_allocated_gib:.2f}') for g,x in r.iterrows())),
        f"本轮合计 {int(r.updates.sum()):,} 次正式在线更新、{int(r.agent_interactions.sum()):,} 条全车交互，"
        f"提交 {int(r.first_life_transitions.sum()):,} 条首生转移。单卡训练累计 {r.train_seconds.sum()/3600:.3f} 小时，"
        f"各组评估累计 {r.eval_seconds.sum()/60:.2f} 分钟，另有公共评估进程内用时 {shared['elapsed_seconds']:.1f} 秒。"
        '训练用时含存档与诊断，读出秒为其中的 CUDA 事件区间。峰值按训练进程 Torch 分配统计。'
        '各组共享同一台机器，运行期间存在其他 GPU 作业，耗时差不能单独归因于算法。'
        '精确评估权重按更新号存档，续训状态在每批 16 次更新结束后保存。',
        '[逐次梯度](analysis/gradients.csv) · [分支机制](analysis/mechanism.csv) · [资源统计](analysis/resources.csv) · [运行与恢复说明](RUN.md)'
    ])

if __name__=='__main__':
    import sys
    summarize(partial='--partial' in sys.argv)
