"""Build the Chinese C_v8 report from the completed Seed 1 records."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
REPORT=ROOT/'reports'

def make():
    fleet=pd.read_csv(OUT/'distance_strata.csv')
    fleet=fleet.query("cohort=='fixed' and scope=='all_agents'").set_index(['model','step','band']).sort_index()
    paired=pd.concat([pd.read_csv(OUT/name) for name in ('paired_comparisons.csv','paired_by_distance.csv')])
    paired=paired.query("cohort=='fixed' and scope=='all_agents'").set_index(['comparison','band']).sort_index()
    calib=pd.read_csv(OUT/'t123/calibration.csv').query("scope=='decision' and band=='long'").set_index(['group','step'])
    checks=json.loads((REPORT/'short_test.json').read_text())
    timing=pd.read_csv(OUT/'training_cost.csv').query("group!='D0'")
    main=paired.loc[('C@300K - D0@300K','≥100'),:]
    def diff(r):
        return f'{r.pp:+.2f} [{r.low:+.2f}, {r.high:+.2f}]'
    def f(m,k,b='all'):
        return fleet.loc[(m,k*1000,b),:]
    def compare(k,b):
        return diff(paired.loc[(k,b),:])
    c,d=f('C',300,'≥100'),f('D0',300,'≥100')
    evidence='区间支持提高' if main.low>0 else '区间支持下降' if main.high<0 else '区间含零，无法确定差异方向'
    lines=['# C_v8 全车共享策略自博弈实验','',
       f'**主要对照为 300K 长途无事故到达。** C {int(c.n_safe_success)}/272（{c.safe_success_rate:.2%}），D0 {int(d.n_safe_success)}/272（{d.safe_success_rate:.2%}）。C 救回 {int(main.rescue)} 辆、转失 {int(main.lost)} 辆，差 {diff(main)} 个百分点，{evidence}。','',
       f'全车 1,802 辆的安全到达差为 {compare("C@300K - D0@300K","all")} 个百分点。长途 200K 至 300K 变化之差为 {compare("C@change - D0@change","≥100")}，最后五个节点的平均差为 {compare("C@mean - D0@mean","≥100")} 个百分点。','',
       f'单次训练 Seed 1。共新增 {int(timing.updates.sum()):,} 次正式更新、{int(timing.world_steps.sum()):,} 个世界步、{int(timing.all_agent_steps.sum()):,} 个车辆转移。场景级 20,000 次配对 Bootstrap 的百分位 95% 区间只反映场景抽样，不估计跨 Seed 波动。','',
       '## 300K 预设目标','',
       '|模型|全车安全到达|长途安全到达|碰撞|出界|长途 ECE|长途 Brier|长途时间 MAE 步|全车变化 300K−200K|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
       '|目标|≥90%|≥85%|≤4.5%|≤3%|≤6%|≤0.09|≤3.5|≥−1 pp|']
    for g in ['D0','R','E','A','B','C']:
        row=f(g,300)
        q=calib.loc[(g,300000),:]
        delta=row.safe_success_rate-f(g,200).safe_success_rate
        lines.append(f'|{g}|{row.safe_success_rate:.2%}|{f(g,300,"≥100").safe_success_rate:.2%}|{row.collision_rate:.2%}|{row.offroad_rate:.2%}|{q.ece:.2%}|{q.brier:.4f}|{q.time_mae:.2f}|{100*delta:+.2f} pp|')
    lines+=['','目标仅用于对照，未参与停训、调参或选模。长途按首生初距 ≥100 m 定义，车辆安全到达按车计，长途概率校准按事故前全部有效决策帧计，时间误差只在实际安全到达样本中计算。','',
        '## 实现与可复现性','',
        'R、E、A、B 只读分叉自同一 C_v7-D@200K 完整存档，恢复在线与目标网络、两个优化器、RunningScale、首生池、监督队列、模拟器、采集状态、PID 及 RNG。C 从相同 Seed 和空 Replay 开始，其非任务模块与 D0 初始权重逐项对齐。所有分支保持 H=3、16 个并行世界、学习率 3e−4、批量 256、100 万行 Replay、近期 20 万行占 50%。奖励、任务、成本折扣依次为 0.95、0.99、0.997。所有受控车共享同一策略。','',
        '共享隐层和五个任务成员保持不变。C 每个成员输出四种结局和成功条件下的 90 个到达时间 logit。成功概率乘其条件分布后与三个失败类拼为 93 类，随后才进行集成。交叉熵按成员独立计算。真实失败只监督事件。剩余动作数为零的行先临时开放一个时间槽以免空 softmax，再屏蔽整行的贡献和梯度。第一次事故优先，末个合法动作计入。非终态只平移到达质量，折扣只用于从联合概率计算任务价值。','',
        'A 使用每动作 1/(N × 35.960484) 的直接结局权重，未二次归一。B 把任务 TD 当前端改为有梯度的真实编码，同时移除了该损失通过展开动力学的反传。E 仅将事故前过程项回传给 Actor 的梯度减半，前向总值和尺度不变，首次事故动作仍属事故前。三组分别与 R 比较。','',
        f'短测使用独立副本。D0 和 R 每次消费 {checks["resume"]["D"]["effective_states"]} 个有效决策，单步最大损失差 {checks["resume"]["max_loss_difference"]:.2g}，参数增量最大差 {checks["resume"]["max_delta_difference"]:.2g}。C 各头分解损失与联合负对数似然的最大绝对差 {max(checks["conditional_ce_errors_per_head"]):.3g}，E 的梯度向量恒等式最大误差 {checks["E_max_error"]:.3g}。','',
        '[短测记录](reports/short_test.json) · [原始配置](configs/experiment.json) · [预设比较](configs/driving_analysis.json) · [干预协议](configs/interventions.json) · [运行及恢复](RUN.md) · [逐节点驾驶结果](learning_curve.csv)','',
        '各组最终权重和完整状态保留在对应组内，例如 [C@300K](C/checkpoints/final.pt)、[C 完整状态](C/checkpoints/resume.pt)、[C@200K](C/checkpoints/resume_200k.pt) 和 [C@100K](C/checkpoints/resume_100k.pt)。旧 D0 存档保持只读。']
    lines+=['','**阅读结论。** 固定集主比较支持 C 改善长途驾驶，但全车碰撞率升高，两个复评集的长途差值区间均含零。A 的五节点平均无事故到达率最高，B 达到八项目标中的七项。局部和跨步梯度尚未在同幅真实动作干预中显示稳定收益，建议暂缓正式 SuperMimic 训练。详见[逐项研究判断](#逐项研究判断)。','',
            'D0 是 C_v7-D 历史轨迹，R 是原样恢复，A 为固定长度监督，B 为真实状态任务 TD，E 为首次事故前过程梯度减半，C 为四类结局和条件到达时间分布。所有模型均只评价首生。训练以整组为单位单卡串行，补评与只读探针使用独立进程。']
    fragments=['driving','training','t123','INTERVENTIONS','t7']
    for frag in fragments:
        if frag=='INTERVENTIONS':
            lines+=['','## 同场景车辆与候选动作干预']
        lines+=['',(REPORT/f'{frag}.md').read_text().strip()]
    verdict=REPORT/'conclusions.md'
    if verdict.is_file():
        lines+=['',verdict.read_text().strip()]
    text='\n'.join(lines)+'\n'
    target=ROOT/'REPORT_CV8.md'
    temp=target.with_suffix('.md.tmp')
    temp.write_text(text)
    temp.replace(target)
    print(target)
if __name__=='__main__': make()
