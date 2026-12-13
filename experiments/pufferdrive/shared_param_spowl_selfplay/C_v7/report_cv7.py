"""Render only observed outcomes, clustered contrasts and logged training costs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
BANDS=['<25','25–50','50–100','100–150','150–200','≥200']
SCOPES=['all_agents','target_all','target_outside']
TITLES=['全车 1,802 辆','指定目标车 256 辆','圈外指定目标车 224 辆']

def read(file):
    return pd.read_csv(OUT/(file+'.csv'))

def table(cols,rows):
    header=cols.split('|')
    lines=['|'+cols+'|','|'+'|'.join(['---']+['---:']*(len(header)-1))+'|']
    for row in rows:
        assert len(row)==len(header),row
        lines.append('|'+'|'.join(map(str,row))+'|')
    return '\n'.join(lines)

def metric(r,k='safe_success'):
    return f'{r[k+"_delta"]:+.2f} [{r[k+"_low"]:+.2f}, {r[k+"_high"]:+.2f}]'

def text(r):
    return '区间支持提高' if r.low>0 else '区间支持下降' if r.high<0 else '区间含零，方向未定'

def pct(x):
    return f'{x:.2%}' if pd.notna(x) else '—'

def signs(x):
    return f'{x:+g}'

def rr(x):
    return f'{x:.4f}' if pd.notna(x) else '—'

def elapsed(sec):
    sec=round(sec)
    return f'{sec//3600}:{sec//60%60:02d}:{sec%60:02d}'

def fleet_table(df):
    return table('组别|无事故到达|到达|碰撞|出界|超时|碰撞/km|出界/km|均速 m/s|完成度|未进3m超时|进3m后超时|2–3m超时|长停|末余距 m',
                 ([r.label,f'{r.n_safe_success} ({r.safe_success_rate:.2%})',pct(r.success_rate),pct(r.collision_rate),
                   pct(r.offroad_rate),pct(r.timeout_rate),f'{r.collision_per_km:.2f}',f'{r.offroad_per_km:.2f}',
                   f'{r.average_speed_legacy:.2f}',pct(r.route_completion),r.n_timeout_never_3m,r.n_timeout_after_3m,
                   r.n_timeout_2_3m,pct(r.long_stationary_rate),f'{r.end_goal_distance:.2f}']
                  for r in df.itertuples()))

def main():
    curve=pd.read_csv(ROOT/'learning_curve.csv')
    pair=read('paired_comparisons')
    dist=read('distance_strata')
    by=read('paired_by_distance')
    fixed=curve[curve.scope=='all_agents'].set_index('label',drop=False)
    p=pair[(pair.cohort=='fixed')&(pair.scope=='all_agents')].set_index('comparison')
    lengths=dist[(dist.cohort=='fixed')&(dist.scope=='all_agents')].set_index(['label','band'])
    diff=by[by.cohort=='fixed'].set_index(['comparison','band'])
    shifts=['A@200K - Global@200K','B@200K - A@200K','C@200K - B@200K','D@200K - C@200K',
            'R@200K - S@200K','R@200K - Global@200K']
    extra=['D@300K - C@300K','D@mean - C@mean']
    duration=[f'{g}@200K - {g}@100K' for g in ['Global',*'ABCDRS']]+[f'{g}@300K - {g}@200K' for g in 'CD']
    main_rows=['Global@100K','Global@200K']+[f'{g}@200K' for g in 'ABCDRS']+['C@300K','D@300K','2B-PPO']
    all_controls=shifts+extra
    assert len(fixed)==51 and all(k in p.index for k in all_controls+duration)
    d,c=fixed.loc['D@200K'],fixed.loc['C@200K']
    late=read('late_mean').query('scope=="all_agents"').set_index('model')
    prices=read('training_cost')
    assert prices.updates.sum()==1200000
    windows=read('training_windows')
    calib=read('calibration').set_index(['group','step','subset'])
    costs=read('supervision')
    ranking={k:json.loads((OUT/f'ranking/{k}/summary.json').read_text()) for k in (200000,300000)}
    def summary(k):
        return ranking[k]['strata']['all']['metrics']
    def vote(row):
        return '提高' if row.low>0 else '下降' if row.high<0 else '无法确定方向'
    r0=p.loc[shifts[3]]
    lines=[]
    add=lines.append
    add('# C_v7 全车自博弈 · 安全到达时间分布')
    add(f'**主要比较固定在 200K。** D 组无事故到达 {d.n_safe_success}/1,802（{pct(d.safe_success_rate)}），C 组 {c.n_safe_success}/1,802（{pct(c.safe_success_rate)}）。D 减 C 为 {metric(r0)} 个百分点，{text(r0)}。两组都从空池开始。')
    add(f'**相对 C_v6 Global@200K，D 净增 344 辆无事故到达，差 {metric(p.loc["D@200K - Global@200K"])} 个百分点。** 其中长途净增 124 辆。六组最高记录是 D@150K 的 1,653/1,802（91.73%），仅作描述。主要参考权重为 [D@200K](D/checkpoints/step-00200000.pt)，对应[完整存档](D/checkpoints/resume_200k.pt)。')
    add('增量最大的是相同任务折扣下的完整轨迹结局监督。C 相对 B 在 200K 净增 270 辆，其中 186 辆来自初距至少 100 m 的任务。D 相对 C 的额外收益集中在中短距离，两个复评集的配对区间都覆盖零。')
    add(f'**持续训练。** 200K 至 300K 五个节点，C 均值 {pct(late.loc["C"].safe_success_rate)}，D 均值 {pct(late.loc["D"].safe_success_rate)}。配对差为 {metric(p.loc[extra[1]])} 个百分点。D 自身 300K 减 200K 为 {metric(p.loc[duration[-1]])} 个百分点。')
    add('**任务预测。** '+f'200K 默认策略轨迹上，C 和 D 的任务得分 MAE 分别为 {calib.loc[("C",200000,"all")].mae_score:.4f} 和 {calib.loc[("D",200000,"all")].mae_score:.4f}。共同快照的可区分动作对上，C 和 D 排序一致率分别为 {pct(summary(200000)["C"]["concordance"]["estimate"])} 和 {pct(summary(200000)["D"]["concordance"]["estimate"])}。这两种评价的状态分布和续跑策略不同。')
    add('单次训练 Seed 1。所有配对以场景 ID 和车辆 track_id 对齐，再对完整场景重采样 20,000 次。每次按抽到的实际车辆数加权，所有模型和节点共用同一组场景抽样。下表报告百分点差及未作多重校正的百分位 95% 区间。只能反映场景抽样不确定性。')
    add('## 1　预设对照与长途驾驶')
    add(fleet_table(fixed.loc[main_rows]))
    add('每辆车仅计首生。无事故到达要求全程无碰撞且无出界。事故与到达同帧按任务失败处理。碰撞率和出界率可重叠，每公里事件按新进入该事故状态计。长停指速度低于 0.5 m/s 连续至少 3 秒。为与历史 PPO 同表，均速均沿用到达后清零口径，清零前物理速度另见 CSV。2B-PPO 的预算为 2,000,158,720 agent steps。')
    def contrast(keys):
        return table('前者减后者|救回|转失|净增|无事故到达差|碰撞差|出界差|总到达差',
                     ([k,f'{r.rescue:g}',f'{r.lost:g}',signs(r.net),metric(r),metric(r,'collision'),metric(r,'offroad'),metric(r,'success')]
                      for k in keys for r in [p.loc[k]]))
    add(contrast(all_controls))
    add('mean 表示 200、225、250、275 和 300K 的节点均值。每个 Bootstrap 样本先算各节点车辆率再等权平均，救回和转失也取五次平均。R、S 从同一份 Global 100K 完整状态独立续训。R 对既有 Global 的差值用于说明复跑波动。')
    add('以下补充比较用于描述绝对进展。冻结 2B-PPO 提供驾驶水平参考，两种训练预算的计数单位不同。')
    add(contrast([g+'@200K - '+base for base in ('Global@200K','2B-PPO') for g in 'CD']))
    add('![主要配对差](figures/paired_effects.png)')
    add(table('无事故到达数|<25 m|25–50|50–100|100–150|150–200|≥200|<50|≥100|长途达成率',
              ([k]+[int(lengths.loc[k,b].n_safe_success) for b in BANDS+['<50','≥100']]+[pct(lengths.loc[k,'≥100'].safe_success_rate)] for k in main_rows)))
    add(table('净救回及分层差|<25 m|25–50|50–100|100–150|150–200|≥200|<50 m 差及区间|≥100 m 差及区间',
              ([k]+[signs(diff.loc[k,b].net) for b in BANDS]+[metric(diff.loc[k,b]) for b in ('<50','≥100')] for k in all_controls+duration)))
    add('距离下界含、上界不含。六档依次有 874、357、299、115、131、26 辆。长途分母为 272 辆，短途为 1,231 辆，中途为 299 辆。[分层全部指标](analysis/distance_strata.csv) · [逐层配对](analysis/paired_by_distance.csv)')
    add('## 2　训练早晚变化与目标车')
    add(contrast(duration))
    add('![全车与分距离学习曲线](figures/learning_curve.png)')
    peak=read('peak_final')
    add(table('组|峰值节点|峰值安全到达|末节点|最终安全到达|五点均值及区间|节点标准差',
              ([g,' / '.join(f'{int(s/1000)}K' for s in x[x.is_peak].step),pct(x.safe_success_rate.max()),f'{int(end.step/1000)}K',pct(end.safe_success_rate),
                f'{pct(late.loc[g].safe_success_rate)} [{pct(late.loc[g].safe_success_rate_low)}, {pct(late.loc[g].safe_success_rate_high)}]' if g in late.index else '—',
                pct(late.loc[g].safe_success_rate_sd_nodes) if g in late.index else '—'] for g,x in peak.groupby('model') for end in [x[x.is_final].iloc[0]])))
    add('峰值仅描述已有评估节点。R/S 的 100K 是共同起点。节点标准差衡量五次评估的时间波动，不能替代跨 Seed 稳定性。')
    for scope,title in zip(SCOPES,TITLES):
        df=curve[curve.scope==scope]
        add('### '+title)
        add(fleet_table(df if scope=='all_agents' else df.set_index('label',drop=False).loc[main_rows]))
    add('[全部节点及三种分母](learning_curve.csv) · [同车配对统计](analysis/paired_comparisons.csv)')
    add('## 3　C_v6 新旧策略交叉自博弈')
    x=read('cross_selfplay')
    effects=read('cross_effects')
    add(table('指定车步数|周车步数|范围|无事故到达|到达|碰撞|出界|超时',
              ([r.target_step,r.background_step,'圈外' if r.scope=='target_outside' else '全部',f'{r.n_safe_success}/{r.n}',pct(r.success_rate),pct(r.collision_rate),pct(r.offroad_rate),pct(r.timeout_rate)] for r in x.itertuples())))
    add(table('无事故到达效应|全部指定车|圈外指定车',
              ([title]+[metric(effects[(effects.scope==sc)&(effects.effect==e)].iloc[0]) for sc in SCOPES[1:]]
               for e,title in [('target_main','指定车更新'),('background_main','周车更新'),('interaction','差中之差'),('joint_change','双方同时更新')])))
    add('指定车、周车从 100K 单独换到 200K 时，圈外安全到达均从 148 降到 141，双方同时更换为 140。主效应以另一因素两个水平等权平均，交互为指定车效应在晚期周车下减早期周车下的差。区间均覆盖零，不能把车队退化归给某一方。这项实验只替换指定车首生和其周车，不能把结果外推到所有 1,802 辆车各自的干预。')
    add('## 4　真实首生监督与训练动态')
    add('A 至 D 复用 C_v6 Global 的原生 1,126 维输入与 H=3。即时奖励头学习完整 DDR-v4，过程价值使用逐步扣除终点奖励的回报，折扣 0.95。任务网络用五个独立成员，两个 512 维隐藏层。A 的任务折扣 0.95，B、C、D 为 0.99。C 与 D 都消费正式策略自然完成的首生轨迹。首次事故动作保留，其后仅过程和成本继续。Actor 的任务项为 clean_before × 起点幅度 × S_g，与过程价值合并后统一归一化。')
    add('D 逐头屏蔽剩余时间外的到达类别再平均概率，后三个失败类分别对应碰撞、出界和超时。非决定性转移只向后平移到达概率，失败质量不变。计算 S_g 时才按 0.99 折扣。目标端用真实下一观测和与过程价值相同的策略动作，终态不取后继任务价值。成本折扣 0.997。')
    add('世界模型损失系数依次为一致性 20、完整奖励 0.1、过程价值 0.1、终止 1、即时成本 0.1、累计成本 0.1、任务 0.1。联合更新的任务项内 TD 与结局各半，其余更新全为 TD。每个完整首生仅用一次，先车内、再车间平均。')
    add(table('组|截至|正式完成首生|监督车辆|监督动作|联合更新|占比|车/次|动作/次|待处理|完结至使用更新数|动作至使用世界步',
              ([r.group,r.step,r.formal_completed_vehicles,r.supervised_vehicles,r.supervised_actions,r.supervised_updates,pct(r.supervised_update_fraction),
                rr(r.mean_vehicles_per_supervised_update),rr(r.mean_actions_per_supervised_update),r.pending_vehicles,rr(r.mean_completion_delay_updates),
                rr(r.mean_action_delay_world_steps)] for r in costs.itertuples())))
    add(table('组|截至|联合探针数|TD探针数|联合 TD 范数|联合结局范数|余弦|单 TD 范数|全程结局系数占比|估计结局梯度范数占比',
              ([r.group,r.step,r.joint_n,r.td_only_n,rr(r.joint_td),rr(r.joint_out),rr(r.cos),rr(r.td_only),pct(r.mean_weight_out),pct(r.outcome_norm_fraction)] for r in costs.itertuples())))
    add('以上范数取 Encoder 与在线任务头共同参数，含任务损失系数及当次分配权重，裁剪前记录。联合批每 100 批抽一次，纯 TD 在常规诊断节点抽取。用实际两种更新频率分别乘对应平均范数，再以结局部分除以两部分之和。该量估计梯度强度，无法等同于长期参数位移。')
    add(table('组|50K 窗口末|过程价值|幅度×得分|掩码后合计|安全概率|过程梯度|任务梯度|余弦|加权安全/奖励|PID乘子|有效乘子|经验成本|预算',
              ([r.group,r.step,rr(r.q_drive),rr(r.m_sg),rr(r.q_total),rr(r.p_safe),rr(r.g_drive),rr(r.g_task),rr(r.cos_drive_task),
                rr(r.grad_ratio_rho_g),rr(r.lambda_pid),rr(r.lambda_eff),rr(r.empirical),rr(r.budget)] for r in windows.itertuples())))
    add('每 2K 记录一次 Actor 梯度，表中采用每 50K 窗口的中位数。预算与经验成本为窗口末值。S 保持 PID 与成本学习，Actor 安全系数连同归一化分母中的该项一同置零。')
    safety=read('training_series').query('group in ["R","S"] and step>100000')
    add(table('100K 后|采样点|PID>0 占比|实际乘子>0 占比|实际乘子最大值|安全梯度原始范数中位|加权最大值|加权/奖励中位|加权/奖励最大值',
              ([g,len(m),pct((m.lambda_pid>0).mean()),pct((m.lambda_eff>0).mean()),rr(m.lambda_eff.max()),rr(m.g_C_raw.median()),
                rr(m.g_C_weighted.max()),rr(m.grad_ratio_rho_g.median()),rr(m.grad_ratio_rho_g.max())] for g,m in safety.groupby('group'))))
    add('![训练稳定性与梯度](figures/training_stability.png)')
    add('## 5　预测校准与同快照反事实')
    add((ROOT/'reports/calibration.md').read_text().replace('# 默认 Actor','### 默认 Actor').replace('\n## D ','\n### D ').replace('\n## 决定','\n### 决定').replace('](../',']('))
    for k in (200000,300000):
        add((OUT/f'ranking/{k}/ranking.md').read_text())
    add('## 6　两套复评场景')
    gen=read('generalization')
    for co,title in [('independent','C_v5 既有复评集'),('fresh','开训前冻结的新场景')]:
        fleet=gen[(gen.cohort==co)&(gen.scope=='all_agents')]
        add(f'### {title} · {fleet.n.iloc[0]:,} 辆')
        add(fleet_table(fleet))
        gp=pair[(pair.cohort==co)&(pair.scope=='all_agents')].set_index('comparison')
        add(table('同车对照|救回|转失|净增|无事故到达百分点差及区间',
                  ([k,int(r.rescue),int(r.lost),signs(r.net),metric(r)] for k,r in gp.iterrows())))
    add('新场景预先按种子 7122026 从筛选后的候选池中抽取，已排除已知训练、验证和历史复评场景 ID。其指定车均为圈外起步，同一采集日志仍可能产生不同场景。两套复评均未用于本轮选模。')
    add('## 7　训练成本与恢复')
    add(table('组|可训练参数|新增任务参数|新世界步|正式更新|全部车步|正式车步|首生写入|训练耗时|更新/秒|100K预算',
             ([x.group,f'{x.params:,}',f'{x.task_params:,}',f'{x.world_steps:,}',f'{x.updates:,}',f'{x.all_agent_steps:,}',f'{x.policy_agent_steps:,}',
               f'{x.first_life_writes:,}',elapsed(x.seconds),f'{x.updates_per_second:.2f}',rr(x.d100k)] for x in prices.itertuples())))
    add(f'新增正式更新 {prices.updates.sum():,} 次，含热身共 {prices.world_steps.sum():,} 个世界步，{prices.all_agent_steps.sum():,} 个车辆转移。训练时长合计 {elapsed(prices.seconds.sum())}，计入存档、扣除训练队列内的闭环评估，独立分析与训练可并行。R/S 仅计新增 100K，不重复统计共同前缀。')
    add(f'首组启动至末组完成的实际用时为 {elapsed((pd.Timestamp(prices.end.iloc[-1])-pd.Timestamp(prices.start.iloc[0])).total_seconds())}，包括组间启动和评估。[各组起止时间和计数](analysis/training_cost.csv)')
    add(' · '.join(f'[{g} 最终权重]({g}/checkpoints/final.pt)' for g in 'ABCDRS'))
    add('[运行和恢复](RUN.md) · [训练配置](configs/experiment.json) · [冻结分析规则](configs/analysis_protocol.json) · [新场景](configs/fresh_validation.json) · [短测](reports/short_test.json) · [训练遥测](analysis/training_series.csv) · [监督统计](analysis/supervision.csv) · [复评](analysis/generalization.csv)')
    add('## 8　研究判断')
    for idx,(name,key) in enumerate(zip(['价值分解','长期任务折扣','直接结局监督','分布式结局建模','显式安全约束'],shifts[:5]),1):
        row=p.loc[key]
        long=diff.loc[key,'≥100']
        add(f'{idx}. **{name}。** {key} 的无事故到达净增 {signs(row.net)} 辆，差 {metric(row)} 个百分点，{text(row)}。长途净增 {signs(long.net)} 辆，差 {metric(long)}。')
    add('A 包含辅助任务损失及价值分解，D 与 C 的差异包含到达时间和失败类型两种监督。R/S 仅隔离 100K 后进入 Actor 的安全项。')
    for idx,(title,band) in enumerate([('长途','≥100'),('短途','<50')],6):
        base=lengths.loc['Global@200K',band]
        add(f'{idx}. **{title}。** 200K 时，'+ '，'.join(f'{g} {lengths.loc[g+"@200K",band].n_safe_success}/{base.n}（{pct(lengths.loc[g+"@200K",band].safe_success_rate)}）' for g in ['Global','C','D'])+'。')
    add('8. **末段行为。** 200K 进入 3 m 后超时、最终停在 2–3 m 区间超时、全程长停三项车辆数分别为 '+ '，'.join(f'{g} {r.n_timeout_after_3m}/{r.n_timeout_2_3m}/{r.n_long_stationary}' for g in ['Global','C','D'] for r in [fixed.loc[g+'@200K']])+'。进入过 3 m 后超时也可能包含驶离目标的车辆。')
    add('9. **延长至 300K。** '+'，'.join(f'{g} 无事故到达变化 {metric(p.loc[g+"@300K - "+g+"@200K"])} 个百分点，{text(p.loc[g+"@300K - "+g+"@200K"])}' for g in 'CD')+'。')
    aux=ROOT/'reports/interpretation.md'
    if aux.exists():
        add(aux.read_text())
    else:
        dif=summary(200000)['D_minus_C']['concordance']
        add(f'10. **后续基线。** 固定集 200K 下 D 相对 C 的同快照排序一致率差为 {dif["estimate"]:+.2%}，95% 区间 [{dif["ci95"][0]:+.2%}, {dif["ci95"][1]:+.2%}]。单一节点的到达增量不足以证明长期信用分配已经改善。')
        add('**下一轮只建议验证一个因素。** 固定初始参数和轨迹消费规则，在同一批候选上比较与策略匹配的续跑价值，检验动作排序能否转化为真实安全到达增量。')
    dest=ROOT/'REPORT_CV7.md'
    tmp=dest.with_suffix('.partial')
    tmp.write_text('\n\n'.join(lines)+'\n')
    tmp.replace(dest)
    print('Report written',dest,flush=True)

if __name__=='__main__':
    main()
