"""Compose final C_v9 manuscript from the frozen comparisons. No simulation imports."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
T=ROOT/'reports'
A=ROOT/'analysis'
def row(frame,**where):
    for k,v in where.items():
        frame=frame.loc[frame[k]==v]
    if len(frame)!=1:
        raise ValueError((where,len(frame)))
    return frame.iloc[0]

def diff(r,metric='safe_success',n=2):
    return ' '.join([f"{r[metric+'_delta']:+.{n}f}",f"[{r[metric+'_low']:+.{n}f}, {r[metric+'_high']:+.{n}f}]"])

def direction(r,field,better=1):
    if min(better*r[field+'_low'],better*r[field+'_high'])>0: return '支持改善'
    if max(better*r[field+'_low'],better*r[field+'_high'])<0: return '显示退化'
    return '方向未定'

def improved(r):
    if r.hi<0:return '降低'
    if r.lo>0:return '增大'
    return '无明确变化'

def formatted(x,precision=4):
    return f'{x.value:+.{precision}f} [{x.lo:+.{precision}f}, {x.hi:+.{precision}f}]'

def summarize():
    read=lambda name:pd.read_csv(A/(name+'.csv'))
    fleet=read('distance_strata')
    final=fleet[(fleet.scope=='all_agents')&(fleet.step==300000)]
    def f(g,band='all',cohort='fixed'):
        return row(final,model=g,cohort=cohort,band=band)
    comparisons=read('paired_comparisons')
    def pair(p,b='all',c='fixed'):
        return row(comparisons,comparison=p,scope='all_agents',band=b,cohort=c,kind='endpoint')
    effects=read('factorial_effects')
    def effect(key,b='all'):
        return row(effects,effect=key,scope='all_agents',band=b,cohort='fixed',kind='endpoint')
    cst=read('mechanisms/cost')
    def cost(g,sub='all',panel='R'):
        return row(cst,model=g,step=300000,panel='own' if g=='R' else panel,subset=sub)
    cp=read('mechanisms/pairs')
    def contrast(p,metric,sub='all'):
        return row(cp,contrast=p,metric=metric,panel='R',subset=sub)
    ac=read('mechanisms/action_gradient')
    tel=read('telemetry').set_index('group')
    iv=json.loads((A/'interventions/summary.json').read_text())
    h=iv['arms']
    p=effect('probability_constraint')
    q=effect('factorization')
    main='ABCD'
    best=max(main,key=lambda g:f(g).safe_success_rate)
    ties=[g for g in main if f(g).n_safe_success==f(best).n_safe_success]
    mid=min(main,key=lambda g:f(g,'<100').collision_rate)
    both=[g for g in main if f(g,'≥100').safe_success_rate>=.93]
    capable=max(both,key=lambda g:f(g).safe_success_rate) if both else None
    msg='、'.join(ties)
    lines=['# C_v9 全车自博弈中的事故概率与条件成本',
           '## 主要结果',
           f'主要终点固定为 300K。新增组中，固定集全车无事故到达率最高为 {msg} 的 {f(best).safe_success_rate:.2%}，历史 R 为 {f("R").safe_success_rate:.2%}。'
           f'{best}−R 差 {diff(pair(best+"-R"))} 个百分点，区间{direction(pair(best+"-R"),"safe_success")}。最高组按点估计描述，未对挑选最高组进行多重比较校正。']
    for g,opp,question in [('B','A','累计成本约束下的价值分解'),('D','C','概率约束下以 M 替换直接 Q 监督')]:
        x=pair(g+'-'+opp)
        r=f(g)
        lines.append(f'**{g} · {question}。** 无事故到达 {int(r.n_safe_success)}/{int(r.n)}，长途 {f(g,"≥100").safe_success_rate:.2%}，'
                     f'相对 {opp} 的无事故到达变化为 {diff(x)} 个百分点，事故率变化为 {diff(x,"incident")} 个百分点。'
                     f'该区间{direction(x,"safe_success")}。两套复评的无事故到达差依次为 '
                     + ' 和 '.join(diff(pair(g+'-'+opp,c=c)) for c in ('independent','fresh'))+' 个百分点。')
    lines.append(f'固定集无事故到达率的分解主效应为 {diff(q)} 个百分点，概率约束主效应为 {diff(p)} 个百分点，交互为 {diff(effect("interaction"))} 个百分点。'
                 '下列区间均为按场景聚类配对抽样 20,000 次的 95% 百分位区间。单次训练的模型固定，同场景车辆、帧、干预和节点不独立重抽。区间覆盖零时不足以区分方向，也不能据此认定等效。')
    lines.append('### 与预设研究目标逐项对照')
    lines.append('|组别|无事故到达 ≥93%|长途 ≥93%|碰撞 <3.5%|出界 <2%|碰撞/km <1|各自轨迹 Q 相对低估|\n|---|---:|---:|---:|---:|---:|---:|\n'+
                 '\n'.join(f'|{g}|{f(g).safe_success_rate:.2%}|{f(g,"≥100").safe_success_rate:.2%}|{f(g).collision_rate:.2%}|{f(g).offroad_rate:.2%}|{f(g).collision_per_km:.3f}|{cost(g,panel="own").under:+.2%}|' for g in 'RABCD'))
    lines.append('低估率取 1−平均预测/平均实测。负值表示高估，不能把大幅高估视为达到校准目标。驾驶阈值只作参照，未据此改动训练。')
    lines.append((T/'interpretation.md').read_text().strip())
    r=cost('R')
    answer=[]
    a=answer.append
    a(f'**低估出现在哪一步。** R 的同策略 G、Y、Q 分别为 {r.actual:.4f}、{r.td:.4f}、{r.prediction:.4f}。'
      f'目标自举差占净偏差 {r.td_gap/r.bias:.1%}，真实 G≥10 的帧贡献 {cost("R","tail").net_bias_share:.1%} 的净低估。'
      '这能定位误差出现的环节，但未分离长期策略漂移和 Bellman 拟合历史。')
    a('**安全分解的预测效果。** 固定 R 输入，分解主效应的成本 MAE 差为 '+formatted(contrast('factorization','mae'))+
      '，RMSE 差为 '+formatted(contrast('factorization','rmse'))+'，首次事故前 P 的 Brier 差为 '+formatted(contrast('factorization','P_brier','clean'))+
      '。按 MAE 判断，'+ '，'.join(f'{g} {improved(contrast(g,"mae"))}' for g in ('B-A','D-C'))+'。均值偏差与逐帧误差可能不同向。')
    a('**共同改造与旧表示。** 共同 R 轨迹上，相对 R 的绝对均值偏差和 RMSE 同时降低的组为 '+
      ('、'.join(g for g in main if abs(cost(g).bias)<abs(r.bias) and cost(g).rmse<r.rmse) or '无')+
      '。全帧 MAE 配对区间确认降低的组别为'+('、'.join(g for g in main if contrast(g+'-R','mae').hi<0) or '无')+
      '。这项比较同时改变监督、读出、反馈和后续策略，不能单独识别任一组件的增量。')
    a(f'**约束选择。** 概率方案相对累计方案的事故率差为 {diff(p,"incident")} 个百分点，无事故到达差为 {diff(p)} 个百分点。'
      +('就固定集而言，概率约束更有支持。' if p.safe_success_low>0 and p.incident_high<0 else '就固定集而言，累计约束更有支持。' if p.safe_success_high<0 and p.incident_low>0 else '未得到在两个指标上共同胜出的约束方案。')+
      '但 A 末点退化使主效应偏大。两种约束同时改变 clean 掩码、预算尺度和车辆反馈。')
    a('**梯度冲突。** 共同轨迹上，'+ '，'.join(f'{g} 的 M∇P 与 P∇M 冲突占 {row(ac,model=g,panel="R",subset="all",step=300000).partP_partM_conflict:.2%}' for g in 'BD')+
      '。负余弦表示局部方向冲突，只有 B 的 Actor 直接使用两项之和。')
    a(f'**中短途碰撞。** 新增组中 {mid} 的中短途碰撞率最低，为 {f(mid,"<100").collision_rate:.2%}。相对 R 的变化为 {diff(pair(mid+"-R","<100"),"collision")} 个百分点。'
      '这是分层点估计，不能据此声称该组显著优于其他全部方法。')
    a('**长途保持。** '+(f'达到长途 93% 参考值的组为 {"、".join(both)}，其中 {capable} 的全车无事故到达率最高或并列最高（{f(capable).safe_success_rate:.2%}），任意事故率 {f(capable).incident_rate:.2%}。'
                      if both else '新增组均未达到长途 93% 参考值。')+f'历史 R 长途为 {f("R","≥100").safe_success_rate:.2%}。')
    sig=iv['ranking_and_selection_improved']
    a('**从估值到决策。** '+('在自然起点上，分解后排序与真实选优收益的区间同时改善的对照为 '+'、'.join(sig)+'。' if sig else
      '自然起点上，没有分解对照同时显示排序与真实选优收益的区间均改善。')+
      '相对等幅随机方向，B 的局部 Q 下降方向真实降本 '+iv_ci(h['B_Q0']['random'],'cost_gain')+'，D 的局部 P 下降方向事故率降幅 '+iv_ci(h['D_P0']['random'],'incident_gain',100)+' 个百分点。'
      '这些是给定参考动作与续跑策略的结果。')
    a('**显式安全项参与程度。** 按全部新增更新的激活率和取样所得实际安全项梯度范数均值，'+
      '，'.join(f'{g} 为 {tel.loc[g,"activation"]:.1%} / {tel.loc[g,"effective"]:.5f}' for g in main)+'。与仅看 PID 输出相比，这一对照直接反映 Actor 收到的安全信号。')
    a(f'**减速与超时。** 概率方案速度变化 {diff(p,"average_speed")} m/s，超时率变化 {diff(p,"timeout")} 个百分点，长时间静止比例变化 {diff(p,"long_stationary")} 个百分点。'
      +('同时存在降速与超时增加，需将其视为通行代价。' if p.average_speed_high<0 and p.timeout_low>0 else '未同时确认降速与超时增加。')+'在长途分层中，D 相对 B 的无事故超时明显增加。仅凭相关变化无法断定规避风险的动机。')
    evidence=iv['positive_cross_time_evidence']
    a('**跨步安全梯度。** '+('满足自然起点和共同可行子集改善条件的有 '+'、'.join(evidence)+'。' if evidence else '未得到相对局部方向持续有益且无明显驾驶代价的跨步信号。')+
      'B 的三步相对局部降本 '+iv_ci(h['B_Q0']['cross_time']['3'],'cost_gain')+'，D 对应的事故降幅 '+iv_ci(h['D_P0']['cross_time']['3'],'incident_gain',100)+' 个百分点。')
    a('**论文切入点。** 最值得独立检验的是首次事故概率和条件持续成本能否提供不同且可用的动作方向。'
      '当前可复核的是联合 Bellman 一阶矩、分量梯度和真实动作干预的对应关系。推进为性能主张需跨种子及多场景确认。')
    a('**是否引入 SuperMimic。** '+('存在局部正向证据，值得设计受控的安全项验证，尚不足以直接扩大正式训练。' if evidence else '暂不建议启动完整 SuperMimic 训练。当前有限动作干预尚未给出稳定的跨步安全优势。'))
    a('**优先项。** '+('先验证有支持的安全梯度通道，任务目标固定，避免联动更新掩盖收益。' if evidence else '如继续，优先用相同真实干预协议核验任务尾值梯度。保持安全机制冻结，暂不联合优化。')+
      '本轮未训练任务 BPTT，无法以本轮证据判定它一定更好。')
    lines.append('## 十四项研究判断')
    lines.extend(f'{i}. {x}' for i,x in enumerate(answer,1))
    lines.extend((T/(file+'.md')).read_text().strip() for file in ['design','initial_conditions','driving','telemetry','mechanisms','interventions'])
    lines.append('## 数据与复现')
    lines.append('入口见 [RUN.md](RUN.md) 和[正式配置](configs/experiment.json)。模型按组保存在各自的 `checkpoints/final.pt`、`checkpoints/resume.pt` 和里程碑文件中。固定集、两套复评和首生级 CSV 分开保存。图表同时提供 PNG 和 PDF。')
    dest=ROOT/'REPORT_CV9.md'
    tmp=dest.with_suffix('.partial')
    tmp.write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    tmp.replace(dest)
    print(dest, len(lines), 'parts',flush=True)
    print(lines[2:5])

def iv_ci(z,key,scale=1):
    vals=[z.get(key+t) for t in ('','_lo','_hi')]
    if any(x is None or not np.isfinite(x) for x in vals):return '样本不足'
    return f'{scale*vals[0]:+.4f} [{scale*vals[1]:+.4f}, {scale*vals[2]:+.4f}]'

if __name__=='__main__':summarize()
