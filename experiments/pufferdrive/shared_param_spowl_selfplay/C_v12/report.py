"""Assemble pre-registered findings from completed runs and scene-paired statistics."""
from pathlib import Path
import sys
import json
import subprocess
import numpy as np
import pandas as pd
from telemetry import ROOT,OUT,summarize,describe,table
from cv12_driving_tables import ci,index

def findings(m):
    pairs=index('paired_summary','cohort','scope','band','kind','comparison')
    areas=index('area_summary','scope','band','panel','axis','segment','comparison')
    cars=index('distance_strata','cohort','scope','band','model','step')
    changes=index('paired_comparisons','cohort','scope','band','kind','comparison','seed')
    def area(k='D-R',axis='agent_transitions',segment='full'):
        return areas.loc['all_agents','all','primary',axis,segment,k]
    def diff(k='D-B',c='fixed',scope='all_agents',band='all',kind='endpoint'):
        return pairs.loc[c,scope,band,kind,k]
    def stats(g,c='fixed',band='all',step=300000,scope='all_agents'):
        return cars.loc[c,scope,band,g,step]
    def rate(g,c='fixed',field='safe_success_rate',**args):
        return np.mean([stats(g+str(s),c,**args)[field] for s in (1,2,3)])
    def gap(key):
        return [int(changes.loc['fixed','all_agents','all','endpoint','D-B',i][key+'_net']) for i in (1,2,3)]
    def byseed(key):
        return ' / '.join(f'{v:+d}' for v in gap(key))
    def interpret(row):
        if row.safe_success_low>0:return '场景区间支持 D 占优'
        if row.safe_success_high<0:return '场景区间支持 R 占优'
        return '场景区间含零，优势未确定'
    def axisdesc(axis):
        v=area(axis=axis)
        return f'{ci(v)} 个百分点，{int(v.safe_success_positive)}/3 个 Seed 为正，{interpret(v)}'
    def summary(g):
        rates=' / '.join(f'{rate(g,c):.2%}' for c in ('fixed','independent','fresh'))
        return f'{g} 为 {rates}'
    pre=area('B-R','step','early')
    post=area('D-B','step','late')
    r=diff()
    safe=ci(r)
    acc=ci(r,'incident')
    to=ci(r,'dnf')
    l=diff(band='≥100')
    tgt=diff(scope='target_all')
    ref=diff('D-R')
    mech=m.xs('post',level='segment')
    d=mech.loc[['D1','D2','D3']]
    def first(x):
        return '未观测到' if pd.isna(x) else f'{int(x):,}'
    starts='、'.join(first(a) for a in d.first_risk_step)
    same_sign=all(area(axis=k).safe_success_low>0 for k in ['agent_transitions','wall_seconds'])
    choice='D' if same_sign and ref.safe_success_mean>=0 else 'R'
    reasons=('D 在全车转移和墙钟两个主比较尺度上均有正向区间，且固定终点全车平均差非负' if choice=='D' else
             '综合等交互、等墙钟及终点表现，暂未同时确认联合想象方案在两项效率上的优势和终点收益，R 可保留为局部更新参照')
    trade=''
    if r.incident_mean<0 and r.dnf_mean>0:
        trade='平均事故减少伴随无事故超时增加，当前观察到安全与通行的权衡。'
    elif r.incident_mean>0 and r.dnf_mean<0:
        trade='平均无事故超时减少伴随事故增多，当前观察到通行与安全的权衡。'
    return '\n\n'.join([
        '# C_v12　从零训练的驾驶收益与首次事故风险联合反传',
        '**1. 样本与时间效率。** 在 9 条曲线的公共区间，D−R 全车无事故到达率归一化面积按相同车辆转移量为 '
        +axisdesc('agent_transitions')+'。按相同墙钟为 '+axisdesc('wall_seconds')+'。'
        +f'按相同首生提交量为 {ci(area(axis="first_life_transitions"))} 个百分点。区间是 20,000 次场景配对结果，训练种子差异另列。',
        '**2. 早期与末段。** 0–100K 按更新量的面积差，B−R 为 '+ci(pre)+'，D−R 为 '+ci(area('D-R','step','early'))+
        ' 个百分点。100–300K，D−B 的安全到达、事故、无事故超时面积差依次为 '+ '、'.join(ci(post,k) for k in ('safe_success','incident','dnf'))+
        ' 个百分点。固定集、复评一、复评二 300K 的三 Seed 平均安全到达率依次为 '+ '，'.join(summary(g) for g in 'RBD')+
        '。固定集末五点 D−B 为 '+ci(diff(kind='mean5'))+' 个百分点。各运行末段波动及未达标次数见下表。',
        f'**3. 在收益反传基础上增加风险反传。** 固定集 300K，D−B 按 Seed 1 / 2 / 3 分别净增事故车 {byseed("incident")} 辆、无事故超时 {byseed("dnf")} 辆、安全到达 {byseed("safe_success")} 辆。'
        f'三项平均差为 {acc}、{to}、{safe} 个百分点。{trade}长途安全到达差 {ci(l)}、指定车 {ci(tgt)} 个百分点。'
        '未预设非劣效界值，不以区间覆盖零判定维持。每个 Seed 的实际变化及最差结果单列。',
        f'**4. 显式风险信号。** D1、D2、D3 首次非零加权风险梯度出现在 {starts} 次更新。之后按固定 100–300K 统计，'
        f'乘子激活率均值 {d.active_fraction.mean():.2%}，每 2K 诊断的加权风险梯度范数均值 {d.safety_applied.mean():.5f}，'
        f'其中跨步增量范数均值 {d.safety_temporal_applied.mean():.5f}。D 和 B 的 Actor 平均单步位移为 '
        f'{d.adam_step.mean():.5f} 与 {mech.loc[["B1","B2","B3"]].adam_step.mean():.5f}。'
        '反馈、读出和参数位移随策略访问状态一起变化，不能凭这些相关性确定梯度在真实环境中的局部方向。',
        f'**5. 下一阶段。** 建议以 {choice} 为参照。{reasons}。本轮 3 个训练 Seed 只支持初步判断。'
        '后续建议预先确定长途与指定车的允许降幅，验证额外开启风险跨步反传能否在更多独立训练种子上降低首生事故率并保持通行能力。',
        '## 如何判读三组主比较',
        'R 保留局部 Critic 更新，B、D 从第一次更新就采用三步闭环想象。B−R 包括重新编码、读出和想象目标等变化。'
        'D−B 只打开额外的首次事故风险跨动力学路径，但各自训练后的数据分布和 PID 反馈也可能不同。'
        'B−A 仅在 Seed 1 识别风险路径截断时的收益跨步作用。未运行 C，不估计完整双因素交互。',
        table(['指标','R','B','D'],[
            (name,*(f'{rate(g,**kwargs):.2%}' for g in 'RBD')) for name,kwargs in [
            ('50K 无事故到达',dict(step=50000)),('100K 无事故到达',dict(step=100000)),('200K 无事故到达',dict(step=200000)),
            ('300K 无事故到达',{}),('300K 事故车',dict(field='incident_rate')),('300K 无事故超时',dict(field='dnf_rate')),
            ('300K 长途安全到达',dict(band='≥100')),('300K 指定车安全到达',dict(scope='target_all')),
            ('300K 圈外指定车安全到达',dict(scope='target_outside'))]]),
        f'固定集 300K 的 D−R 安全到达差为 {ci(ref)} 个百分点，事故车率差为 {ci(ref,"incident")}，无事故超时率差为 {ci(ref,"dnf")} 个百分点。'
        f'D−B 每公里碰撞、出界及总事件差依次为 {ci(r,"collision_per_km")}、{ci(r,"offroad_per_km")}、{ci(r,"events_per_km")}。'
        '事故车只计首生是否经历过事故。每公里事件会重复计入同车不同事件，分母也随驾驶距离改变。'
    ])

def main():
    subprocess.run([sys.executable,'-B',str(ROOT/'early_pair.py')],check=True,cwd=ROOT)
    metrics,resources=summarize()
    def component(name):
        return (ROOT/'reports'/f'{name}.md').read_text().strip()
    parts=[findings(metrics),component('driving'),describe(metrics,resources),component('early_pair'),component('readout')]
    final=(ROOT/'REPORT_CV12.md').resolve()
    temp=final.with_suffix('.md.tmp')
    temp.write_text('\n\n'.join(parts)+'\n')
    temp.replace(final)
    print('C_v12 report complete',final,flush=True)

if __name__=='__main__':
    main()
