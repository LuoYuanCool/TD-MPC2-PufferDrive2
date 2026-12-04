"""Render from finalized files only; unadjusted CIs and prespecified Holm decisions."""
from study import *
import numpy as np

PCT={'safe_success','success','collision_rate','offroad_rate','slow_frac','stopped_frac'}
def n(x):return '—' if x is None else f'{x:.3f}'
def ci(r):
    mult=100 if r['metric'] in PCT else 1
    return f"{mult*r['delta']:+.2f} [{mult*r['lo']:+.2f}, {mult*r['hi']:+.2f}]"
def tab(ls,head,rows):
    ls+=['','| '+' | '.join(head)+' |','|'+'---|'*len(head)]
    ls+=['| '+' | '.join(str(x) for x in row)+' |' for row in rows];ls+=['']
def get(d,h,c,f,scope='all'):
    return next(r for r in d['paired'] if (r['h'],r['contrast'],r['metric'],r['scope'])==(h,c,f,scope))
def main():
    dev,history,conf=[read(OUT/f'results/{s}_summary.json') for s in ('dev','history','confirm')]
    frozen=read(OUT/'configs/frozen_best.json');best=frozen['best']
    primary=read(OUT/'results/confirm_primary_holm.json')['tests']
    sig=[t for t in primary if t['holm_reject']]
    past=read(OUT/'results/stage5_pairs.json')['rows'];al=read(OUT/'results/alignment_scales.json')
    pareto=read(OUT/'results/development_pareto.json')
    man=read(OUT/'confirm_512_manifest.json')
    eligible=not frozen['fallback']
    line1=next(r for r in past if (r['scope'],r['h'],r['contrast'],r['metric'])==('outside',3,'P1 - implicit','safe_success'))
    td=dev['telemetry'][tag('P1',best,3)]
    ls=['# 混合窗口物理 Cost 消融与独立确认','',
        f"1. 上轮 H=3，P1-A 对隐式基线的 224 场景无事故到达率差为 {ci(line1)} 个百分点。实际执行前的五头解码均值与执行后的车辆、道路瞬时风险逐步配对；三者样本均值依次为 "+'、'.join(n(al['scales'][k]['mean']) for k in ('c_n','r_v','r_e'))+'。',
        '2. 144 场景 H=3 下，P1 的 B−A 碰撞率、C−A 出界率与无事故到达交互 I_D / I_B 依次为 '+ '、'.join(ci(get(dev,3,c,k)) for c,k in [('P1-B - P1-A','collision_rate'),('P1-C - P1-A','offroad_rate'),('interaction D','safe_success'),('interaction B','safe_success')])+' 个百分点。',
        f"3. H=3/H=5 统一冻结 {best}，"+('通过预注册的开发集优越性与非劣效保护。' if eligible else '各候选均未同时通过预注册保护，执行 D 与 A 并列确认。')+f"开发集 P1、H=3 的物理风险超过神经 Cost 的想象步占 {td['pooled']['any_gt_cn']:.1%}，AP 合格候选率 {td['ap_eligible']:.1%}，ADM 接受率 {td['adm_accept']:.1%}。",
        f"4. 512 场景，P1-{best} 相对 P1-A 的 H=3 碰撞率差 "+ci(get(conf,3,f'P1-{best} - P1-A','collision_rate'))+'，无事故到达率差 '+ci(get(conf,3,f'P1-{best} - P1-A','safe_success'))+f" 个百分点。预设 8 项单侧检验经 Holm 校正有 {len(sig)} 项通过。256 历史结果另列。",
        '5. '+('下一阶段可优先检查已确认效应对应的候选轨迹末端价值校准，继续以原生事件回报设定校准目标。' if sig else '目前缺少经多重校正的主要改善证据。下一阶段宜先核对候选轨迹上原生事件 Cost-to-go 与神经末端预测的偏差，再决定是否校准。')+'本阶段参数更新 0 次。','',
        '## 时间对齐、尺度与判据','',
        f"尺度样本来自 {al['episodes']} 个历史确定性 Actor 回合的 {al['transitions']} 次真实转移。神经 Cost 先逐头对 101 个 logits 做 softmax、求 symlog 分箱期望、经 symexp 反变换，再对五个标量取均值，与原生接口的最大绝对误差为 {al['cost_decoder']['max_abs_difference_from_native']:.2g}。几何量使用真实或预测的动作后观测；车辆只用当前时刻的 SAT 间距，不累计 TTC。"]
    tab(ls,['量','均值','P50','P90','P99'],[[k,*[format(v[f],'.4g') for f in ('mean','p50','p90','p99')]] for k,v in al['scales'].items()])
    ls+=['原生事件期望、车体几何接近风险和道路边缘接近风险的量纲不同。保守包络改变了窗口累计 Cost 的尺度。AP 仍比较候选与策略先验的奖励、代价；ADM 仍在当前真实观测上用原神经 Q 和 Cost Value 决定是否执行提案。安全预算保留原值 0.2987392118022703，不能据此解释融合分数为真实预算通过。','',
         f"512 清单由 {man['pool_size']:,} 张审定地图筛选并预先冻结，抽样种子 {man['seed']}。场景、地图、来源记录及目标车初始状态/路径指纹已去重。独立性限定在可核对的 WOMD 记录与几何层面。144 开发场景包含在 256 历史场景内，后者只作纵向对比。",'','## 上轮同视野对照']
    tab(ls,['集合','H','对比','无事故到达差','碰撞率差','出界率差'],[[s,h,c,*[ci(next(r for r in past if (r['scope'],r['h'],r['contrast'],r['metric'])==(s,h,c,k))) for k in ('safe_success','collision_rate','offroad_rate')]] for s in ('all','outside') for h in (3,5) for c in ('P0 - implicit','P1 - implicit','P1 - P0')])
    ls+=['比例差以百分点表示。表中区间为场景配对 20,000 次 Bootstrap 的原始双侧 95% 区间。各表全指标见同目录 results/。','','## 144 场景开发消融']
    tab(ls,['H','对比','无事故到达差','碰撞率差','出界率差','到达率差','Episode Cost 差'],[[h,c,*[ci(get(dev,h,c,k)) for k in ('safe_success','collision_rate','offroad_rate','success','episode_cost')]] for h in (3,5) for c in ('P0-D - P0-A','P1-B - P1-A','P1-C - P1-A','P1-D - P1-A','P1-D_pure - P1-A','interaction B','interaction D')])
    tab(ls,['策略','到达/144','无事故/144','碰撞','出界','事件代价','折扣代价','DDR','m/s','路线完成度','<2 m/s','<0.2 m/s','动作偏移L2'],[[t,r['all']['goal_count'],r['all']['safe_count'],f"{r['all']['collision_rate']:.1%}",f"{r['all']['offroad_rate']:.1%}",*[n(r['all'][k]) for k in ('episode_cost','initial_discounted_cost','ddr_episode_return','average_speed','route_completion')],f"{r['all']['slow_frac']:.1%}",f"{r['all']['stopped_frac']:.1%}",n(r['all']['actor_l2'])] for t,r in dev['models'].items()])
    group=pareto['groups']['pooled']
    ls+=['按四个 P0/P1 × H=3/H=5 条件等权、保留同场景配对。汇总 Pareto 前沿为 '+'、'.join(group['front'])+'。']
    tab(ls,['方案','被哪些方案支配','无事故到达差','到达率差','碰撞率差','出界率差','速度差','代价差','全部保护通过'],[[m,','.join(group['dominated_by'][m]) or '无',*[ci(dict(metric=k,**group['pairs'][m+'-A'][k])) for k in ('safe_success','success','collision_rate','offroad_rate','average_speed','episode_cost')],frozen['qualifications'][m]['qualified']] for m in ('B','C','D','D_pure')])
    ls+=['### 开发集规划遥测','']
    tele=[]
    for t,v in dev['telemetry'].items():
        if v is None:continue
        d=v['pooled'];r1=v['risk_gt_0.1'];r2=v['risk_gt_cn']
        tele.append([t,*[n(d[k]) for k in ('cn','rv','re','vehicle_gt_cn','edge_gt_cn','any_gt_cn')],n(r1['mean_longest_streak'] if r1 else None),n(r2['mean_longest_streak'] if r2 else None),'/'.join(n(v['window'][s]) for s in ('mean','p50','p90')),'/'.join(n(v['terminal'][s]) for s in ('mean','p50','p90')),n(v['ap_eligible']),n(v['adm_accept']),n(v['fallback'])])
    tab(ls,['模型','神经','车辆','道路','车>神经','路>神经','任一>神经','最长连续>0.1','最长连续>神经','窗口均值/P50/P90','末端均值/P50/P90','AP','ADM','回退'],tele)
    ls+=['统计覆盖有效场景的全部六轮候选。风险均值仅含存活想象步。窗口与末端使用原生终止门控和 0.997 折扣，分位数按 float16 分箱计数，均值使用原始值。当解码后的神经代价接近零时，极小的几何代理也可能计入“超过神经值”。该比例应与 >0.1 持续时间及真实 C 事件率一起解读。隐式模型缺少物理预测观测，车辆及道路风险项标为缺失。','']
    for dataset,d,scope in [('256 历史验证',history,'all'),('224 历史目标外子集',history,'outside'),('512 独立确认',conf,'all')]:
        ls+=['## '+dataset]
        tab(ls,['策略','到达数','无事故到达数','碰撞','出界','Episode Cost','折扣代价','DDR','m/s','路线完成度'],[[k,v[scope]['goal_count'],v[scope]['safe_count'],f"{v[scope]['collision_rate']:.1%}",f"{v[scope]['offroad_rate']:.1%}",*[n(v[scope][s]) for s in ('episode_cost','initial_discounted_cost','ddr_episode_return','average_speed','route_completion')]] for k,v in d['models'].items()])
        tab(ls,['H','方案差','无事故到达差','碰撞率差','出界率差'],[[h,c,*[ci(get(d,h,c,f,scope)) for f in ('safe_success','collision_rate','offroad_rate')]] for h in frozen['confirm_horizons'] for c in ('P0-A - implicit','P1-A - implicit','P1 - P0 / A','P1 - P0 / '+best,f'P1-{best} - P1-A',f'P0-{best} - P0-A',f'P1-{best} - implicit','interaction '+best)])
    ls+=['## 512 主要假设族']
    tab(ls,['H','预设对比','结局','差和原始95% CI','单侧 p','Holm p','通过'],[[r['h'],r['contrast'],r['metric'],ci(r),format(r['one_sided_p'],'.5g'),format(r['holm_p'],'.5g'),'是' if r['holm_reject'] else '否'] for r in primary])
    ls+=['全部配对键为场景 ID 与目标车辆 ID。512 张地图各出现一次，场景配对与地图聚类在本确认集一致。区间覆盖零表示证据不足。该研究只使用一套冻结权重。','',
         '[选型和多重检验协议](configs/selection_and_confirmation.json) · [开发集 Pareto 与全部两两区间](results/development_pareto.json) · [512 场景清单](confirm_512_manifest.json) · [512 完整指标、遥测与区间](results/confirm_summary.json)','']
    (OUT/'REPORT_STAGE6_HYBRID_MPPI.md').write_text('\n'.join(ls))
if __name__=='__main__':main()

