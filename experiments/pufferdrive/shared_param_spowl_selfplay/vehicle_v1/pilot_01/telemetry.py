"""Reduce completed pilot training records without loading the simulator or CUDA."""
from pathlib import Path
import json
from statistics import fmean
import math

ROOT=Path(__file__).resolve().parent
LABELS={'common':'公共前缀','B':'B','D':'D','Dplus':'D+'}


def read(path):
    return json.loads(path.read_text())


def log(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row.strip()]


def write(dst,text):
    tmp=dst.with_suffix('.tmp')
    tmp.write_text(text)
    tmp.replace(dst)


def aggregate(group):
    logs=ROOT/group/'logs'
    end=read(logs/'complete.json')
    common=group=='common'
    pid=end['pid_totals'] if common else end['pid_post']
    n=pid['n']
    assert n==end['new_updates']==(100000 if common else 200000)
    m1=log(logs/'m1.jsonl')
    initial=0 if common else 100000
    assert [r['step'] for r in m1]==list(range(initial+2000,initial+n+1,2000))
    samples=log(logs/'training.jsonl')
    assert samples[-1]['gradient_updates']==end['gradient_updates']
    def mean(field):
        rows=[r[field] for r in m1 if r[field] is not None]
        return fmean(rows) if rows else None
    rhs=mean('reward_applied')
    metrics={k:mean(k) for k in ('safety_stop','safety_full','safety_temporal',
                                 'safety_applied','safety_temporal_applied','safety_if_full_increment',
                                 'reward_applied','cos_selected','cos_safety_full_stop','after_clip')}
    metrics.update(samples=len(m1),safety_temporal_peak=max(g['safety_temporal_applied'] for g in m1),
        weighted_ratio=metrics['safety_temporal_applied']/rhs if rhs else None)
    first=end['first_risk']
    empirical=samples[-1]['empirical']
    summary=dict(updates=n,pid_active=pid['active'],active_fraction=pid['active']/n,
                 mean_lambda=pid['sum_lam']/n,peak_lambda=pid['peak'],
                 violations=pid['violations'],last_window_observed=empirical['p_obs'],
                 last_budget=empirical['d_k']*154/2048,last_feedback=empirical['at'],
                 last_lambda=empirical['lambda_eff'],first_risk=first,gradient=metrics)
    if group=='Dplus':
        rows=[s['metrics'] for s in samples]
        assert all(math.isclose(r['rd_ce'],sum(r[k] for k in
                 ('rd_real_contribution','rd_depth1_contribution','rd_depth2_contribution')),
                 rel_tol=1e-6,abs_tol=1e-7) for r in rows)
        valid=sum(r['rd_valid'] for r in rows)
        summary['readout']=dict(samples=len(rows),valid_targets=valid,
            depth1_fraction=sum(r['rd_depth1_count'] for r in rows)/valid,
            depth2_fraction=sum(r['rd_depth2_count'] for r in rows)/valid,
            **{k:fmean(r[k] for r in rows) for k in
               ('rd_real_contribution','rd_depth1_contribution','rd_depth2_contribution','rd_ce','rd_mse')})
    return summary


def report(records):
    text=['## 风险乘子与跨步导数',
          '', '公共前缀按 B 更新，显式乘子在前 100K 为零。每个分支独立恢复同一份 100K 父断点。事故率反馈来自训练时混合偏好和随机策略下最近 2,048 辆合格首生车，固定验证集另用默认偏好和确定性 Actor。',
          '', '| 阶段 | 有效更新 | 乘子激活 | 平均 λ | 峰值 λ | 首次非零加权风险梯度更新 | 末次反馈事故率 | 末节点名义预算 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g,r in records.items():
        first=r['first_risk']['step'] if r['first_risk'] else '未激活'
        text.append(f"| {LABELS[g]} | {r['updates']:,} | {r['active_fraction']:.2%} | {r['mean_lambda']:.6g} | {r['peak_lambda']:.6g} | {first} | {r['last_window_observed']:.2%} | {r['last_budget']:.3%} |")
    text.extend(['','乘子激活按各阶段全部更新计算。以下梯度来自每 2,000 次更新的一次同权重、同批次和同随机量诊断，取样本均值。跨步差指风险完整反传与截断反传的梯度向量差，实际加权增量含 λ/(1+λ)。B 保留事件与直接动作路径，跨步差只作诊断。收益列含原策略目标中的熵项。增量比按加权增量均值除以收益梯度范数均值计算。','',
          '| 阶段 | 次数 | 收益梯度范数 | 风险梯度加权范数 | 风险跨步差范数 | 实际加权增量范数 | 增量比 | 收益与风险余弦 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for g,r in records.items():
        m=r['gradient']
        ratio=f"{m['weighted_ratio']:.2%}" if m['weighted_ratio'] is not None else '未定义'
        cos=f"{m['cos_selected']:.4f}" if m['cos_selected'] is not None else '未定义'
        text.append(f"| {LABELS[g]} | {m['samples']} | {m['reward_applied']:.5g} | {m['safety_applied']:.5g} | {m['safety_temporal']:.5g} | {m['safety_temporal_applied']:.5g} | {ratio} | {cos} |")
    parent=ROOT/'reports/parent_check.json'
    if parent.is_file():
        check=read(parent)
        grad=check['gradient']
        ref='100K 断点写入后，原进程保留的临时副本与独立恢复副本' if check['reference']=='retired_common' else '中断后两份独立恢复的临时副本'
        text.extend(['', f"{ref}分别运行下一批采样和一次更新，动作和采样一致，模型及读出最大绝对差 {check['max_abs']['model']:.3g}，优化器张量最大绝对差 {check['max_abs']['moments']:.3g}。"
                     f"固定输入复核 B/D，前向值最大差 {grad['max_value_abs']:.3g}，零乘子梯度最大差 {grad['zero_lambda_gradient_max_abs']:.3g}，"
                     f"测试乘子 {grad['nonzero_lambda']} 下加权风险梯度差恒等式最大残差 {grad['weighted_risk_identity_max_abs']:.3g}。临时副本核验不计入正式预算。"])
    if 'Dplus' in records:
        rd=records['Dplus']['readout']
        text.extend(['',f"D+ 从第 100,001 次更新启用。{rd['samples']} 个采样批次内共 {rd['valid_targets']:,.0f} 个有效目标，"
                     f"可用前 1、2 步真实历史的比例为 {rd['depth1_fraction']:.2%}、{rd['depth2_fraction']:.2%}。"
                     f"真实、一步预测、两步预测对平均联合事件交叉熵的加权贡献依次为 {rd['rd_real_contribution']:.5g}、"
                     f"{rd['rd_depth1_contribution']:.5g}、{rd['rd_depth2_contribution']:.5g}，合计 {rd['rd_ce']:.5g}。"])
    text.extend(['','这些梯度记录描述局部更新，闭环收益及其代价以三套场景的逐车配对结果判断。'])
    return '\n'.join(text)+'\n'


if __name__=='__main__':
    records={g:aggregate(g) for g in LABELS if (ROOT/g/'logs/complete.json').exists()}
    if records:
        write(ROOT/'reports/mechanism.json',json.dumps(records,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        write(ROOT/'mechanism.md',report(records))
        print('Telemetry complete for',', '.join(records))
