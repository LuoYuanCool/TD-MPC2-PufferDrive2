"""Render the four requested result tables from the completed measurements."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent
P1=ROOT.parent/'native_multiagent_ppo_ddr_v1_nolstm_10m'
P2=ROOT.parent/'native_multiagent_ppo_ddr_v1_flatmlp_10m'


def read(path):
    return json.loads(path.read_text())


def row(*cells):
    return '| '+' | '.join(str(v) for v in cells)+' |'


def table(header,rows):
    return '\n'.join([row(*header),row(*(['---']+['---:']*(len(header)-1)))]+[row(*r) for r in rows])


def fmt(x,n=3):
    return f'{x:.{n}f}' if x is not None else '—'


def probability(x):
    return f'{x:.6f}' if x>=.9 else f'{x:.3g}'


def pct(x):
    return f'{100*x:.2f}'


def display():
    s=read(ROOT/'stage2_probes.json')
    f=s["latent"];term=f["termination"];oracle=s["oracle"]
    paired=read(P1/'paired_ablation.json')
    parts=['# 架构对照实测结果']
    t1=[]
    def stat(prob,metric=None):
        return [' / '.join(probability(prob[k]) for k in ('mean','p95','p99','max')),
                f'{prob["calls"]}/{prob["n"]}（{pct(prob["trigger_rate"])}%）',
                ' / '.join([fmt(metric["goal_pr_auc"]),pct(metric["recall"])+'%',fmt(metric["non_goal_pr_auc"],4),
                            pct(metric["non_goal_fpr"])+'%']) if metric and metric['goal_pr_auc'] is not None else '—']
    for h,name in enumerate(('real','imagined_1','imagined_2','imagined_3')):
        a=f['probe'][name];metrics=[]
        for event in f['events']:
            metrics.append('<br>'.join(' / '.join(fmt(a[family][event][k]) for k in ('pr_auc','roc_auc','recall_at_max_f1'))
                         for family in ('linear','mlp')))
        m=term['real_post'] if h==0 else term['executed'][str(h)]
        t1.append([('真实编码' if not h else f'实际动作 H{h}')+f'（测试 {a["test_n"]} 帧）',*metrics,*stat(m['distribution'],m)])
    for h in (1,2,3):
        m=term['selected_valid_factual_action'][str(h)] if h==1 else None
        t1.append([f'MPPI 选中计划 H{h}','—','—','—',*stat(term['selected'][str(h)],m)])
    t1.append(['真实执行前状态（分布）','—','—','—',*stat(term['real_pre_unlabelled'])])
    matches=term['selected_prefix_matches']
    parts+=['## 表 1　冻结事件探针与终止头',
            '事件列上行为 Linear，下行为 128 隐元 MLP，数字依次为平均精确率 AP、ROC-AUC、最大 F1 对应的召回率。终止头按动作产生的后继状态对齐，用同一阈值 0.5 区分到达与非到达。训练与测试分别为 204 和 52 个互斥场景。',
            table(['输入','碰撞 AP / AUC / R','出界 AP / AUC / R','到达 AP / AUC / R','终止概率均值 / P95 / P99 / 最大','>0.5 次数（率）','到达 AP / 召回率 / 非到达 AP / 误报率'],t1),
            f"MPPI 全计划在 H2、H3 的实际动作前缀分别匹配 {matches['2']['exact_matches']} 和 {matches['3']['exact_matches']} 条。分组分位数及实际动作前缀可对齐的统计见 [stage2_probes.json](stage2_probes.json)。"]
    names=['collision','offroad'];cov=oracle['coverage']
    t2=[]
    for act,label in [('ppo','同状态 PPO 动作'),('brake','最大制动')]:
        t2.append([label+'，平均最小 L2 / 距离 <0.25 / <0.5',*[
            f'{cov[g][act+"_min"]:.3f} / {pct(cov[g][act+"_within_025"])}% / {pct(cov[g][act+"_within_05"])}%' for g in names]])
    t2.append(['Actor 先验评分中位排名（0% 最优）',*[f'{cov[g]["actor_median_rank_percent"]:.2f}%' for g in names]])
    for name,title in [('original','原评分'),('q0','终端 Q 权重 0'),('q02','终端 Q 权重 0.2'),('oracle','16 条中真实 G₅ 最优')]:
        cells=[]
        for g in names:
            x=oracle['top1'][g][name];cells.append(f'{x["top1_true_G5"]:.3f} / {pct(x["incident_rate"])}% / {x["mean_state_spearman"]:.3f}')
        t2.append([title+'，所选 G₅ / 事故率 / ρ',*cells])
    flips=oracle['flips']['counts']
    alias_states=sum(cov[g]['states_needing_prior_backfill'] for g in names)
    backfill=sum(cov[g]['total_unique_backfill'] for g in names)
    parts+=['## 表 2　候选覆盖、评分与真实分支',table(['项目','碰撞前 50 个状态','出界前 50 个状态'],t2),
            f"每状态从最终 512 条计划中选 16 条不同轨迹，前三步执行候选，后两步使用相同 MPPI。{alias_states} 个状态出现完全相同的先验轨迹，保留原编号并补入 {backfill} 条未使用候选。ρ 为状态内 Spearman 再取均值。",
            f"目标外历史与本轮共同无事故到达 {flips['both']}，历史独有 {flips['archive_only']}，本轮独有 {flips['replay_only']}，均未无事故到达 {flips['neither']}。全部翻转场景的 ID、目标车及到达/碰撞/出界标记见 [scene_flips.csv](raw/scene_flips.csv)。"]
    flip_groups={}
    for r in oracle['flips']['changed']:
        pair='→'.join(''.join(map(str,r[k])) for k in ('historical','replay'))
        flip_groups.setdefault(pair,[]).append(r['scenario_id'])
    parts.append('三位标记依次表示到达、碰撞、出界，箭头从历史指向本轮。\n\n'+'\n'.join(
        '- '+key+'　'+'、'.join('~'+v+'~' for v in val) for key,val in flip_groups.items()).replace('~',chr(96)))
    t3=[]
    for k,path in [('P1',P1),('P2',P2)]:
        x=read(path/'summary.json')
        for r in x['learning_curve']:
            t3.append([f'{k} {r["ego_steps"]//1_000_000}M',pct(r['success']),pct(r['outside_success_rate']),pct(r['collision_rate']),
                       pct(r['offroad_rate']),fmt(r['episode_reward']),pct(r['timeout_rate']),pct(r['route_completion']),fmt(r['average_speed'],2),
                       f'{r["clean_successes"]} / {r["outside_clean_successes"]}',fmt(r['training_seconds']/60,2)])
    parts+=['## 表 3　PPO 架构消融学习曲线',table(['模型与步数','到达 %','目标外到达 %','碰撞 %','出界 %','原生回报','超时 %','路线完成 %','速度 m/s','无事故到达数 全 / 外','累计纯训练 min'],t3)]
    t4=[]
    for k in ('P0','P1','P2','TD_MPPI','TD_Actor','PPO_Native'):
        r=paired['performance'][k]
        t4.append([k,pct(r['success']),pct(r['collision_rate']),pct(r['offroad_rate']),fmt(r['episode_reward']),pct(r['outside_success_rate']),
                   f'{100*r["outside_clean_successes"]/224:.2f}',f'{pct(r["timeout_rate"])} / {pct(r["route_completion"])} / {r["average_speed"]:.2f}',
                   f'{r["clean_successes"]} / {r["outside_clean_successes"]}'])
    for v in paired['comparisons'].values():
        line=[v['first']+' − '+v['second']]
        for k in ('success_256','collision_256','offroad_256','native_return_256','success_224','clean_arrival_224'):
            m=v['estimates'][k];n=3 if k=='native_return_256' else 2
            line.append(f'{m["difference"]:+.{n}f} [{m["ci95"][0]:+.{n}f}, {m["ci95"][1]:+.{n}f}]')
        t4.append([*line,'—','—'])
    parts+=['## 表 4　六模型同场景结果与架构差值',table(['模型或配对差','到达','碰撞','出界','原生回报','目标外到达','目标外无事故到达','超时 % / 路线 % / m/s','无事故数 全 / 外'],t4),
            '模型行比率以 % 表示，差值行比率以百分点表示，原生回报使用原单位。方括号为同场景、同目标车 20,000 次配对 Bootstrap 的 95% 区间。P2 采用实际 TD 编码器的末层 512 维 SimNorm(8)，直接连接二维策略头和价值头。TD-MPC2 两行使用历史 10M 正式评估。']
    return '\n\n'.join(parts)+'\n'


if __name__=='__main__':
    (ROOT/'FOUR_TABLES.md').write_text(display())
