"""Render the paired M6 contrasts, trajectory-level effects and gradient timing."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from C_v7.figures_cv7 import THEME, GRID
from C_v9.intervention_report import table,ci,take
from common_sp import atomic_write_text, atomic_write_json
OUT=ROOT/'analysis/m6'
MODES=list(json.loads((ROOT/'configs/m6.json').read_text())['horizons'])


def js(name):
    return json.loads((OUT/(name+'.json')).read_text())


def csv(name):
    return pd.read_csv(OUT/(name+'.csv'))


def plot(action,actor):
    with plt.rc_context(THEME):
        fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
        for ax,track,title in zip(axes,[action,actor],['仅替换首动作','临时更改共享 Actor 参数']):
            ax.axvline(0,color='#738694',lw=1)
            ax.set_title(title,loc='left')
            for i,name in enumerate(MODES[::-1]):
                r=track(name,'base')
                color='#B04921' if name=='H3-stop' else '#185795' if name=='H3' else '#577278'
                ax.plot([r.joint_lo,r.joint_hi],[i,i],color=color,lw=2.1)
                ax.plot(r.joint,i,'o',ms=6,color=color)
            ax.set_yticks(range(len(MODES)),MODES[::-1])
            ax.grid(axis='x',color=GRID,lw=.6)
            ax.set_xlabel('相对于原策略的折扣联合回报差')
        fig.text(.035,.02,'固定 256 场景，1,802 辆首生车。首动作受限时保留原动作。线段为场景聚类配对 95% 区间。',fontsize=10)
        fig.tight_layout(rect=[0,.07,1,1])
        for fmt in ('png','pdf'):
            fig.savefig(ROOT/f'figures/12_m6.{fmt}',facecolor='white',dpi=180,bbox_inches='tight')
        plt.close(fig)


def report():
    fit,forks,actors=js('readout'),js('forks'),js('actors')
    timing=js('actors_timing')['median_ms']
    f,d,r,p,s,c=[csv(name) for name in ('fork_effects','directions','ranking','actor_effects','actor_summary','timing')]
    def act(name,right,boundary='all',scope='natural'):
        return take(f,left=name,right=right,comparison=boundary,scope=scope)
    def par(name,right,scope='all'):
        return take(p,left=name,right=right,scope=scope)
    def diag(frame,name,scope='natural'):
        return take(frame,method=name,scope=scope)
    plot(act,par)
    lines=['## M6　可微任务展开是否改善实际驾驶','']
    lines+=[f'单独冻结 V8-A@300K。测量从干预时刻起的实际联合回报，过程项为每步 DDR-v4 减去终点奖励后按 0.95 折扣求和，任务项为无事故到达时原首生终点幅度乘 0.99 的到达动作索引次幂。索引从零开始。两部分只加一次。下文差值均为左减右，正数表示该列增加。区间按 256 个场景配对重抽 20,000 次。', '',
        '### 单步概率与时域边界','',
        f'从训练 Replay 的完整首生轨迹编码真实决策帧。按训练图预分三组，读出拟合 {len(fit["train_maps"])} 图、{fit["train_frames"]:,} 帧，临时 Actor 探针 {len(fit["actor_maps"])} 图中均匀取 8,192 帧，读出检验 {len(fit["heldout_maps"])} 图、{fit["heldout_frames"]:,} 帧。三者仅对本轮读出拟合相互隔离。临时 Actor 闭环另用固定验证集。两个单隐层 256 维读出共同更新 {fit["offline_updates"]:,} 次。过程奖励 MAE {fit["drive_mae"]:.5f}，单步事故实际/预测 {fit["incident"]["true"]:.2%}/{fit["incident"]["pred"]:.2%}，Brier {fit["incident"]["brier"]:.5f}。当步无事故且到达的实际/预测为 {fit["goal"]["true"]:.2%}/{fit["goal"]["pred"]:.2%}。', '',
        '联合读出预测单步事故与到达的四种组合。过程权重乘未到达概率，事故后仍保留过程收益。任务权重初始乘历史 clean 和首生幅度，每步加权计入无事故且到达的概率，再乘无事故且未到达的概率续接。同帧事故到达的任务收益为零。时钟耗尽前最后一个动作正常计入，后续权重和尾值归零。尾端过程 Q 和 93 类任务得分均用原五头逐成员解码再取均值。只滚推一个预测后继，因此概率加权仍是条件后继近似。', '',
        'H0 使用两个局部价值。H3-Drive 仅展开过程，H3-Task 仅展开任务。H3-stop 在下一状态传给后继决策和尾值前断开动力学梯度。当步奖励、事件读出、事件产生的存活权重及后续共享策略参数的直接路径全部保留。H3 和 H3-stop 在训练探针、原生快照与共同候选池的前向数值逐值相等。由此，二者按前向值做的候选排序相同，梯度给出的首动作可不同。', '']
    lines+=['### 首动作干预','',
        f'复用 {forks["n_snapshots"]:,} 个原生快照。1,802 个首生起点、256 个自然无事故决策帧、484 个首次事故前快照分列，三者存在重叠。每个候选只改一次首动作，随后所有车辆由冻结同一策略按新观测确定性响应。去重得到 {forks["unique_first_actions"]:,} 个首动作，共 {forks["native_target_steps"]:,} 次焦点车有效转移。可行时在归一化空间沿梯度上升方向走 0.10，越界或退化时保持原动作。反向和两个同半径可行随机方向使用同一快照。主表包括所有起点，相对随机只用上升方向可行的起点。', '',
        f'原动作原生分支复现 {forks["current_safe"]:,} 辆无事故到达，历史闭环为 {forks["historical_safe"]:,} 辆，{forks["historical_changed_safe"]} 辆标签发生变化。首动作差值都以内部分支为基准。跨协议的微小点估计不可作直接因果对照。', '']
    def first(name):
        q=act(name,'base')
        a=act(name,'Random','matched_random')
        t=diag(d,name)
        return [name,int(t.n_feasible),f'{t.cos0:.3f}',ci(q,'joint',k=5),ci(a,'joint',k=5),
                f'{q.delta_safe:+.0f}',f'{q.collision*100:+.2f}',f'{q.offroad*100:+.2f}',f'{q.extra_timeout:+.0f}']
    table(lines,['首动作','可行数','对 H0 余弦','联合回报差','相对随机回报差','净安全到达','碰撞差 pp','出界差 pp','新增超时'],[first(m) for m in MODES])
    def order(name):
        v=diag(r,name)
        q=take(c,method=name)
        return [name,ci(v,'accuracy',100,2,False),ci(v,'directional',100,2,False),ci(v,'top1_delta',k=5),
                f'{q.forward_ms_per_frame:.4f}',f'{q.grad_ms_per_frame:.4f}']
    ord0=diag(r,'H0')
    lines += [f'全车起点相同候选池内共有 {int(ord0.n_total_pairs):,} 对去重动作，其中实际联合回报可区分 {int(ord0.n_pairs):,} 对。真实平局不计入排序，预测平局计半分。Top-1 相对原动作的回报差对所有起点统计，预测并列按等权平均。方向排序以梯度点积动作改变量排序。每快照耗时来自 64 个一批的稳定批次，含 CUDA 同步，受同卡其他任务影响。','']
    table(lines,['方法','前向排序 %','方向排序 %','Top-1 回报差','前向 ms','反向 ms'],[order(m) for m in MODES])
    lines += ['### 共享 Actor 临时参数干预','',
        '按同一批训练探针的平均联合目标对完整 Actor 参数求梯度。沿梯度上升方向对临时副本做一次参数位移，二分匹配全部动作分量的均方根变化至 0.01，另匹配两条随机参数方向。未做在线更新，未将副本写回训练存档。所有车辆共享该副本，整段首生重新闭环。时间列为同一批 8,192 帧预热后 5 次前向及自动微分耗时中位数。','']
    def actor(name):
        q=diag(s,name,scope='all')
        tv=timing.get(name)
        return [name,int(q.n_safe),f'{q.collision:.2%}',f'{q.offroad:.2%}',f'{q.timeout:.2%}',f'{q.joint:.5f}',
                f'{q.step_l2:.5f}' if name!='base' else '—',f'{q.cos_h3:.3f}' if name!='base' else '—',
                f'{tv["forward"]:.2f}/{tv["grad"]:.2f}' if tv else '—']
    table(lines,['共享策略','安全到达','碰撞','出界','超时','联合回报','参数位移','对 H3 余弦','前向/反向 ms'],[actor(m) for m in ['base',*MODES,'Random0','Random1']])
    lines += ['![任务侧真实干预](figures/12_m6.png)','']
    pairs=[('H3','H0'),('H3','H3-stop'),('H5','H3'),('H3-Task','H3-Drive')]
    def dif(v):
        return [ci(v,'joint',k=5),ci(v,'safe',100,3),ci(v,'incident',100,3)]
    records=[]
    for l,h in pairs:
        records.append([f'{l} − {h}','首动作',*dif(act(l,h))])
        records.append([f'{l} − {h}','参数',*dif(par(l,h))])
    table(lines,['比较','干预','联合回报差','安全到达差 pp','任意事故差 pp'],records)
    lines += ['### 解释边界','']
    m=act('H3','H3-stop','matched')
    en=act('H3','H3-stop','all','enriched')
    enm=act('H3','H3-stop','matched','enriched')
    q=diag(d,'H3')
    astop=diag(s,'H3',scope='all')
    lines += [f'**从 H0 到 H3，未发现整体改善。** 全车起点 H3 相对同半径随机方向回报差为 {ci(act("H3","Random","matched_random"),"joint",k=5)}，临时参数相对随机方向回报差为 {ci(par("H3","Random"),"joint",k=5)}。H3 在候选池内按前向价值选优比原动作略好，但相对 H0 选优差为 {ci(act("H3","H0","top1"),"joint",k=5)}。H3-stop 的前向排序与选优完全相同，无法将这种前向选优收益归给跨步反传。', '',
        f'**H3 相对 H3-stop 的跨步动力学梯度未显示可靠净收益。** 二者首动作余弦均值 {q.cos_stop:.3f}，共享参数梯度余弦 {astop.cos_stop:.3f}。{int(m.n)} 个双方均可行起点的 H3 回报差为 {ci(m,"joint",k=5)}。在事故前富集快照中，H3 相对 H3-stop 的无事故到达差为 {ci(en,"safe",100,3)} 个百分点，回报差为 {ci(en,"joint",k=5)}。同时可行的 {int(enm.n)} 个事故前快照中，回报差为 {ci(enm,"joint",k=5)}，提示应区分动作边界可行性与方向本身。富集结果不能外推至所有车辆。', '',
        f'**过程与任务展开没有一致赢家。** H3-Task 相对 H3-Drive 在全车首动作和共享参数干预上的回报差方向相反，两个区间均跨零。H5 超出训练视野。取同一批 {fit["open_loop"][-1]["valid"]:,} 个真实五步窗口，用实际动作开环推进。第三和第五动作前的潜状态 MSE 为 {fit["open_loop"][2]["pre_action_latent_mse"]:.6f} 和 {fit["open_loop"][4]["pre_action_latent_mse"]:.6f}，对应事故 Brier 分数为 {fit["open_loop"][2]["incident_brier"]:.5f} 和 {fit["open_loop"][4]["incident_brier"]:.5f}。长展开存在误差累积，尚未得到 H5 的稳定驾驶优势。', '',
        '**暂缓 C_v11 在线任务 BPTT。** 本轮只比较冻结模型和一次临时 Actor 参数位移，未测在线优化的样本效率。若后续机制证据转强，再将 H0、H3、H3-stop 在相同种子及场景流下作三种对照。按相同有效首生转移数比较闭环表现，按相同墙钟预算比较交互量与表现，并预先固定全车及长途无事故到达和事故率目标，报告首次同时达标的时间与未达标次数。', '',
        f'读出特征提取、拟合、留出分析合计 {fit["total_seconds"]:.1f} 秒。各分叉批次计算合计 {forks["fork_seconds"]:.1f} 秒，不含建图。九份临时 Actor 幅度匹配及闭环合计 {sum(v["seconds"] for v in actors["methods"].values()):.1f} 秒。前向和求导计时不含仿真与观测编码。详细分层、反向对照、共同可行子集和逐车统计见 `analysis/m6/`。','']
    atomic_write_text(ROOT/'reports/m6.md','\n'.join(lines))
    files=['fork_effects','ranking','ranking_deltas','directions','timing','actor_summary','actor_effects','actor_vehicle']
    summary={'forward_equal':actors['forward_equal'] and forks['forward_equal'],'forks':forks,
             'offline_updates':fit['offline_updates'],'fit_total_s':fit['total_seconds'],'actor_matches_s':sum(v['seconds'] for v in actors['methods'].values()),
             'tables':files,'contrasts':{}}
    for left,right in pairs:
        summary['contrasts'][left+' minus '+right]={}
        for name,dat in [('action',act(left,right)),('actor',par(left,right))]:
            summary['contrasts'][left+' minus '+right][name]={k:[float(dat[k+t]) for t in ('','_lo','_hi')] for k in ('joint','safe','incident','collision','offroad','timeout')}
    atomic_write_json(OUT/'summary.json',summary)


if __name__=='__main__':
    report()
