"""Closed-loop figures and a Markdown section for the C_v8 report."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from C_v7.figures_cv7 import THEME, MID, GRID

ROOT=Path(__file__).resolve().parent
STYLE={
    'D0':('#405974','o','--'), 'C':('#00756F','D','-'),
    'R':('#405974','s','--'), 'E':('#7D4095','v','-'),
    'A':('#B74B12','^','-'), 'B':('#1559B8','o','-'),
}
PANELS=[('D0','C'),('R','E','A','B')]
BANDS=['<25','25–50','50–100','100–150','150–200','≥200','<100','≥100']
COHORT={'fixed':'固定验证集','independent':'C_v5 既有复评集','fresh':'C_v7 新场景复评集'}


def curves(rows, panels, heading, stem):
    fig,axes=plt.subplots(2,2,figsize=(13.3,8.9),squeeze=False)
    fig.subplots_adjust(left=.074,right=.978,bottom=.122,top=.775,wspace=.19,hspace=.43)
    fig.text(.04,.937,heading,weight='bold',fontsize=18)
    labels=['D0  历史 D','C  条件时间','R  续训对照','E  过程梯度减半','A  长度重权','B  真实编码']
    active={g for g,x in rows.groupby('model') if g in ('C','D0') or x.step.max()>200000}
    handles=[Line2D([],[],lw=2,ms=6,color=c,marker=m,ls=ls,label=label)
             for (g,(c,m,ls)),label in zip(STYLE.items(),labels) if g in active]
    fig.legend(handles=handles,ncol=len(handles),loc='upper left',bbox_to_anchor=(.032,.9),columnspacing=1.6)
    for pair,(scope,band,metric,name) in zip(axes,panels):
        sub=rows[(rows.scope==scope)&(rows.band==band)&rows.model.isin(active)]
        low,high=sub[metric].min(),sub[metric].max()
        extent=max(.008,(high-low)*.15)
        for j,(ax,gs) in enumerate(zip(pair,PANELS)):
            ax.set_title(f'{name}   ·   '+('从零训练' if j==0 else '200K 共同起点续训'),loc='left',fontsize=12)
            ax.grid(axis='y',color=GRID,lw=.75)
            for g in gs:
                line=sub[sub.model==g].sort_values('step')
                if line.empty:
                    continue
                color,marker,ls=STYLE[g]
                ax.plot(line.step/1000,line[metric],marker=marker,color=color,ls=ls,lw=2.1,ms=6,mec='white',mew=.55)
            if not sub.model.isin(gs).any():
                ax.text(.5,.5,'尚无已完成的续训评估',ha='center',va='center',transform=ax.transAxes,color=MID)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1 if high-low<.12 else 0))
            ax.set_ylim(max(0,low-extent),min(1.,high+extent))
            ax.set_xticks(np.arange(200,301,25) if j else np.arange(50,301,50))
            ax.set_xlim((196,304) if j else (44,306))
            ax.tick_params(pad=6)
    fig.text(.52,.05,'累计正式梯度更新（千次）',ha='center',color=MID)
    fig.text(.04,.014,'固定 256 个场景。按首生车辆等权，同行两图共用纵轴。横轴左列 50–300K，右列 200–300K。',color=MID,fontsize=9.5)
    path=ROOT/'figures'/(stem+'.png')
    tmp=path.with_suffix('.partial')
    fig.savefig(tmp,format='png',dpi=165,facecolor='white')
    tmp.replace(path)
    plt.close(fig)


def table(header,rows):
    lines=['|'+header+'|','|---|'+'---:|'*header.count('|')]
    lines.extend('|'+'|'.join(map(str,row))+'|' for row in rows)
    return '\n'.join(lines) if len(lines)>2 else ''


def rate(x):
    return f'{x:.2%}'


def interval(r,k='safe_success'):
    return f'{r[k+"_delta"]:+.2f} [{r[k+"_low"]:+.2f}, {r[k+"_high"]:+.2f}]'


def publish(tables,partial):
    rows=tables['distance_strata']
    fixed=rows[rows.cohort=='fixed']
    pair=pd.concat([tables['paired_comparisons'],tables['paired_by_distance']],ignore_index=True)
    primary=pair[pair.kind=='primary']
    with plt.rc_context(THEME):
        curves(fixed,[('all_agents','all','safe_success_rate','全车无事故到达率 · 1,802 辆'),
                      ('target_outside','all','safe_success_rate','圈外指定车无事故到达率 · 224 辆')],
               '全车与圈外指定车的无事故到达率','learning_curve')
        curves(fixed,[('all_agents','≥100','safe_success_rate','长途 ≥100 m · 272 辆'),
                      ('all_agents','<100','safe_success_rate','中短途 <100 m · 1,530 辆')],
               '初始任务距离与无事故到达率','distance_learning')
        curves(fixed,[('all_agents','all','collision_rate','碰撞率'),('all_agents','all','offroad_rate','出界率')],
               '固定车队的碰撞率与出界率','safety_learning')

    sections=['## 统一闭环评估与同车配对']
    add=sections.append
    if partial:
        add('**阶段数据。** 仅展示已经落盘的节点。共用起点不能视为已经完成本组续训。')
    if not primary.empty:
        z=primary.iloc[0]
        add(f'**主对照为固定集 300K 的长途无事故到达率。** C 为 {int(z.safe_a)}/{z.n}（{rate(z.safe_a/z.n)}），'
            f'原 C_v7-D（D0）为 {int(z.safe_b)}/{z.n}（{rate(z.safe_b/z.n)}）。'
            f'C 相比 D0 救回 {int(z.rescue)} 辆、转失 {int(z.lost)} 辆，差 {interval(z)} 个百分点。')
    add('所有受控车辆使用各自模型的默认偏好、确定性共享 Actor。仅统计首生。无事故到达要求到达且全程没有碰撞或出界。'
        '无事故超时指无碰撞、无出界、未到达。碰撞和出界允许重叠。主表使用各车在到达清零前的物理速度时间均值，再按车等权平均。'
        'D0 的驾驶结果使用 C_v7 原始逐车表。R、A、B、E 共用 D0 的 200K 快照和起点评估。')
    add('以 scenario_id 和 track_id 一一配对。每套场景集内按场景整体有放回抽取 20,000 次，所有模型、节点与分层复用同一批抽样。'
        '每次按抽中车辆总数计算比例，按抽中总里程计算每公里事件数。差值为前者减后者，比例差用百分点，方括号为未作多重比较校正的百分位 95% 区间。'
        '所有结果均为训练 Seed 1。区间仅反映场景抽样不确定性。')
    add('### 固定集 · 全车及指定车')
    fleet=fixed[(fixed.scope=='all_agents') & (fixed.band=='all')]
    shared=fleet.model.isin(('R','E','A','B')) & fleet.step.eq(200000)
    summary=fleet[fleet.step.isin((200000,300000)) & ~shared]
    add(table('组别|无事故到达 /1,802|总到达|碰撞|出界|超时|无事故超时|碰撞/km|出界/km|速度 m/s|完成度',
              ([r.label,f'{r.n_safe_success} ({rate(r.safe_success_rate)})',rate(r.success_rate),rate(r.collision_rate),
                rate(r.offroad_rate),rate(r.timeout_rate),rate(r.dnf_rate),f'{r.collision_per_km:.2f}',f'{r.offroad_per_km:.2f}',
                f'{r.average_speed:.2f}',rate(r.route_completion)] for r in summary.itertuples())))
    add(table('组别|长停|未进 3 m 超时|进 3 m 后超时|2–3 m 超时|末端余距 m|任务回报|过程回报|终点奖励|DDR-v4',
              ([r.label,rate(r.long_stationary_rate),r.n_timeout_never_3m,r.n_timeout_after_3m,r.n_timeout_2_3m,
                f'{r.end_goal_distance:.2f}',f'{r.task_return:.4f}',f'{r.process_return:.4f}',f'{r.task_reward:.4f}',f'{r.ddr_v4_return:.4f}']
               for r in summary.itertuples())))
    add('长停按车速低于 0.5 m/s 连续至少 3 秒计。2–3 m 仅指超时时余距。任务回报为第 k 步无事故到达时的 0.99^(k−1)，失败为零。'
        '过程回报与真实终点奖励之和等于 DDR-v4 累计回报。四组共同起点仅列 D0@200K。')
    targets=fixed[(fixed.scope!='all_agents') & (fixed.band=='all') & (fixed.step==300000)]
    if len(targets):
        add(table('300K|指定车|无事故到达|到达|碰撞|出界|无事故超时|速度 m/s|完成度',
                  ([r.model,'圈外' if r.scope=='target_outside' else '全部',f'{r.n_safe_success}/{r.n} ({rate(r.safe_success_rate)})',
                    rate(r.success_rate),rate(r.collision_rate),rate(r.offroad_rate),rate(r.dnf_rate),
                    f'{r.average_speed:.2f}',rate(r.route_completion)] for r in targets.itertuples())))
    add('![无事故到达曲线](figures/learning_curve.png)')
    add('![碰撞与出界](figures/safety_learning.png)')
    add('### 按首生初距分层')
    distances=fixed[(fixed.scope=='all_agents') & (fixed.band.isin(BANDS))]
    bands=distances.pivot(index='label',columns='band',values='n_safe_success')
    n=distances.groupby('band').n.first()
    add(table('无事故到达数|'+'|'.join(f'{b} m（{n[b]}）' for b in BANDS),
              ([tag]+[int(bands.loc[tag,b]) for b in BANDS] for tag in summary.label)))
    add('区间下界含、上界不含。末两档分别汇总中短途和长途。')
    add('![长途与中短途](figures/distance_learning.png)')
    add('### 300K 节点与训练后期变化')
    comps=pair[(pair.cohort=='fixed') & (pair.scope=='all_agents')]
    def comp_table(df):
        return table('前者减后者|范围|救回|转失|净增|无事故到达差|碰撞差|出界差|无事故超时差',
                     ([r.comparison,'全车' if r.band=='all' else r.band+' m',f'{r.rescue:g}',f'{r.lost:g}',f'{r.net:+g}',
                       *[interval(r._asdict(),k) for k in ['safe_success','collision','offroad','dnf']]] for r in df.itertuples()))
    add(comp_table(comps[comps.kind.isin(['endpoint','primary']) & comps.band.isin(['all','<100','≥100'])]))
    add(table('300K 事件/km 差|碰撞|出界|总到达差（百分点）',
              ([r.comparison,*[interval(r._asdict(),k) for k in ['collision_per_km','offroad_per_km','success']]]
               for r in comps[(comps.kind=='endpoint') & (comps.band=='all')].itertuples())))
    add('下表按 200、225、250、275、300K 五个节点等权计算。每次抽样先重算每个节点的比率，再求均值。最低和最高仅描述观测点。'
        '时间标准差衡量五节点波动。变化为 300K 减 200K，在无事故到达指标上正值表示提高。')
    late=tables['late_mean']
    ix=late[(late.scope=='all_agents') & late.band.isin(['all','≥100','<100'])]
    add(table('组|范围|200K|最低|最高|300K|均值及区间|时间标准差|变化及区间（百分点）',
              ([r.model,'全车' if r.band=='all' else r.band+' m',rate(w.safe_b/w.n),rate(r.safe_success_rate_min),
                rate(r.safe_success_rate_max),rate(w.safe_a/w.n),f'{rate(r.safe_success_rate)} [{rate(r.safe_success_rate_low)}, {rate(r.safe_success_rate_high)}]',
                rate(r.safe_success_rate_sd_nodes),interval(w)]
               for r in ix.itertuples()
               for w in [comps[(comps.comparison==r.model+'@300K - '+r.model+'@200K') & (comps.band==r.band)].iloc[0]])))
    add('变化之差为前者的 300K 减 200K，再扣除后者同段变化。正值表示前者提高更多或下降更少。')
    block=comps[comps.kind.isin(['late','change_difference']) & comps.band.isin(['all','≥100','<100'])].copy()
    if len(block):
        block['contrast']=block.comparison.str.replace('@change','',regex=False).str.replace('@mean','',regex=False)
        add(table('对照|范围|五点均值差及区间（百分点）|变化之差及区间（百分点）',
                  ([tag,'全车' if band=='all' else band+' m',interval(x[x.kind=='late'].iloc[0]),interval(x[x.kind=='change_difference'].iloc[0])]
                   for (tag,band),x in block.groupby(['contrast','band'],sort=False) if len(x)==2)))
    add('### 两套复评场景')
    for cohort in ('independent','fresh'):
        gen=tables['generalization']
        x=gen[(gen.cohort==cohort) & (gen.scope=='all_agents') & (~gen.model.isin(('R','E','A','B')) | gen.step.ne(200000))]
        ext=rows[(rows.cohort==cohort) & (rows.scope=='all_agents') & (rows.band=='≥100')].set_index('label')
        add(f'**{COHORT[cohort]}**　{x.n.iloc[0]:,} 辆首生车，其中 {ext.n.iloc[0]} 辆长途车。')
        add(table('组别|无事故到达|长途无事故到达|到达|碰撞|出界|超时|无事故超时|碰撞/km|出界/km',
                  ([r.label,f'{r.n_safe_success} ({rate(r.safe_success_rate)})',f'{ext.loc[r.label,"n_safe_success"]} ({rate(ext.loc[r.label,"safe_success_rate"])})',
                    rate(r.success_rate),rate(r.collision_rate),rate(r.offroad_rate),rate(r.timeout_rate),rate(r.dnf_rate),
                    f'{r.collision_per_km:.2f}',f'{r.offroad_per_km:.2f}'] for r in x.itertuples())))
        add(comp_table(pair[(pair.cohort==cohort) & (pair.scope=='all_agents') & pair.band.isin(['all','≥100']) & (pair.kind=='endpoint')]))
    add('复评场景沿用历史名单，两套场景均有历史评估记录。各场景集分别配对，不将三个集合混合处理。')
    add('[全部节点与三种分母](learning_curve.csv) · [分距离](analysis/distance_strata.csv) · [全车与目标车配对](analysis/paired_comparisons.csv) · [分层配对](analysis/paired_by_distance.csv) · [五节点汇总](analysis/late_mean.csv) · [复评](analysis/generalization.csv) · [统计协议](configs/driving_analysis.json)')
    dst=ROOT/'reports/driving.md'
    tmp=dst.with_suffix('.partial')
    tmp.write_text('\n\n'.join(filter(None,sections))+'\n')
    tmp.replace(dst)
    print('Report section',dst,flush=True)
