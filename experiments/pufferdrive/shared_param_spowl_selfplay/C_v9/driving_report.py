"""Build the fleet section of C_v9's report from completed native first lives."""
from pathlib import Path

import numpy as np
import pandas as pd
from driving_stats import ROOT, SPEC, GROUPS, STEPS, compute, save_tables
from C_v7.figures_cv7 import THEME
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

COLORS = {'R':'#687482','A':'#BF6919','B':'#1766AF','C':'#8550A9','D':'#008171'}
COHORTS = {'fixed':'固定集','independent':'C_v5 复评集','fresh':'C_v7 复评集'}
SCOPES = {'all_agents':'全车','target_all':'指定车','target_outside':'圈外指定车'}
NAMES = {'factorization':'价值分解','probability_constraint':'概率约束方案','interaction':'交互'}
BANDS = SPEC['bands'][3:]


def save(fig, stem):
    path = ROOT/'figures'/stem
    for fmt in ('pdf','png'):
        temp = path.with_suffix('.tmp')
        fig.savefig(temp,format=fmt,dpi=180,bbox_inches='tight')
        temp.replace(path.with_suffix('.'+fmt))
    plt.close(fig)


def curves(df,items,stem):
    fig,axes=plt.subplots(1,len(items),figsize=(6.4*len(items),3.65),squeeze=False)
    for ax,(band,y,title) in zip(axes[0],items):
        for i,g in enumerate(GROUPS):
            d = df[(df.band==band)&(df.model==g)].sort_values('step')
            ax.plot(d.step.values/1000,d[y].values,marker='osD^v'[i],ms=4,lw=1.55,
                    ls='--' if g=='R' else '-',color=COLORS[g],label=g)
        ax.set_xticks(np.asarray(STEPS)/1000)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        ax.set_xlabel('累计梯度更新（K）')
        ax.set_ylabel(title)
        ax.grid(axis='y',color='#E6EBEF',lw=.7)
        ax.tick_params(pad=6)
        bottom,top=ax.get_ylim()
        ax.set_ylim(max(0,bottom-(top-bottom)*.07),min(1.005,top+(top-bottom)*.07))
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=len(GROUPS),loc='upper center',
               bbox_to_anchor=(.5,1.03),columnspacing=1.5)
    fig.tight_layout(rect=(0,.01,1,.93))
    save(fig,stem)


def frontier(df):
    d=df[(df.band=='all') & (df.step==300000)].copy()
    d['frontier'] = [not (((d.incident_rate<=r.incident_rate) & (d.timeout_rate<=r.timeout_rate)) &
                        ((d.incident_rate<r.incident_rate) | (d.timeout_rate<r.timeout_rate))).any()
                     for r in d.itertuples()]
    d=d.sort_values('incident_rate')
    fig,ax=plt.subplots(figsize=(6.3,3.9))
    line=d[d.frontier]
    ax.plot(line.incident_rate,line.timeout_rate,color='#A8B3BC',linestyle='--',lw=1.2,zorder=1)
    for r in d.itertuples():
        color=COLORS[r.model]
        ax.scatter(r.incident_rate,r.timeout_rate,s=52,facecolor=color if r.frontier else 'white',edgecolor=color,lw=1.7,zorder=2)
    ax.margins(.18,.20)
    ax.grid(color='#E6EBEF',lw=.7)
    ax.set_xlabel('任意事故率')
    ax.set_ylabel('超时率')
    ax.tick_params(pad=6)
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1,decimals=1))
    fig.tight_layout()
    fig.canvas.draw()
    coords=ax.transData.transform(d[['incident_rate','timeout_rate']].to_numpy())
    offsets=np.array([(10,8),(10,-10),(-10,8),(-10,-10),(0,15),(0,-16),(17,0),(-17,0)])
    occupied=list(coords)
    for p,r in zip(coords,d.itertuples()):
        q=offsets*fig.dpi/72+p
        gaps=np.linalg.norm(q[:,None]-np.array(occupied),axis=-1).min(1)
        j=np.argmax(np.minimum(17,gaps))
        occupied.append(q[j])
        ax.annotate(r.model,(r.incident_rate,r.timeout_rate),
                    xytext=offsets[j],textcoords='offset points',ha='center',va='center',color=COLORS[r.model],weight='bold')
    save(fig,'04_efficiency_frontier')
    return d.loc[d.frontier,'model'].tolist()


def table(header, rows):
    return '\n'.join(['|'+header+'|','|---|'+'---:|'*header.count('|')]+['|'+'|'.join(map(str,r))+'|' for r in rows])


def rate(x):
    return f'{x:.2%}'


def ci(x, key='safe_success'):
    a,b,c=(x[key+'_'+q] for q in ('delta','low','high'))
    return f'{a:+.2f} [{b:+.2f}, {c:+.2f}]' if np.isfinite([a,b,c]).all() else '无分母'


def rows_at(df, **filters):
    for key,value in filters.items():
        df=df[df[key].eq(value)]
    return df


def publish(tables):
    d=tables['distance_strata']
    fleet=rows_at(d,cohort='fixed',scope='all_agents')
    final=rows_at(fleet,step=300000)
    overall=rows_at(final,band='all').set_index('model').loc[GROUPS]
    given=rows_at(d,cohort='fixed',band='all',step=300000)
    late=rows_at(tables['driving_stability'],cohort='fixed',scope='all_agents')
    pairs=tables['paired_comparisons']
    fac=tables['factorial_effects']
    with plt.rc_context(THEME):
        curves(fleet,[('all','safe_success_rate','无事故到达率')],'01_safe_arrival')
        curves(fleet,[('all','collision_rate','碰撞率'),('all','offroad_rate','出界率')],'02_incidents')
        curves(fleet,[('<100','safe_success_rate','中短途无事故到达率'),('≥100','safe_success_rate','长途无事故到达率')],'03_distance')
        efficient=frontier(fleet)

    lines=['## 全车闭环与安全约束对照']
    add=lines.append
    add('三套场景各含 256 个场景。受控车以本组确定性 Actor 的均值动作驾驶，使用默认偏好和评估种子 20261119。'
        '只统计受控车辆首个生命周期，首个生命周期结束后仍在场的车辆继续参与交互。'
        '按场景 ID 和车辆轨迹 ID 配对，复核起点距离与指定车身份。R 沿用 V8-A 原始闭环，200K 共用 C_v7-D 起点。'
        '全车、指定车和圈外指定车分别计算，三个分母不可相加。')
    def one(group,band='all'):
        return rows_at(final,model=group,band=band).iloc[0]
    def pair(name,band='all',cohort='fixed',kind='endpoint'):
        return rows_at(pairs,comparison=name,band=band,scope='all_agents',cohort=cohort,kind=kind).iloc[0]
    add('### 300K 主要终点')
    add(table('组别|无事故到达 /1,802|到达|任意事故|碰撞|出界|超时|无事故超时|长途安全 /272|碰撞/km|出界/km',
       ([g,f'{int(r.n_safe_success)} ({rate(r.safe_success_rate)})',rate(r.success_rate),rate(r.incident_rate),rate(r.collision_rate),
         rate(r.offroad_rate),rate(r.timeout_rate),rate(r.dnf_rate),
         f'{int(one(g,"≥100").n_safe_success)} ({rate(one(g,"≥100").safe_success_rate)})',f'{r.collision_per_km:.2f}',
         f'{r.offroad_per_km:.2f}'] for g,r in overall.iterrows())))
    add('任意事故为全程至少一次碰撞或出界，碰撞车与出界车可以重叠。事故后仍能到达。无事故到达、任意事故、无事故超时三者互斥且穷尽。')
    add(table('组别|速度 m/s|完成度|长停|TTC 风险|舒适代价|DDR-v4|任务回报|原生回报|总里程 km',
        ([g,f'{r.average_speed:.2f}',rate(r.route_completion),rate(r.long_stationary_rate),f'{r.ttc_risk:.4f}',f'{r.comfort:.4f}',
          f'{r.ddr_v4_return:.4f}',f'{r.task_return:.4f}',f'{r.native_return:.4f}',f'{r.distance_km:.2f}'] for g,r in overall.iterrows())))
    add('速度为到达清零前的物理速度，先车内平均再逐车平均。低于 0.5 m/s 连续至少 3 秒为长停。TTC 风险与舒适代价逐帧平均。第 k 步无事故到达时任务回报为 0.99^(k−1)，否则为零。')
    add(table('组别|事故车|碰撞事件 / 帧|出界事件 / 帧|重复事件|发生重复的车|平均 G₀|首次事故之后成本 / 事故车|之后帧数合计',
        ([g,int(r.n_incident),f'{int(r.collision_events)} / {int(r.collision_frames)}',f'{int(r.offroad_events)} / {int(r.offroad_frames)}',
          int(r.total_repeat_events),int(r.n_repeat),f'{r.g0:.4f}',f'{r.post_cost_per_incident_car:.3f}',int(r.total_post_frames)] for g,r in overall.iterrows())))
    add('同类连续事故计一次，类型切换另计一次。每辆车的重复事件总数为事件总数减首次事件，最小为零。G₀ 按 0.997 折扣到初始帧。'
        '首次事故之后的成本从下一步重新起算，保留持续和再次发生的事故。表中之后帧数仅计事故帧。各组事故车辆构成不同，条件均值不能单独解释为同车干预效果。')
    add(table('指定范围|组别|无事故到达|到达|任意事故|碰撞|出界|无事故超时|速度 m/s|完成度',
         ([SCOPES[r.scope],r.model,f'{r.n_safe_success}/{r.n} ({rate(r.safe_success_rate)})',rate(r.success_rate),rate(r.incident_rate),
           rate(r.collision_rate),rate(r.offroad_rate),rate(r.dnf_rate),f'{r.average_speed:.2f}',rate(r.route_completion)]
          for scope in ('target_all','target_outside') for r in rows_at(given,scope=scope).itertuples())))
    add('### 车辆级配对与 2×2 因子效应')
    add('每套场景集独立统计，20,000 次整场景有放回抽样，同一抽样复用于全部模型、节点与距离层。'
        '按抽中车辆总数重算概率，按总里程重算每公里事件率。比率之差用百分点，方括号为未校正多重比较的百分位 95% 区间。'
        '分层后分母为零的重采样在相应指标中不参与区间计算，实际有效次数见 CSV。仅训练 Seed 1，区间不反映新的训练种子。')
    add(table('对照|仅前者安全 / 仅后者安全|安全到达差|任意事故差|碰撞差|出界差|超时差',
        ([name,f'{r.safe_success_left_only:.0f} / {r.safe_success_right_only:.0f}',*[ci(r,k) for k in ('safe_success','incident','collision','offroad','timeout')]]
         for name in SPEC['pairs'] for r in [pair(name)])))
    add(table('对照|G₀ 差|碰撞/km 差|出界/km 差|速度差 m/s|完成度差|长停差',
        ([name,*[ci(r,k) for k in ('g0','collision_per_km','offroad_per_km','average_speed','route_completion','long_stationary')]]
         for name in ('B-A','D-C','C-A','D-B','B-R','D-R') for r in [pair(name)])))
    add(table('效应|距离|安全到达差|任意事故差|碰撞差|出界差|超时差|G₀ 差',
        ([NAMES[r.effect],'全车' if band=='all' else band+' m',*[ci(r._asdict(),k) for k in ('safe_success','incident','collision','offroad','timeout','g0')]]
         for band in ('all','<100','≥100') for r in rows_at(fac,kind='endpoint',cohort='fixed',scope='all_agents',band=band).itertuples())))
    add('分解主效应为 [(B−A)+(D−C)]/2，约束主效应为 [(C−A)+(D−B)]/2，交互为 (D−C)−(B−A)。'
        'B−A 检验累计成本目标下的价值分解。D−C 检验概率约束下将辅助目标从 Q 改成 M。C−A 与 D−B 均同时改变约束目标、事故前掩码、预算和反馈。'
        'R 仅比整套改动，未纳入主效应估计。')
    add('![无事故到达率](figures/01_safe_arrival.png)')
    add('![碰撞率与出界率](figures/02_incidents.png)')
    add('### 长途与中短途')
    add(table('300K 无事故到达数|'+'|'.join(f'{b} m（{int(one("R",b).n)}）' for b in [*BANDS,'<100','≥100']),
        ([g,*[int(one(g,b).n_safe_success) for b in [*BANDS,'<100','≥100']]] for g in GROUPS)))
    add(table('组别|中短途碰撞|中短途出界|中短途碰撞/km|中短途碰撞差 vs R|长途无事故到达差 vs R|长途超时差 vs R',
        ([g,rate(r.collision_rate),rate(r.offroad_rate),f'{r.collision_per_km:.2f}',ci(pair(g+'-R','<100'),'collision'),
          ci(pair(g+'-R','≥100')),ci(pair(g+'-R','≥100'),'timeout')] for g in 'ABCD' for r in [one(g,'<100')])))
    low=rows_at(final,band='<100')
    low=low[low.model!='R']
    best_collision='、'.join(low.loc[low.collision_rate==low.collision_rate.min(),'model'])
    both=[g for g in 'ABCD' if one(g,'≥100').safe_success_rate>=.93 and one(g).safe_success_rate>=.93]
    add(f'按起点距离分层，下界包含，上界不含。固定集新增模型中，中短途碰撞率最低为 {best_collision}（{rate(low.collision_rate.min())}）。'
        +('同时达到全车和长途无事故到达均不低于 93% 的有 '+ '、'.join(both)+'。' if both else '尚无新增组同时达到全车和长途无事故到达均不低于 93%。'))
    add('![距离层无事故到达率](figures/03_distance.png)')
    add('![任意事故率与超时率](figures/04_efficiency_frontier.png)')
    add('左下方向代表更少事故与超时。固定集 300K 按这两个维度的非支配组为 '+ '、'.join(efficient)+'（实心点）。该图只比较点估计。')
    add('### 预设节点与稳定性')
    add(table('组别|200K|225K|250K|275K|300K|五点均值|后四点|末三点|225→300K 差|五点标准差 pp|最高节点 K',
        ([g,*[rate(v) for v in rows_at(fleet,model=g,band='all').sort_values('step').safe_success_rate],
          rate(r.mean5_safe_rate),rate(r.mean4_safe_rate),rate(r.mean3_safe_rate),f'{r.change_225_300_pp:+.2f}',f'{r.sd5_pp:.2f}',
          '/'.join(str(int(t)//1000) for t in r.peak_steps.split(','))]
         for g in GROUPS for r in [rows_at(late,model=g,band='all').iloc[0]])))
    add(table('无事故到达率差|五点均值|后四点均值|末三点均值|225→300K 变化之差',
        ([name,*[ci(pair(name,kind=k)) for k in ('mean5','mean4','mean3','300K-225K')]] for name in SPEC['pairs'])))
    add('五个节点逐点等权。后四点从 225K 开始，末三点从 250K 开始。先对同一抽样中的各节点分别统计，再计算节点平均或变化。最高节点只作描述。')
    add('### 两套复评集')
    for co in ('independent','fresh'):
        subset=rows_at(d,cohort=co,scope='all_agents',step=300000)
        full=rows_at(subset,band='all')
        long=rows_at(subset,band='≥100').set_index('model')
        add(f'**{COHORTS[co]}** 共 {int(full.n.iloc[0]):,} 辆，其中 {int(long.n.iloc[0])} 辆长途。')
        add(table('300K|无事故到达|长途无事故到达|总到达|任意事故|碰撞|出界|超时|碰撞/km|出界/km',
            ([r.model,rate(r.safe_success_rate),rate(long.loc[r.model,'safe_success_rate']),rate(r.success_rate),rate(r.incident_rate),
              rate(r.collision_rate),rate(r.offroad_rate),rate(r.timeout_rate),f'{r.collision_per_km:.2f}',f'{r.offroad_per_km:.2f}']
             for g in GROUPS for r in rows_at(full,model=g).itertuples())))
        add(table('差值|无事故到达|长途无事故到达|任意事故|中短途碰撞|超时',
            ([name,ci(r),ci(pair(name,'≥100',co)),ci(r,'incident'),ci(pair(name,'<100',co),'collision'),ci(r,'timeout')]
             for name in SPEC['pairs'] for r in [pair(name,cohort=co)])))
    add('两套复评均沿用历史场景清单。R 只有历史起点和终点评估，未补造其复评中间节点。'
        '其他模型按 25K 间隔进行闭环测量。各套场景集分别报告。')
    add('[固定集学习曲线](learning_curve.csv) · [复评结果](analysis/generalization.csv) · [分层](analysis/distance_strata.csv) · '
        '[配对差](analysis/paired_comparisons.csv) · [因子效应](analysis/factorial_effects.csv) · [晚期统计](analysis/late_mean.csv) · '
        '[稳定性](analysis/driving_stability.csv) · [口径](configs/driving_analysis.json)')
    path=ROOT/'reports/driving.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n\n'.join(lines)+'\n')
    tmp.replace(path)
    print(path,flush=True)


if __name__=='__main__':
    tables=compute()
    save_tables(tables)
    publish(tables)
