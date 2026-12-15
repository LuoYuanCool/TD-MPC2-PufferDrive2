"""C_v10 fleet and mixed-policy sections. Only consume completed native evaluations."""
import argparse
from time import monotonic

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from driving_stats import ROOT, OUT, GROUPS, EXTERNAL, PAIRS, SPEC, STEPS, compute, save, hist
from C_v7.figures_cv7 import THEME
from common_sp import atomic_write_text

BANDS=SPEC['bands'][3:]
COLORS={'R':'#232C42','G':'#106AC4','W':'#CC6609','A':'#168370','B':'#AB4474','C':'#8A69B1','I':'#758938'}
TITLES={'fixed':'固定集','independent':'C_v5 复评集','fresh':'C_v7 复评集'}
ORDER=['V8-A','V9-D']+GROUPS
FOCUS=['指定车','长途','指定长途','非指定长途']
CELLS=['250_250','250_300','300_250','300_300']


def subset(df,**where):
    mask=np.ones(len(df),bool)
    for col,val in where.items():
        mask &= df[col].eq(val)
    return df[mask]


def table(header,rows):
    return '\n'.join(['|'+header+'|','|---|'+'---:|'*header.count('|')]+['|'+'|'.join(map(str,x))+'|' for x in rows])


def rate(x):
    return f'{x:.2%}'


def ci(d,key='safe_success',dec=2):
    a,b,c=[d[key+'_'+k] for k in ('delta','low','high')]
    return f'{a:+.{dec}f} [{b:+.{dec}f}, {c:+.{dec}f}]' if np.isfinite([a,b,c]).all() else '无分母'


def figsave(fig,name):
    for fmt in ('png','pdf'):
        path=ROOT/'figures'/(name+'.'+fmt)
        tmp=path.with_suffix('.partial')
        fig.savefig(tmp,format=fmt,bbox_inches='tight',dpi=180,facecolor='white')
        tmp.replace(path)
    plt.close(fig)


def curves(fleet,items,name):
    fig,axes=plt.subplots(1,len(items),figsize=(8.3 if len(items)==1 else 5.4*len(items),3.95),squeeze=False)
    for ax,(band,metric,title) in zip(axes[0],items):
        d=subset(fleet,band=band)
        for i,g in enumerate(GROUPS):
            r=subset(d,model=g).sort_values('step')
            ax.plot(r.step.to_numpy()/1000,r[metric].to_numpy(),lw=2.2 if g in ('R','G') else 1.45,
                    ms=4.4,marker='osD^vPx'[i],ls='--' if g=='W' else '-',color=COLORS[g],label=g)
        baseline=subset(d,model='V8-A',step=300000).iloc[0][metric]
        ax.axhline(baseline,color='#747D86',ls=':',lw=1.4,label='V8-A 300K')
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        ax.set_xlabel('累计梯度更新（千次）')
        ax.set_xticks(np.array(STEPS)[::2]/1000)
        ax.set_ylabel(title)
        ax.grid(axis='y',color='#DEE6ED',lw=.7)
        ax.margins(x=.03,y=.12)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=8,
               columnspacing=1.1,handlelength=1.8,fontsize=10)
    fig.tight_layout(rect=(0,.01,1,.92))
    figsave(fig,name)


def heatmap(df):
    d=subset(df,step=300000)
    piv=d.pivot(index='model',columns='band',values='safe_success_rate').loc[ORDER,BANDS]
    numbers=subset(d,model='R').set_index('band').loc[BANDS,'n']
    fig,ax=plt.subplots(figsize=(8.8,4.95))
    cells=ax.imshow(100*piv.to_numpy(),cmap='Blues',vmin=0,vmax=100,aspect='auto')
    for i,g in enumerate(ORDER):
        for j,b in enumerate(BANDS):
            pct=piv.loc[g,b]*100
            ax.text(j,i,f'{pct:.1f}%',ha='center',va='center',color='white' if pct>58 else '#19364D')
    ax.set_xticks(range(len(BANDS)),[f'{b} m\n{int(numbers[b])} 辆' for b in BANDS])
    ax.set_yticks(range(len(ORDER)),ORDER)
    ax.set_title('300K 各起始距离段无事故到达率')
    fig.tight_layout()
    figsave(fig,'04_distance_bands')


def cross_report():
    d=pd.read_csv(OUT/'crossplay/cells.csv')
    stats=pd.read_csv(OUT/'crossplay/effects.csv')
    with plt.rc_context(THEME):
        fig,axes=plt.subplots(1,2,figsize=(10.8,3.95))
        for ax,(field,label) in zip(axes,[('safe_success_rate','无事故到达率'),('dnf_rate','无事故超时率')]):
            for j,(cell,color) in enumerate(zip(CELLS,['#143D65','#77ACCC','#D39045','#895027'])):
                panel=subset(d,cell=cell).set_index('stratum').loc[FOCUS]
                x=np.arange(len(FOCUS))+.2*(j-1.5)
                ax.bar(x,panel[field],width=.184,color=color,label=cell.replace('_',' / '))
            ax.set_xticks(range(len(FOCUS)),FOCUS)
            ax.set_ylabel(label)
            ax.grid(axis='y',color='#DEE6ED',lw=.7)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,title='焦点车 / 周车（千次更新）')
        fig.tight_layout(rect=(0,.01,1,.83))
        figsave(fig,'10_crossplay')
    n=int(subset(d,stratum='指定车').iloc[0].n+subset(d,stratum='非指定长途').iloc[0].n)
    lines=['## M4　自身策略与周车策略的交叉自博弈',
           f'按场景和车辆轨迹 ID 取指定车与长途车的并集，共 {n} 辆。各车分别置于四种交通组合。'
           '同一版本的两种组合直接取正式闭环。另两种组合中，每个场景只替换一辆焦点车，周车依据实时交通状态用另一版本的共享策略重新决策。'
           '场景顺序、初始条件、槽位、默认偏好和批次与原评估相同。以下四层存在重叠，不能相加。']
    lines.append(table('分层|焦点 / 周车 K|安全到达|事故|无事故超时|碰撞率|出界率|速度 m/s|完成度',
        ([r.stratum,r.cell.replace('_',' / '),f'{r.n_safe_success}/{r.n} ({rate(r.safe_success_rate)})',r.n_incident,r.n_dnf,
          rate(r.collision_rate),rate(r.offroad_rate),f'{r.average_speed:.2f}',rate(r.route_completion)] for r in d.itertuples())))
    lines.append('以 300K 替换 250K。自身主效应对两种周车取平均，周车主效应对两种焦点车取平均。'
                 '交互为 300/300−250/300−300/250+250/250。按各分层实际包含的场景整组重采样，层内各车等权。')
    names={'focus_main':'焦点车','bg_main':'周车','interaction':'交互','joint':'共同变化'}
    lines.append(table('分层|效应|无事故到达差|任意事故差|无事故超时差|速度差 m/s',
        ([r.stratum,names[r.effect],*[ci(r._asdict(),key) for key in ['safe_success','incident','dnf','average_speed']]]
         for r in stats.itertuples() if r.effect in names)))
    long=subset(stats,stratum='长途').set_index('effect')
    a,b=long.loc['focus_main'],long.loc['bg_main']
    f=lambda r: '下降' if r.safe_success_high<0 else ('上升' if r.safe_success_low>0 else '方向尚不确定')
    lines.append(f'长途安全到达率随焦点策略更替{f(a)}，随周车策略更替{f(b)}。'
                 f'固定 250K 周车时，自身策略更替的长途安全到达差为 {ci(long.loc["focus_old_bg"])} 个百分点，'
                 f'固定 300K 周车时为 {ci(long.loc["focus_new_bg"])} 个百分点。'
                 '本项识别已训练策略在相同初始交通条件中的行为效应，无法单凭四格结果定位训练中哪条梯度导致变化。')
    rows=subset(d,stratum='长途').set_index('cell')
    lines.append(f'长途车中，保持旧焦点策略而更换周车，事故车数由 {rows.loc["250_250"].n_incident} 增至 '
                 f'{rows.loc["250_300"].n_incident}，无事故超时由 {rows.loc["250_250"].n_dnf} 变为 {rows.loc["250_300"].n_dnf}。'
                 f'相反，保持旧周车而更换焦点策略，事故车为 {rows.loc["300_250"].n_incident}，'
                 f'无事故超时为 {rows.loc["300_250"].n_dnf}。两种新旧混搭的事故数都高于同版本交通。'
                 '相同的安全到达率下降可能来自不同结局，混搭后事故数上升也提示两种策略间存在交互。'
                 '逐车数据、各条件效应与场景抽样区间见 [交叉自博弈](analysis/crossplay/effects.csv)。')
    lines.append('![焦点车与周车策略互换](figures/10_crossplay.png)')
    atomic_write_text(ROOT/'reports/crossplay.md','\n\n'.join(lines)+'\n')


def publish(tables):
    d=tables['distance_strata']
    fleet=subset(d,cohort='fixed',scope='all_agents')
    final=subset(fleet,step=300000)
    allcars=subset(final,band='all').set_index('model').loc[ORDER]
    short=subset(final,band='<100').set_index('model')
    long=subset(final,band='≥100').set_index('model')
    pairs=tables['paired_comparisons']
    late=tables['driving_stability']
    phases=tables['temporal_comparisons']
    target=subset(d,cohort='fixed',step=300000,band='all',scope='target_all').set_index('model')
    outside=subset(d,cohort='fixed',step=300000,band='all',scope='target_outside').set_index('model')
    def pair(name,band='all',cohort='fixed',kind='endpoint'):
        return subset(pairs,cohort=cohort,band=band,scope='all_agents',comparison=name,kind=kind).iloc[0]
    def delta(g,kind,band='all'):
        return subset(phases,cohort='fixed',scope='all_agents',band=band,model=g,kind=kind).iloc[0]
    def at(g,t,band='all'):
        return subset(fleet,band=band,model=g,step=t).iloc[0]
    with plt.rc_context(THEME):
        curves(fleet,[('all','safe_success_rate','全车无事故到达率')],'01_safe_arrival')
        curves(fleet,[('<100','safe_success_rate','中短途无事故到达率'),('≥100','safe_success_rate','长途无事故到达率')],'02_distance')
        curves(fleet,[('all','collision_rate','碰撞率'),('all','offroad_rate','出界率'),('all','timeout_rate','超时率')],'03_incidents')
        heatmap(fleet)
    lines=['## 正式闭环实验与驾驶表现']
    add=lines.append
    add('本轮 R 与其他六组同源，均以 V9-D 架构独立续训。V8-A 和 V9-D 是历史参考。'
        '固定集 256 张图，默认偏好，全车确定性 Actor，评估种子 20261119。只计受控车的首次生命周期，结束后仍在场的车辆继续交互。'
        '无事故到达、发生事故、无事故超时三个结局互斥。事故后可到达，碰撞与出界可重叠。')
    add('### 300K 主要节点')
    add(table('组别|安全到达 /1,802|总到达|任意事故|碰撞|出界|超时|无事故超时|中短途安全 /1,530|长途安全 /272',
       ([g,f'{r.n_safe_success} ({rate(r.safe_success_rate)})',*[rate(r[k+'_rate']) for k in ('success','incident','collision','offroad','timeout','dnf')],
         f'{short.loc[g].n_safe_success} ({rate(short.loc[g].safe_success_rate)})',f'{long.loc[g].n_safe_success} ({rate(long.loc[g].safe_success_rate)})']
        for g,r in allcars.iterrows())))
    add(table('组别|指定车安全 /256|圈外指定车安全 /224|速度 m/s|完成度|余距 m|碰撞/km|出界/km|碰撞 s/次|出界 s/次|DDR-v4',
       ([g,target.loc[g].n_safe_success,outside.loc[g].n_safe_success,f'{r.average_speed:.2f}',rate(r.route_completion),
         *[f'{r[k]:.3f}' for k in ('end_goal_distance','collision_per_km','offroad_per_km','collision_duration_s','offroad_duration_s','ddr_v4_return')]]
        for g,r in allcars.iterrows())))
    add('速度按到达清零前的速度逐车取时间均值，再在车间平均。连续同类事故计一次事件，持续时间按事故帧数乘 0.1 秒后除以对应事件总数。'
        '区间左闭右开，分组按首生初始距离固定。逐车事件数、里程、事故暴露秒数和额外分层见 [距离分层](analysis/distance_strata.csv)。')
    add('### 各组训练后段与历史对照')
    add(table('组别|250K→275K 安全差|275K→300K 安全差|50K 净差|末五点均值 ± 标准差|全程峰值|峰值更新 K',
        ([g,*(ci(delta(g,k)) for k in ['275K-250K','300K-275K','300K-250K']),
          f'{r.safe_success_mean5:.2f} ± {r.safe_success_sd5:.2f}%',f'{r.safe_success_peak:.2f}%',
          ', '.join(str(int(float(v))//1000) for v in str(r.safe_success_peak_steps).split(','))]
         for g in GROUPS for r in [subset(late,model=g,band='all',scope='all_agents').iloc[0]])))
    add('末五点取 280、285、290、295、300K 等权，标准差为五个评估值的总体标准差。峰值只描述训练过程。'
        '比例差用百分点，区间为按场景聚类、全部模型和时点共用 20,000 次配对重采样的 95% 百分位区间。'
        '每次在抽中场景内保留所有车辆，重算车辆比例与每公里事故数。区间未作多重比较校正，单次训练 Seed 1。')
    add(table('更新 K|本轮 R 安全数|历史 D 安全数|同车仅 R 安全 / 仅 D 安全|安全差|本轮 R 长途安全数|历史 D 长途安全数|长途速度差 m/s',
        ([t//1000,at('R',t).n_safe_success,at('V9-D',t).n_safe_success,f'{r.safe_success_rescue:.0f} / {r.safe_success_lost:.0f}',
          ci(r),at('R',t,'≥100').n_safe_success,at('V9-D',t,'≥100').n_safe_success,ci(pair('R-V9-D','≥100',kind=k),'average_speed')]
         for t,k in [(250000,'250K'),(275000,'275K'),(300000,'endpoint')] for r in [pair('R-V9-D',kind=k)])))
    add('![固定集全车](figures/01_safe_arrival.png)\n\n![分距离安全到达](figures/02_distance.png)\n\n![事故与超时](figures/03_incidents.png)\n\n![六个起点距离区间](figures/04_distance_bands.png)')
    add('### 配对差与安全机制 2×2 交互')
    add('按场景 ID 与 track ID 配对，检查车辆起点、身份与偏好。表中净增为同批车辆的统计差，交互项为两种表征设置下安全梯度效应之差。'
        '净增区间按固定车辆总数乘重采样率差折算。')
    names=[a+'-'+b for a,b in PAIRS]+['(R-A)-(I-C)']
    add(table('300K 对照|净增安全车 [区间]|全车安全差|中短途安全差|长途安全差|任意事故差|无事故超时差',
        ([name,ci(r,'safe_success_net',1),ci(r),ci(pair(name,'<100')),ci(pair(name,'≥100')),ci(r,'incident'),ci(r,'dnf')]
         for name in names for r in [pair(name)])))
    add('R、A、I、C 分别对应安全梯度与共享安全监督的两种开关。A 与 C 保留 PID 的共同分母，'
        'I 与 C 阻断 P/M 对共享表征的训练梯度。交互衡量显式安全项的效应是否随表征隔离而变。')
    add(table('300K 对照|总到达差|碰撞差|出界差|超时差|完成度差|速度差 m/s',
        ([name,*[ci(r,k) for k in ('success','collision','offroad','timeout','route_completion','average_speed')]]
         for name in names[:9]+[names[-1]] for r in [pair(name)])))
    add('### 后五点平均表现与单个末点')
    add(table('对照|末五点全车安全差|末五点长途安全差|末五点中短途事故差|末五点无事故超时差',
        ([name,ci(pair(name,kind='mean5')),ci(pair(name,'≥100',kind='mean5')),
          ci(pair(name,'<100',kind='mean5'),'incident'),ci(pair(name,kind='mean5'),'dnf')]
         for name in names[:9]+[names[-1]])))
    add('均值区间在相同的场景抽样中重用各节点和各策略的配对关系。300K 仍为主要比较终点。')
    add(table('R 更新 K|安全到达|事故|无事故超时|长途安全|长途事故|长途无事故超时|长途速度 m/s',
        ([t//1000,r.n_safe_success,r.n_incident,r.n_dnf,l.n_safe_success,l.n_incident,l.n_dnf,
         f'{l.average_speed:.2f}'] for t in STEPS for r,l in [(at('R',t),at('R',t,'≥100'))])))
    a,b,c,e=[at('R',t) for t in (265000,270000,295000,300000)]
    add(f'R 的训练过程有明显起伏。265K 至 270K 安全到达从 {a.n_safe_success:,} 变为 {b.n_safe_success:,}，'
        f'无事故超时从 {a.n_dnf} 变为 {b.n_dnf}，同一阶段事故车辆从 {a.n_incident} 变为 {b.n_incident}。'
        f'295K 的安全到达为 {c.n_safe_success:,} 辆，最后 5K 净变化 {e.n_safe_success-c.n_safe_success:+} 辆。'
        '只观察 250K、275K 和 300K 会低估阶段内波动。')
    add('### 同车三类结局转移')
    tm=subset(tables['transition_matrices'],cohort='fixed',scope='all_agents')
    add('下列矩阵每行按起始结局分组，每格三项依次为后续安全到达、发生事故、无事故超时。'
        '完整转移与分层见 [转移矩阵](analysis/transition_matrices.csv) 和 [逐车记录](analysis/outcomes_fixed.csv)。')
    add(table('分层|变化|原安全到达|原事故|原无事故超时',
        (['全车' if band=='all' else '长途',x+' → '+y,*[' / '.join(str(v) for v in subset(r,initial=k)['count'])
           for k in ('safe','incident','clean_timeout')]] for band in ('all','≥100')
         for x,y in [('R@250K','R@275K'),('R@275K','R@300K'),('R@250K','R@300K'),
                     ('R@300K','G@300K'),('W@300K','G@300K'),('R@300K','A@300K'),('R@300K','I@300K')]
         for r in [subset(tm,band=band,source=x,destination=y)])))
    def moved(t0,t1,start,end,band='all'):
        return int(subset(tm,band=band,source=f'R@{t0}K',destination=f'R@{t1}K',
                          initial=start,final=end)['count'].item())
    add(f'R 在 250K 至 275K 有 {moved(250,275,"incident","safe")} 辆事故车转为安全到达，'
        f'另有 {moved(250,275,"incident","clean_timeout")} 辆事故车变为无事故超时。'
        f'新增的无事故超时还包括原本能安全到达的 {moved(250,275,"safe","clean_timeout")} 辆车。'
        f'275K 至 300K，原本安全到达的车辆中有 {moved(275,300,"safe","incident")} 辆转为事故，'
        f'其中 {moved(275,300,"safe","incident","<100")} 辆为中短途。'
        f'同期由安全到达转为无事故超时的 {moved(275,300,"safe","clean_timeout")} 辆中，'
        f'长途占 {moved(275,300,"safe","clean_timeout","≥100")} 辆。'
        '后段的事故增加和通行能力下降集中在不同车辆上。')
    add('### 预先指定的 300K 复评集')
    add(table('场景集|组别|全车安全到达|中短途安全|长途安全|碰撞|出界|超时|速度 m/s|相对 V8-A 安全差',
        ([TITLES[c],g,f'{r.n_safe_success}/{r.n} ({rate(r.safe_success_rate)})',rate(b.safe_success_rate),
          rate(l.safe_success_rate),rate(r.collision_rate),rate(r.offroad_rate),rate(r.timeout_rate),f'{r.average_speed:.2f}',
          ci(pair(g+'-V8-A',cohort=c)) if g in GROUPS else '历史参考']
         for c in ('independent','fresh') for g in ORDER for f in [subset(d,cohort=c,scope='all_agents',model=g,step=300000)]
         for r,b,l in [[subset(f,band=v).iloc[0] for v in ('all','<100','≥100')]])))
    add(table('复评对照|第一套全车安全差|第二套全车安全差|第一套长途安全差|第二套长途安全差',
       ([name,*(ci(pair(name,b,c)) for b in ('all','≥100') for c in ('independent','fresh'))]
        for name in names[:9]+[names[-1]])))
    add('两套复评独立计算。各曲线、分层、同车变化及每次可计算重采样数量分别见 [学习曲线](learning_curve.csv)、'
        '[复评](analysis/generalization.csv)、[配对](analysis/paired_comparisons.csv) 和 [分段变化](analysis/temporal_comparisons.csv)。')
    add('### 研究目标完成度')
    add(table('组别|全车 ≥92%|长途 ≥93%|碰撞 ≤4.5%|出界 ≤2%|超时 ≤3%|安全到达下降 ≤1 个百分点',
      ([g,*['达成' if x else '未达' for x in (r.n_safe_success>=1658,long.loc[g].n_safe_success>=253,
            r.collision_rate<=.045,r.offroad_rate<=.02,r.timeout_rate<=.03,delta(g,'300K-250K').safe_success_delta>=-1.)]]
       for g in GROUPS for r in [allcars.loc[g]])))
    atomic_write_text(ROOT/'reports/driving.md','\n\n'.join(lines)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cross-only',action='store_true')
    args=cli.parse_args()
    if not args.cross_only:
        publish(compute())
    cross_report()
