"""Generate Chinese report and publication plots from M4's tables."""
from datetime import datetime
from setup_m4 import *
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

LABEL={'fixed':'固定','independent':'复评一','fresh':'复评二'}
COL={'fixed':'#126C76','independent':'#455996','fresh':'#A44720'}
MUTE='#546576'
plt.rcParams.update({'font.family':FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),
                     'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#BBC8D0','axes.labelcolor':MUTE,
                     'text.color':'#122D39','xtick.color':MUTE,'ytick.color':'#122D39','font.size':10})
def table(lines,heads,rows):
    lines.extend(['','| '+' | '.join(heads.split())+' |','|---|'+'---:|'*(len(heads.split())-1)])
    for fields in rows:
        assert len(fields)==len(heads.split()),fields
        lines.append('| '+' | '.join(str(q) for q in fields)+' |')
    lines.append('')

def interval(row,col='delta',d=2):
    return f'{row[col]:+.{d}f} [{row.lo95:+.{d}f}, {row.hi95:+.{d}f}]'

def pair(r,d=2):
    return f'{r.O0:.{d}f}→{r.O1:.{d}f}'

def fig_axes(n,keys):
    fig,axes=plt.subplots(1,n,figsize=(12,1.8+len(keys)*.37),sharey=True)
    fig.subplots_adjust(top=.835,bottom=.137,left=.14,right=.98,wspace=.15)
    for ax in axes:
        ax.grid(axis='x',color='#d8e4eb',alpha=.7,lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y',length=0,pad=10)
        ax.set_ylim(len(keys)-.4,-.7)
        ax.set_yticks(range(len(keys)),[LABEL[c]+'    '+g for c,g in keys])
        for j in range(1,len(keys)):
            if keys[j][0]!=keys[j-1][0]:ax.axhline(j-.5,color='#cddbe1',lw=.9)
    return fig,axes

def plots(keys,p,r):
    fig,axes=fig_axes(3,keys)
    for ax,k,title in zip(axes,['safe_success','incident','dnf'],['无事故到达','发生事故','无事故超时']):
        ax.axvline(0,color='#647484',lw=.95)
        ext=.2
        for j,(c,g) in enumerate(keys):
            row=p.loc[c,g,'all',k]
            ax.plot([row.lo95,row.hi95],[j,j],color=COL[c],lw=1.7)
            ax.scatter([row.delta],[j],color=COL[c],s=30,zorder=3)
            ext=max(ext,abs(row.lo95),abs(row.hi95))
        ax.set_title(title,pad=11,fontsize=12)
        ax.set_xlim(-ext*1.15,ext*1.15)
        ax.set_xlabel('O1 − O0（百分点）')
    fig.text(.045,.955,'修正回放速度后，受控对象的首生结局如何变化？',fontsize=16,weight='bold')
    fig.text(.045,.9,'同模型配对差和 95% 场景聚类区间   /   固定集 1,802 辆    复评一 1,691 辆    复评二 1,843 辆',color=MUTE)
    fig.savefig(OUT/'outcomes.png',dpi=175,bbox_inches='tight')
    plt.close(fig)
    fig,axes=fig_axes(2,keys)
    for ax,k,title in zip(axes,['long','steer'],['纵向动作','转向动作']):
        ax.set_xscale('log')
        for j,(c,g) in enumerate(keys):
            pairrows=[r.loc[c,g,k+suffix,k+'_abs_da'] if (c,g,k+suffix,k+'_abs_da') in r.index else {'mean':0} for suffix in ('_sat','_unsat')]
            if min(q['mean'] for q in pairrows)>0:
                ax.plot([q['mean'] for q in pairrows],[j,j],color='#cad7df',lw=1.4)
            for q,col,txt,mark in zip(pairrows,['#A44720','#126C76'],['O0 已饱和','O0 未饱和'],['s','o']):
                if q['mean']<=0:continue
                if q.lo95>0:ax.plot([q.lo95,q.hi95],[j,j],color=col,lw=1)
                ax.scatter([q['mean']],[j],s=32,color=col,marker=mark,label=txt if j==0 else None,zorder=4)
        if k=='long':
            ax.set_xticks([.04,.06,.1,.2,.4,.6,1],['0.04','0.06','0.1','0.2','0.4','0.6','1'])
        else:
            ax.set_xticks([.0003,.001,.003,.01,.03,.1,.3],['0.0003','0.001','0.003','0.01','0.03','0.1','0.3'])
        ax.set_xlabel('平均绝对动作变化（对数轴）')
        ax.set_title(title,pad=11,fontsize=12)
    axes[1].legend(loc='lower right',bbox_to_anchor=(1,1.105),ncol=2,frameon=False,fontsize=10)
    fig.text(.045,.955,'相同驾驶状态下的动作响应',fontsize=16,weight='bold')
    fig.text(.045,.90,'限 O0 实际可修正的首生帧   /   按每个动作维度的原始绝对值是否达到 0.99 分组，横线为 95% 场景聚类区间',color=MUTE)
    fig.savefig(OUT/'response.png',dpi=175,bbox_inches='tight')
    plt.close(fig)

def publish(gs):
    read=lambda name:pd.read_csv(OUT/(name+'.csv'),dtype={'scenario_id':str})
    keys=[(c,g) for c in COHORTS for g in gs]
    ix=['cohort','group']
    p=read('paired').set_index(ix+['subset','metric']).sort_index()
    s=read('changes_summary').set_index(ix+['subset']).sort_index().astype(object)
    r=read('response_summary').set_index(ix+['subset','metric']).sort_index()
    a=read('cross_seed').set_index(['cohort','branch','metric'])
    v=read('vehicle_changes')
    w=read('velocity_check').set_index(ix+['arm'])
    from combined_m4 import extra_tables
    total=extra_tables(v,gs)
    plt.ioff()
    plots(keys,p,r)
    L=[];emit=L.append
    allrows=lambda k:[p.loc[c,g,'all',k] for c,g in keys]
    name=lambda c,g:LABEL[c]+' '+g
    n=lambda c,g,k: int(round(p.loc[c,g,'all',k].num1-p.loc[c,g,'all',k].num0))
    arr=lambda c,k,branch='':[n(c,g,k) for g in gs if g.startswith(branch)]
    show=lambda x:' / '.join(f'{i:+d}' for i in x)
    positives=lambda vals:sum(i>0 for i in vals)
    lower=lambda vals:sum(i<0 for i in vals)
    moment=datetime.now().astimezone().isoformat(timespec='seconds')
    row=s.loc['fixed','D1','all']
    primary=allrows('safe_success')
    sig=sum(q.lo95>0 or q.hi95<0 for q in primary)
    safety=sum(q.lo95>0 or q.hi95<0 for q in allrows('incident'))
    common_up=[g for g in gs if all(n(c,g,'safe_success')>0 for c in COHORTS)]
    emit('# M4　全速域回放速度修正与六项环境核验\n')
    emit(f'{moment}　C_v12 冻结策略 @300K　·　{"、".join(gs)}　·　{len(v):,} 个模型内首生车配对\n')
    from threshold import compare,coverage
    cov=coverage(v,keys)
    t=compare(v,keys)
    from environment_report import environment
    headline=environment(gs,v,table,LABEL)
    emit('**更正**　[原版 M4](../REPORT_M4.md) 只修正了 ≥1 m/s 的回放槽。全速域版将 1 m/s 限于分层，独立重跑全部 O0/O1。此前的连续有效记录核对没有覆盖已消失对象。\n')
    emit('**环境核验**　'+headline+' 详见 [六项核验、分母与反例](ENVIRONMENT.md) 和 [正式 Replay 对齐](REPLAY.md)。\n')
    emit('**训练建议**　'+decision(gs,keys,n,sig,common_up,r,s)+'\n')
    precision=('所有单模型、单场景集的无事故到达率差与事故率差的 95% 区间均包含零。'
               if sig==safety==0 else f'单模型、单场景集的无事故到达率和事故率差分别有 {sig} 和 {safety} 个 95% 区间未含零。')
    emit(f'按 {"、".join(gs)} 顺序，无事故到达的净变化为固定集 **{show(arr("fixed","safe_success"))}** 辆，复评一 **{show(arr("independent","safe_success"))}** 辆，复评二 **{show(arr("fresh","safe_success"))}** 辆。{precision}\n')
    t0=total.loc['D_mean','safe_success']
    t1=total.loc['B_mean','safe_success']
    emit(f'**合并结果**　 合并三套场景并按清单分层重抽后，D 分支无事故到达率平均变化 {interval(t0,"delta_pp")} 个百分点，B 分支为 {interval(t1,"delta_pp")} 个百分点。方括号为 95% 场景聚类区间。按 ≥1 m/s 分层，移动回放对象直接碰撞车次在全部配对中从 {v.O0_direct.sum()} 变为 {v.O1_direct.sum()}。目前没有证据表明平均收益来自普遍减少这类碰撞。\n')
    emit(f'**模型响应与实际结局**　 同状态下，速度修正改变了 Actor 的动作，也改变了模型的风险预测。{sum(j.delta<0 for j in allrows("incident"))}/{len(keys)} 个组合的事故车减少，每公里事故次数只有 {sum(j.delta<0 for j in allrows("events_per_km"))}/{len(keys)} 个组合减少。两项指标的差别来自事故反复发生和行驶距离变化。后续若做训练消融，建议单独改变训练与评估输入中的同一速度通道，保持 DDR、任务目标和其他训练设置一致，按种子复核无事故到达、每公里事故及直接碰撞。\n')
    if 'D3' not in gs:
        emit('B3 已纳入。截止本轮汇总，D3 的 300K 完整三套归档尚未就绪，D 分支只有两个训练种子。未使用中间权重。\n')
    emit('![三类互斥首生结局的净变化和场景聚类区间](outcomes.png)\n')
    emit('## 低于 1 m/s 的修正对结论有多大影响\n')
    emit('旧版在写入速度前要求速率 ≥1 m/s，因而漏掉全部有效低速移动。这里仅在统计中保留 1 m/s 分层。按原生角色筛出回放实体，只要连续有效且位移非零就写入，包括低于 0.05 m/s 的记录。零位移和真正的静态角色不改。微小位移可能包含定位噪声，不能据此断定对象有主动运动。\n')
    low_rates=r.xs(('low_only','action_gt_1e_minus_5_pct'),level=('subset','metric'))['mean']
    d1c=cov.loc['fixed','D1','O0']
    o1c=cov.xs('O1',level='arm').sum()
    emit(f'**低速修正已实际进入模型。** O1 共改 {o1c.edits:,} 个首生邻车槽，低速 {o1c.low_slots:,} 个，其中低于 0.05 m/s 的有 {o1c.sub005_slots:,} 个。初帧保留 {o1c.initial_no_history_slots:,} 个无前史移动槽，之后保留 {o1c.later_no_history_slots:,} 个。所有逐帧移动槽均能归入低速修正、至少 1 m/s 修正或无有效前史。[逐组覆盖](coverage.csv) 也列出 O0 可改槽。\n')
    emit(f'固定 D1 的 O0 有 {d1c.low_slots:,} 个可改低速槽，其中 {d1c.sub005_slots:,} 个速率低于 0.05 m/s。有 {d1c.low_only_frames:,} 帧只修正低速，另有 {d1c.mixed_frames:,} 帧同时修正两层。全部组合中，只修正低速的 {v.O0_low_only_frames.sum():,} 帧有 {low_rates.min():.1f}%–{low_rates.max():.1f}% 的动作变化超过 10⁻⁵（各组合比例范围）。同状态下有响应，闭环净收益仍须逐车核对。\n')
    emit(f'**相对旧 O1 的增量。** 两版共有的 {t.n.sum():,} 个模型内配对，O0 的逐车结局、里程、事件及历史暴露对齐。单独放开低速修正后，{t.gained.sum()} 对转为无事故到达，{t.lost.sum()} 对失去无事故到达，净变化 {t["diff"].sum():+d} 对。下表的差值单独比较新旧 O1，主实验仍比较本次同流程 O1−O0。仅本次及原版均已归档的模型参与增量比较。[增量区间](threshold_compare.csv) · [增量逐车](threshold_cars.csv)\n')
    table(L,'场景集/模型 O0低速槽 O0仅低速帧 O0可改帧 无事故到达O0→旧O1→新O1 新旧救回/转失 新旧差[95%]百分点',[
        [name(z.cohort,z.group),*map(int,cov.loc[(z.cohort,z.group,'O0'),['low_slots','low_only_frames','edit_frames']]),
         f'{z.O0}→{z.prior_O1}→{z.full_O1}',f'{z.gained} / {z.lost}',interval(pd.Series(z._asdict()))] for z in t.itertuples()])

    emit('## 1　同一 CPU 流程的配对闭环\n')
    emit('固定、复评一（independent）、复评二（fresh）各 256 个场景，每个模型分别有 1,802、1,691、1,843 个受控首生。下文“车”沿用原评估的统计单位，含受控行人及骑行者。场景和车辆在模型间复用。表中箭头从 O0 指向 O1，差值均为 O1−O0。每车全程只要出现过事故就归入事故，事故与到达同帧也计事故。救回表示从事故或无事故超时转为无事故到达，转失反向计数。')
    rows=[]
    for c,g in keys:
        z=[p.loc[c,g,'all',k] for k in ['safe_success','incident','dnf']]
        q=z[0]
        rows.append([name(c,g),*(f'{j.num0:.0f}→{j.num1:.0f}' for j in z),pair(q),interval(q),interval(z[1]),f'{q.rescued} / {q.lost}'])
    table(L,'场景集/模型 无事故到达 事故 无事故超时 无事故到达率% 无事故到达差[95%] 事故率差[95%] 救回/转失',rows)
    emit('各率的差和区间单位为百分点。碰撞、出界按首生是否发生分别计，可重叠。总到达含事故后到达。每公里事故按连续碰撞段与出界段的段数之和除以总实驶公里，每次抽样都重算分母。速度先按每辆车的实跑帧取推进后速度均值，再按车等权。完成度沿用原评估定义，到达为 1，未到达用 1 减末距与初距之比，限在 [0,1]。')
    table(L,'场景集/模型 碰撞% 出界% 无事故超时% 总到达% 事故/公里 速度m/s 完成度%',[
        [name(c,g)]+[pair(p.loc[c,g,'all',k],3 if k in ('events_per_km','average_speed') else 2)
         for k in ('collision','offroad','dnf','success','events_per_km','average_speed','route_completion')] for c,g in keys])
    emit('### 各训练种子的方向\n')
    emit('每格先按种子号列净增车辆。分支均差为各模型的等权配对率差，使用相同场景抽样。区间只反映场景变动，不能衡量重新训练的方差。')
    table(L,'场景集/分支 无事故到达净增 事故车净增 无事故超时净增 无事故到达均差[95%] 事故率均差[95%]',[
        [name(c,b),*(show(arr(c,k,b)) for k in ('safe_success','incident','dnf')),
            *(interval(a.loc[c,b,k],'mean_delta') for k in ('safe_success','incident'))] for c in COHORTS for b in 'BD'])
    fd=a.loc['fresh','D','safe_success']
    fi=a.loc['fresh','D','incident']
    emit(f'复评二的 D 分支无事故到达率变化 {interval(fd,"mean_delta")} 个百分点，事故率变化 {interval(fi,"mean_delta")} 个百分点。各套结果分开解释。\n')
    emit('### 三套场景合看（补充分析）\n')
    emit('三套清单共 768 个不重复场景，每个模型 5,336 辆首生车。按车等权合并三套清单，每套内部独立整场景重抽 256 次，共生成 20,000 个分层样本，各模型共享同一次抽样。最后两行是种子等权均值。此表用于描述合并后的方向，包含固定集，不构成另一套独立验证。')
    rows=[]
    for g in [*gs,'B_mean','D_mean']:
        rows.append([g.replace('_mean',' 均值'),*(interval(total.loc[g,k],'delta_pp') for k in ('safe_success','incident','dnf','direct'))])
    table(L,'模型 无事故到达差[95%] 事故率差[95%] 无事故超时差[95%] ≥1m/s直接碰撞率差[95%]',rows)
    emit('### 出发时到目标的距离\n')
    emit('下表按初距分层，格内为无事故到达净增车辆。各层分母对所有模型相同。完整分层和全部驾驶指标的原值、分母、配对差及区间见 [paired.csv](paired.csv)，另列 100 米以下与 100 米及以上。')
    dist=['0_25','25_50','50_100','100_150','150_200','200plus']
    distrow=[]
    for c in COHORTS:
        sub=v[(v.cohort==c)&(v.group==gs[0])]
        counts=np.histogram(sub.start_goal_distance,[0,25,50,100,150,200,np.inf])[0]
        distrow.append([LABEL[c]+' 分母',*counts])
        for g in gs:
            line=[name(c,g)]
            for q,m in zip(counts,dist):
                if not q:line.append('—');continue
                item=p.loc[c,g,m,'safe_success']
                assert item.vehicles==q
                line.append(f'{int(item.num1-item.num0):+d}')
            distrow.append(line)
    table(L,'场景集/模型 <25m 25–50m 50–100m 100–150m 150–200m ≥200m',distrow)
    emit('## 2　哪些车辆改变了结局\n')
    emit('用 O0 整个首生是否出现过 M1 移动零速槽（≥1 m/s）预先分组。即使 O1 改变了首生长度、可见性或交通关系，两列分母始终用相同的 O0 车辆。初帧可判为暴露，但没有前史时不改输入。全程分组可能包含首次事故之后才看到回放对象的车。')
    by=[]
    for c,g in keys:
        t,e,u,ne=[s.loc[c,g,k] for k in ('all','O0_exposed','O0_unexposed','neither_exposed')]
        by.append([name(c,g),f'{e.cars} / {u.cars}',f'{e.safe_rescued} / {e.safe_lost}',
            interval(p.loc[c,g,'O0_exposed','safe_success']),f'{u.safe_rescued} / {u.safe_lost}',
            f'{ne.safe_rescued} / {ne.safe_lost}',f'{t.added} / {t.removed}',f'{t.frame_increase} / {t.frame_decrease}'])
    table(L,'场景集/模型 暴露/未暴露 暴露救回/转失 暴露到达差[95%] 未暴露救回/转失 两侧均未暴露救回/转失 O1新增/退出暴露 暴露帧增/减车数',by)
    ne=s.xs('neither_exposed',level='subset')
    orig=s.xs('O0_unexposed',level='subset')
    exp=s.xs('O0_exposed',level='subset')
    emit(f'合计 {exp.cars.sum():,} 个 O0 历史暴露配对中，救回 {exp.safe_rescued.sum()} 对，转失 {exp.safe_lost.sum()} 对。O1 新增暴露 {v.exposure_added.sum()} 对，退出暴露 {v.exposure_removed.sum()} 对。各项转移率使用各自的 O0 分组分母，详见 [配对流转及区间](transitions.csv)。下文跨模型合计仅描述配对次数，同一首生车可重复计入。\n')
    emit('### 全速域暴露与间接变化\n')
    emit('上表历史暴露保持 M1 的 ≥1 m/s 口径，因此其中的未暴露车辆也可能直接接受低速修正。以下按同帧有效轨迹速率 >0 的 O0 历史可见槽分组，含无前史的初帧。O1 新增、退出单列。两边均无暴露者全程没有本车输入修正，动作或结局变化来自闭环内其他车辆的影响。')
    full0=v.O0_full_frames>0
    full1=v.O1_full_frames>0
    neither=~(full0|full1)
    d=v[neither]
    by=[]
    for c,g in keys:
        k=(v.cohort==c)&(v.group==g)
        transfers=lambda b:f'{v.rescued[k&b].sum()} / {v.lost[k&b].sum()}'
        by.append([name(c,g),f'{(k&full0).sum()} / {(k&~full0).sum()}',transfers(full0),transfers(~full0),
            f'{(k&~full0&full1).sum()} / {(k&full0&~full1).sum()}',transfers(neither), interval(p.loc[c,g,'O0_full_exposed','safe_success'])])
    table(L,'场景集/模型 暴露/未暴露 暴露救回/转失 未暴露救回/转失 新增/退出 两侧未暴露救回/转失 暴露到达差[95%]',by)
    emit(f'O0 全速域暴露 {full0.sum():,} 对，救回 {v.rescued[full0].sum()}，转失 {v.lost[full0].sum()}。未暴露 {(~full0).sum():,} 对，救回 {v.rescued[~full0].sum()}，转失 {v.lost[~full0].sum()}。两边均未暴露 {len(d):,} 对，{d.first_action_diff.ge(0).sum():,} 对动作有变化，救回 {d.rescued.sum()}，转失 {d.lost.sum()}。该双侧分组使用了干预后信息，仅作描述。\n')

    emit('### 移动回放对象直接碰撞\n')
    emit('用原生碰撞已经成立时记录的对象身份，以及推进后同帧有效回放轨迹的速度判定。下表限 ≥1 m/s，主列按原生选中的碰撞对象去重到车。碰撞段按段首对象归类。任意接触还包括同一步满足原生重叠条件的其他对象。最后一列沿用 M1，限首次事故即碰撞且含移动回放接触。持续接触的多个帧不会按多辆车累计。')
    fields=['direct','primary_events','any_direct','contact_frames','first_incident_direct']
    table(L,'场景集/模型 直接碰撞车 碰撞段 任意接触车 接触帧 首事故直接接触车',[
        [name(c,g)]+[f'{z["O0_"+k]}→{z["O1_"+k]}' for k in fields] for c,g in keys for z in [s.loc[c,g,'all']]])
    gone=(v.O0_direct&~v.O1_direct).sum()
    new=(~v.O0_direct&v.O1_direct).sum()
    ex=v[(v.cohort=='fixed')&(v.group=='D1')]
    emit(f'直接碰撞没有一致下降。按模型内配对合计，O0 直接碰撞 {v.O0_direct.sum()} 对，O1 为 {v.O1_direct.sum()} 对，其中 {gone} 对消失、{new} 对新增。固定集 D1 从 {ex.O0_direct.sum()} 辆变为 {ex.O1_direct.sum()} 辆，原有碰撞中 {(ex.O0_direct&~ex.O1_direct).sum()} 辆避免了此类碰撞，另有 {(~ex.O0_direct&ex.O1_direct).sum()} 辆新增。不能把所有救回都归因于避开移动回放对象。\n')
    emit(f'按全部速率 >0 记录原生选中对象的直接碰撞，O0→O1 为 {v.O0_direct_full.sum()}→{v.O1_direct_full.sum()} 对。仅统计 0–1 m/s 开区间为 {v.O0_direct_low.sum()}→{v.O1_direct_low.sum()} 对。每个分层独立对车去重，同一车可落入两层。[逐模型分层](paired.csv) 中分别对应 direct_full、direct_low 与 direct。\n')
    emit('### 观测与动作何时开始分开\n')
    emit('只比较同一辆车两边首生都在场的时刻。表中为出现差异的车辆数及这些车首次变化的中位步，步号从 0 起，每步 0.1 秒。输入差覆盖送入模型的完整观测，随闭环演化也会反映其他车的位置变化。动作差按任一维非零，并附超过 10⁻⁵ 的结果。')
    def when(z,k):
        return f'{int(z[k+"_n"])} / {z[k+"_median"]:g}' if z[k+'_n'] else '0 / —'
    table(L,'场景集/模型 O0首次暴露 O1首次改槽 完整观测差 动作差 动作差>10⁻⁵',[
        [name(c,g)]+[when(s.loc[c,g,'all'],k) for k in ('O0_first_exposure','O1_first_edit','O1_first_obs_diff','O1_first_action_diff','O1_first_action_diff_gt_1e_minus_5')] for c,g in keys])
    emit('## 3　固定 O0 状态后的模型响应\n')
    emit('每个可修正的 O0 首生决策都保留完全相同的自车、邻车位置、道路和任务时钟。分别用原始和修正后的输入，以相同批形状重算冻结编码及确定性动作。无有效前史或没有可改槽的状态，两份输入相同，未加入下表分母。全程动作响应包含事故后帧。\n')
    emit('![纵向和转向在饱和与未饱和状态下的响应](response.png)\n')
    emit('饱和按原动作绝对值 ≥0.99 分别判定。u 表示 tanh 前的确定性输出。纵向“转弱”限 |Δu|>0.001 的帧，统计其中 |Δ动作|≤10⁻⁵ 的比例。饱和与未饱和状态本身也有差异，该分层不估计解除饱和后的驾驶收益。')
    M=lambda c,g,sub,k:r.loc[c,g,sub,k]['mean'] if (c,g,sub,k) in r.index else np.nan
    actions=[]
    for c,g in keys:
        val=lambda key,sub='all_edits':M(c,g,sub,key)
        pairv=lambda key:f'{val(key,"long_sat"):.2g} / {val(key,"long_unsat"):.2g}'
        actions.append([name(c,g),int(s.loc[c,g,'all'].O0_edit_frames),f'{val("encoding_changed_pct"):.1f}',
            f'{val("action_changed_pct"):.1f} / {val("action_gt_1e_minus_5_pct"):.1f}',
            f'{val("long_abs_da"):.3g} / {val("steer_abs_da"):.3g}',f'{val("long_sat_pct"):.1f}',
            pairv('long_abs_da'),f'{val("long_attenuated_cond_pct","long_sat"):.1f} / {val("long_attenuated_cond_pct","long_unsat"):.1f}'])
    table(L,'场景集/模型 可改帧 编码变% 动作变%/>10⁻⁵% 纵/转平均绝对差 纵饱和% 纵绝对差(饱和/未饱和) 纵转弱%(饱和/未饱和)',actions)
    changed=[M(c,g,'all_edits','action_gt_1e_minus_5_pct') for c,g in keys]
    weak=[M(c,g,'long_sat','long_attenuated_cond_pct') for c,g in keys]
    d1=lambda k:M('fixed','D1','all_edits',k)
    emit(f'**模型确实使用邻车速度。** 共 {int(s.xs("all",level="subset").O0_edit_frames.sum()):,} 个可改帧，各组有 {min(changed):.1f}%–{max(changed):.1f}% 的动作至少一维变化超过 10⁻⁵。纵向饱和时，在压缩前变化超过 0.001 的帧中，{min(weak):.1f}%–{max(weak):.1f}% 经 tanh 后变化不超过 10⁻⁵。固定 D1 的纵向、转向变化超过 10⁻⁵ 的帧分别占 {d1("long_gt_1e_minus_5_pct"):.1f}%、{d1("steer_gt_1e_minus_5_pct"):.1f}%。纵向绝对差中位数为 {r.loc["fixed","D1","all_edits","long_abs_da"]["median"]:.3g}，第 95 分位为 {r.loc["fixed","D1","all_edits","long_abs_da"]["p95"]:.3g}。少数大幅改变会抬高均值。\n')
    emit('### 用同一个动作查询，再换成各自的 Actor 动作\n')
    emit('以 z₀、z₁ 表示同一 O0 状态两种观测的编码，a₀、a₁ 为各自的 Actor 动作。对每个冻结预测 F，直接项为 F(z₁,a₀)−F(z₀,a₀)，动作项为 F(z₁,a₁)−F(z₁,a₀)，两项之和是各自动作下的总差。下表按**直接项 / 动作项 / 总差**列出均值，乘 1,000 展示。限首次事故之前及当步，排除事故后的决策。\n')
    emit('安全头 P 为五成员预测未来事故概率的平均，P 越低表示模型预计风险越低。任务价值按剩余时间掩码解码，用 0.99 折扣无事故到达。未折扣到达概率也在逐帧表中。当步事故概率使用已有四分类读出的两个事故类之和，包括同帧到达。预测量没有参与动作选择，变化不等于实际避险效果。')
    def split(c,g,k):
        return ' / '.join(f'{1000*M(c,g,"clean",k+"_"+q):+.3g}' for q in ('direct','action','total'))
    table(L,'场景集/模型 决策数 P×1000 任务价值×1000 当步事故概率×1000',[
        [name(c,g),int(s.loc[c,g,'all'].O0_clean_edits),*(split(c,g,k) for k in ['P','task_value','immediate_incident'])] for c,g in keys])
    down=sum(M(c,g,'clean','P_direct')<0 for c,g in keys)
    actdown=sum(M(c,g,'clean','P_action')<0 for c,g in keys)
    goalup=sum(M(c,g,'clean','task_value_total')>0 for c,g in keys)
    emit(f'固定动作时，{down}/{len(keys)} 组的 P 均值降低。再换成修正后的 Actor 动作，只有 {actdown}/{len(keys)} 组的动作项令 P 进一步降低。{goalup}/{len(keys)} 组任务价值总差为正。以固定 D1 为例，只改观测使 P 改变 {100*M("fixed","D1","clean","P_direct"):+.3f} 个百分点，动作变化再贡献 {100*M("fixed","D1","clean","P_action"):+.3f} 个百分点。模型对同一状态的风险判断变得更乐观，闭环中却仍有新增碰撞。\n')
    emit('正负变化可能相互抵消。[逐帧响应](observation_response.csv) 中 00、10、11 依次对应上述三次查询，u、a 各带观测版本下标。[响应汇总](response_summary.csv) 另列平均绝对差、分位数、均值的场景聚类区间、事故后帧和两个动作维度的饱和分层。\n')
    emit('## 4　干预边界与可比性\n')
    emit('**因果速度。** 每步决策前读取原生记录器，按场景、原生实体索引、实体 ID、重生计数和相邻时刻对齐。只使用当前及上一实际帧的位置，以 0.1 秒为间隔在世界坐标中后向差分。两端都要求位置有效且与原生轨迹同帧匹配。沿用 M1 的无效轨迹与跳变排除。每批场景重新开始历史。没有前史就保留原值。原生轨迹速度仅供同帧一致性核对、暴露与接触归类。\n')
    emit('**唯一改动。** 所有非零的有效回放速度都写入。仅 M1 统计使用 1 m/s 分层。历史暴露另要求原槽绝对速率 ≤0.05 m/s。用邻车自身朝向 h 确定符号，写入 copysign(‖v‖,v·h)/100。按原生顺序核对槽位置、朝向、速度与空槽。只写 O1 输入副本中的回放邻车第七个特征，受控车、真实静态对象和其余特征保持原样。没有回写环境实体，DDR、动力学、回放、碰撞、奖励、安全成本和到达判据沿用 C_v12。\n')
    emit('**闭环。** 复用 cpu_m123 的原生记录器、固定集加载器、身份对齐和统计函数。沿用 C_v12 的场景顺序，16 个场景一批，评估种子 '+str(EVAL_SEED)+'，Global 路线，偏好 (1,1,1)。O0、O1 单独重置，逐车核对初始身份、观测和首步动作。每步所有在用场景的受控车，包括后续生命，都用同版共享 Actor 的确定性均值。两边共同运行的场景保持推理批次形状与行序，已结束场景的占位行不执行动作。只统计首生，按 scenario_id、track_id 唯一配对。\n')
    emit(f'**同帧核对。** D1 固定集 O0 复现 M1 的 {row.O0_exposed:,} 辆暴露车、{row.O0_exposure_frames:,} 个自车帧和 {row.O0_exposure_slots:,} 个槽。{row.O0_no_history_frames:,} 帧因缺少前史保留对应槽的原速，本次全速域可改 {row.O0_edit_frames:,} 帧。B1、D1 均逐帧对齐 M1 的暴露和事件。三套场景所有模型与版本累计核对 {w.ref_pairs.sum():,} 对有效连续回放记录，矢量误差最大 {w.max_vector_error.max():.5g} m/s，移动阈值分类不一致 {w.threshold_mismatch.sum()} 次。记录在不同策略中会重复出现。\n')
    emit('每个场景集的 O0 M1 口径初始化统计如下。前四列按回放实体记录，最后两列按首生自车决策帧，多个槽同帧只计一次。各臂完整计数见 [速度核对](velocity_check.csv) 和 [车辆变化汇总](changes_summary.csv)。')
    rr=[]
    for c,g in keys:
        z=w.loc[c,g,'O0'];q=s.loc[c,g,'all']
        rr.append([name(c,g),int(z.init_valid),int(z.init_moving),int(z.no_prev-z.init_valid),int(z.invalid),
                   int(q.O0_initial_moving_frames),int(q.O0_noninitial_no_history_frames)])
    table(L,'场景集/模型 初始有效 初始移动 后续缺前史 无效记录 初始移动暴露帧 后续移动缺前史帧',rr)
    emit('### 正式归档与 O0 的逐车核对\n')
    emit(f'三分类按无事故到达、任意事故、无事故超时。O0 共有 {v.archive_diff.sum()} / {len(v):,} 个模型内配对与正式归档三分类不同。表内均为与归档不一致的车辆数。整条首生长度不同不一定导致结局变化。归档和 CPU 推理存在差异，不能把 O1 与归档相减当作干预效应。')
    arch=['','_safe_success','_incident','_collision','_offroad','_success','_first_incident_tick','_episode_length']
    table(L,'场景集/模型 三分类 无事故到达 事故 碰撞 出界 总到达 首事故步 首生长度',[
        [name(c,g)]+[int(s.loc[c,g,'all']['archive_diff'+k]) for k in arch] for c,g in keys])
    emit('**统计。** 沿用 M1 种子 1213，在每套场景内按排序后的 256 个 scenario_id 做 20,000 次有放回整场景重抽。每次保留该场景所有车辆、决策及配对版本，各模型和种子共用抽样次数。车辆率、帧均值和每公里指标按当次实际分母重算，取配对差或响应均值的 2.5%、97.5% 分位，空分母略过并记录有效次数。分层和多指标区间未作多重比较校正。各套场景单列，不把不同模型在同一场景上的复跑当成独立证据。\n')
    emit('## 5　文件与复跑\n')
    emit('在 `shared_param_spowl_selfplay/C_v12/analysis/cpu_m4/full_speed/` 运行 `bash run_cpu.sh`。限定 CPU、nice +15、两线程和单任务锁。先固定集，再两套复评。发现新完成的 300K 模型和三套归档会自动纳入。完整结果可复用，`--replay` 重跑全速域闭环和检查，`--report-only` 复用已完成的统计和核验。原版历史结果保持不变。\n')
    emit('- [逐车配对](vehicle_changes.csv) 含初距、暴露、接触、里程、结局、归档和首次差异。步号 −1 表示共同观测窗内未发生，未比较终止后的填充帧。')
    emit('- [全指标与分层区间](paired.csv) 中 O0 和 O1 的率为百分数，差为百分点，num 和 den 保留未缩放分子分母。直接碰撞段另以每百车报告。')
    emit('- [分层合并结果](combined.csv) · [救回与转失等流转](transitions.csv)')
    emit('- [跨种子方向](cross_seed.csv) · [结局流转与首次差异](changes_summary.csv) · [同状态逐帧响应](observation_response.csv) · [响应区间](response_summary.csv) · [速度核对](velocity_check.csv)')
    emit('- [入口](run_cpu.sh) · [私有记录器](setup_m4.py) · [闭环与身份对齐](rollout.py) · [统计](stats_m4.py) · [图表与报告](report_m4.py)')
    emit('- [六项核验](ENVIRONMENT.md) · [回放槽分层](coverage.csv) · [原版和全速域对照](threshold_compare.csv) · [独立原生复查](environment_check.py) · [正式采集核对](replay_check.py)')
    body='\n'.join(L)
    assert 'nan' not in body.lower() and r'\n' not in body
    import re
    for name in re.findall(r'\]\(([^)]+)\)',body):
        assert (OUT/name).is_file(),name
    assert not torch.cuda.is_initialized()
    (OUT/'REPORT_M4.part').write_text(body+'\n')
    (OUT/'REPORT_M4.part').replace(OUT/'REPORT_M4.md')
    print('report ready',len(body),len(v))

def decision(gs,keys,n,sig,common_up,r,s):
    f=[n(c,g,'safe_success') for c,g in keys]
    win=sum(q>0 for q in f)
    zero=f.count(0)
    consistent='、'.join(common_up) if common_up else '没有模型'
    return (f'建议把速度修正保留为独立训练消融变量，另将回放对象恢复入场单列验证，避免把参与者变化混入速度修正的效应。'
            f'无事故到达在 {len(f)} 个组合中有 {win} 个上升、{len(f)-win-zero} 个下降、{zero} 个不变。{consistent} 在三套场景中都上升。'
            '现有冻结策略的效果随模型和场景变化，证据不足以直接切换默认观测。'
            '此次只测冻结权重的输入干预，重新训练后的适应与收益仍未知。')

