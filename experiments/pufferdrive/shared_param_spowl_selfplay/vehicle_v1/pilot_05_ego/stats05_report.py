"""Summary, plots and selection for Pilot 05. Called by stats05.py after all 27 evaluations."""
import json
import math

import numpy as np
import pandas as pd


def select(m):
    def score(k):
        o=m.loc['ego',k,'pooled','outside']
        a=m.loc['ego',k,'pooled','all']
        return dict(outside_n=int(o.n), outside_safe_n=int(o.safe_n),outside_safe_pct=float(o.safe),
                    all_n=int(a.n),all_incident_n=int(a.incident_n),outside_incident_n=int(o.incident_n))
    model={k:score(k) for k in ['R0','raw350','ema350','raw340','ema340','raw345','ema345']}
    candidates=['raw350','ema350']
    eligible=[]
    for k in candidates:
        q=model[k]
        q.update(safe_better=q['outside_safe_n']>model['R0']['outside_safe_n'],
                 accidents_not_higher=q['all_incident_n']<=model['R0']['all_incident_n'])
        if q['safe_better'] and q['accidents_not_higher']: eligible.append(k)
    def best(names):
        return [k for k in names if model[k]['outside_safe_n']==max(model[a]['outside_safe_n'] for a in names)]
    chosen=best(eligible) if eligible else ['R0']
    mid=best(['raw340','ema340','raw345','ema345'])
    w=model[chosen[0]]
    target={}
    for pct in [95,98,99]:
        n=math.ceil(w['outside_n']*pct/100)
        target[pct]=dict(min_safe_n=n,extra_safe_n=max(0,n-w['outside_safe_n']),
                         pp_required=max(0.,pct-w['outside_safe_pct']))
    return dict(eligible=eligible,recommended=chosen,peak_intermediate=mid,scores=model,
                selection_rule='350K only, outside SDC safe rate strictly above R0 and all SDC accident rate no higher, maximize outside SDC safe rate.',
                thresholds=target)


def training(root):
    logs=root/'R0-LR'/'logs'
    episodes=pd.read_json(logs/'episodes.jsonl',lines=True)
    rows=[]
    # Count completed first lives only, grouped by end step in this continuation.
    lower=340000
    for line in (logs/'training.jsonl').read_text().splitlines():
        z=json.loads(line)
        upper=z['total_world_steps']
        block=episodes[(episodes.world_steps>lower)&(episodes.world_steps<=upper)]
        accident=(block.collision_steps>0)|(block.offroad_steps>0)
        row={k:z[k] for k in ('gradient_updates','new_updates','total_world_steps','new_agent_transitions',
                              'new_replay_transitions','ema_count','train_seconds','planning_seconds','wall_seconds')}
        row.update(world_step_start_exclusive=lower,n_completed=len(block),return_ddr=block.ddr_v4_return.mean(),
                   return_native=block.native_return.mean(),safe_n=int((~accident & block.success).sum()),
                   incident_n=int(accident.sum()),dnf_n=int((~accident&~block.success).sum()),
                   safe=100*(~accident&block.success).mean(),incident=100*accident.mean())
        row.update({f'lr_{k}':v for k,v in z.get('optimizer_lrs',{}).items()})
        row.update({k:v for k,v in z['metrics'].items() if isinstance(v,(int,float))})
        rows.append(row)
        lower=upper
    assert len(episodes)==sum(x['n_completed'] for x in rows)
    return pd.DataFrame(rows)


def figures(root,m,train):
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib import ticker
    folder=root/'figures'
    folder.mkdir(exist_ok=True)
    mpl.rcParams.update({'font.size':10,'font.family':['DejaVu Sans','Noto Sans CJK JP'],'axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8594a0'})
    def plot(ax,ylabel,ticks):
        ax.set_xticks(ticks)
        ax.set_ylabel(ylabel)
        ax.grid(axis='y',color='#dae0e7',linewidth=.65)
        ax.tick_params(length=3)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
        ax.set_xlabel('累计更新数（千次）')
        ax.margins(x=.05,y=.19)
    def output(fig,filename):
        fig.tight_layout(pad=1.1,w_pad=1.4,h_pad=1.1)
        fig.savefig(folder/(filename+'.png'),dpi=170,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(11.8,6.0))
    for ax,(field,label) in zip(axs.flat, [('safe','无事故到达'),('success','总到达'),('incident','事故'),
                               ('collision','碰撞'),('offroad','出界'),('dnf','无事故超时')]):
        for model,color in [('raw','#146496'),('ema','#b7561e')]:
            x=[330,340,345,350]
            y=[m.loc['ego',k,'pooled','outside'][field] for k in ['R0',*[model+str(step) for step in x[1:]]]]
            ax.plot(x,y,color=color,lw=1.7,marker='o' if model=='raw' else 's',ms=4,label='raw' if model=='raw' else 'EMA')
        plot(ax,label+'（%）',x)
        ax.legend(loc='best',frameon=False,fontsize=9,ncol=2)
    output(fig,'ego_learning_curve')
    fig,axs=plt.subplots(1,2,figsize=(8.5,3.1))
    for ax,field,ylabel in [(axs[0],'return_ddr','DDR-v4 平均回报'),(axs[1],'safe','无事故到达率（%）')]:
        ax.plot(train.gradient_updates/1000,train[field],marker='o',ms=4,color='#146496')
        plot(ax,ylabel,[332,336,340,344,348,350])
    output(fig,'training_curve')


def write_summary(api,m,pairs):
    root=api.ROOT
    titles=api.TITLES
    table=api.table
    picked=select(m)
    api.put(api.OUT/'selection.json',json.dumps(picked,indent=2,ensure_ascii=False)+'\n')
    train=training(root)
    api.save('training_curve',train)
    curves=m.reset_index()
    api.save('learning_curve',curves[(curves['mode']=='ego')&curves.population.isin(['outside','all','long','short'])])
    figures(root,m,train)
    def row(k,p='outside',c='pooled',mode='ego'):
        return m.loc[mode,k,c,p]
    def stat(k,p='outside',c='pooled',mode='ego'):
        r=row(k,p,c,mode)
        return [f'{int(r.safe_n)}/{int(r.n)}（{r.safe:.2f}%）',
                *[f'{r[x]:.2f}' for x in ('success','incident','collision','offroad','dnf','timeout')],
                *[int(r[x+'_n']) for x in ('first_col','first_off')]]
    hdr=['无事故到达','到达 %','事故 %','碰撞 %','出界 %','无事故超时 %','全部超时 %','首碰撞','首出界']
    sel='、'.join(titles[k] for k in picked['recommended'])
    middle='、'.join(titles[k] for k in picked['peak_intermediate'])
    mid=row(picked['peak_intermediate'][0])
    out=['# Pilot 05 逐车闭环统计',
         f"按预定 350K 门槛与 R0 比较，推荐 **{sel}**。340K 和 345K 的最高点为 {middle}，圈外无事故到达 {int(mid.safe_n)}/{int(mid.n)}（{mid.safe:.2f}%），只作趋势描述。",
         '筛选要求圈外 SDC 的无事故到达率严格提高，全部有效 SDC 的事故率不升。多个合格者按圈外无事故到达率排序。下表按推荐权重和圈外分母计算，车辆数向上取整。',
         table(['目标','至少安全到达','仍需净增','差距 pp'],
               [[f'{p}%',x['min_safe_n'],x['extra_safe_n'],f"{x['pp_required']:.2f}"] for p,x in picked['thresholds'].items()]),
         '三套按车等权合并。按集合、场景 ID 与 SDC track ID 一一配对。无事故到达、事故、无事故超时互斥。首碰撞与首出界之和为事故车数，任意碰撞和任意出界可重叠。总到达与全部超时均保留有事故的车辆。均为首生阶段。',
         '## 圈外 SDC 闭环趋势',
         '![圈外自车学习曲线](../figures/ego_learning_curve.png)',
         '330K 的 EMA 与 raw 初始值相同，图中共享 R0 实测起点，只运行了一套 R0 回放。',
         table(['权重',*hdr],[[titles[k],*stat(k)] for k in titles]),
         '## 场景级配对结果',
         f"每种人群按 fixed、independent、fresh 分层，在层内整场景有放回抽样 {api.DRAWS:,} 次，随机种子 {api.SEED}。每次抽样对所有权重使用相同索引。区间是差值的第 2.5 与 97.5 百分位，仅反映场景采样不确定性。各层保留其样本量，合计按车等权。",
         '左减右。下表净变化为车辆数，区间为率差的配对 95% 区间，单位为百分点。新增和损失均按同一自车逐辆判断。']
    def pr(name,c,p):
        q=pairs.loc[name,c,p,'safe']
        fields=['safe','incident','dnf']
        def interval(f):
            r=pairs.loc[name,c,p,f]
            return f'{int(r.net):+d} · {r.delta:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]'
        return [c,api.POPS[p],int(q.n),int(q.gain),int(q.loss),*[interval(f) for f in fields]]
    for name in ['raw350-R0','ema350-R0','ema350-raw350','R0_ego-self_sdc']:
        pretty='330K 回放 − 自博弈指定车' if name=='R0_ego-self_sdc' else ' − '.join(titles[k] for k in name.split('-'))
        out.extend(['### '+pretty,table(['集合','人群','车辆','新增成功','损失成功','成功净增 · 差值','事故净增 · 差值','无事故超时净增 · 差值'],
                                        [pr(name,c,p) for p in ('outside','all','long','short') for c in ('pooled',*api.SETS)])])
    out.extend(['## 任务距离和场景集','各距离段左闭右开。圈外按冻结名单初始位置判断。距离段和中短途分层均包含圈内车辆。'])
    for p in api.POPS:
        cohorts=('pooled',*api.SETS) if p in ('outside','all','long','short') else ('pooled',)
        out.extend(['### '+api.POPS[p],table(['集合','权重',*hdr],[[c,titles[k],*stat(k,p,c)] for c in cohorts for k in titles])])
    def eff(r):
        return [f'{r.speed:.2f}',f'{r.arrival_s:.2f}',f'{r.safe_arrival_s:.2f}',f'{r.completion*100:.2f}',f'{r.end_distance:.2f}',f'{r.long_stop:.2f}']
    def comfort(r):
        return [f'{r[f]:.3f} / {r[f+"_p95"]:.3f}' for f in api.FRAME]
    out.extend(['## 通行效率和舒适性',
                '车速、完成度、剩余距离和长停按车等权。到达时间仅对相应到达车辆按实际步数乘 0.1 秒取均值。长停指连续至少 3 秒低于 0.5 m/s。',
                table(['人群','权重','均速 m/s','到达 s','无事故到达 s','完成度 %','末距 m','长停 %'],
                      [[api.POPS[p],titles[k],*eff(row(k,p))] for p in ('outside','all','long','short') for k in titles]),
                '相邻世界系速度之差除以 0.1 秒，投影到动作前车身纵轴和横轴。纵向加速度与物理转角各自做时差得到 Jerk 和转角速率，这两项排除第一帧。按有效帧绝对值汇总，推理按含该类车辆的批调用去重。每格为均值 / P95。延迟含动作回传，不能直接解释为单车独占推理延迟。',
                table(['人群','权重','纵向 m/s²','横向 m/s²','纵向 Jerk m/s³','转角速率 rad/s','Actor ms'],
                      [[api.POPS[p],titles[k],*comfort(row(k,p))] for p in ('outside','all','long','short') for k in titles]),
                '## 全车自博弈复评',
                '全车自博弈时，其他受控机动车也由同一权重控制。指定自车仅作为全车成绩的子集。历史和原版全车评估缺少与单车回放对应的逐帧世界系速度、航向及实车转角，跨模式舒适性标记为缺失。全车每批车数及计时实现与自车回放有差异，延迟仅作组内参考。',
                table(['范围','权重',*hdr,'均速 m/s','Actor 批耗时均值 / P95 ms'],[[api.MODES[mode]+' · '+api.POPS[p],titles[k],*stat(k,p,mode=mode),
                    f'{row(k,p,mode=mode).speed:.2f}',f'{row(k,p,mode=mode).actor_ms:.3f} / {row(k,p,mode=mode).actor_ms_p95:.3f}'] for mode in ('self_all','self_sdc') for p in ('all','outside','long','short') for k in ('R0','raw350','ema350')]),
                '## 训练遥测','![混合偏好和探索策略下的训练曲线](../figures/training_curve.png)',
                '训练图使用累计更新数，每 2,000 次更新汇总该段实际完成的首生车辆。训练包含随机动作、混合偏好与部分回合的规划采集，和确定性 Actor 验证的评估对象不同。',
                '[各人群全指标](../tables/metrics.csv) · [配对区间](../tables/paired.csv) · [逐车转移](../tables/transitions.csv) · [逐车结果](../tables/vehicles.csv) · [训练曲线](../tables/training_curve.csv)'])
    api.put(api.REP/'driving.md','\n\n'.join(out)+'\n')
    print(json.dumps(picked,ensure_ascii=False,indent=2))
