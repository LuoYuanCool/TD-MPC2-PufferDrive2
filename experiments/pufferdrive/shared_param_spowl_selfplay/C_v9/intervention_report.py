"""Chinese interpretation of real first-action safety interventions and their limits."""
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
from common_sp import atomic_write_text, atomic_write_json
from C_v7.figures_cv7 import THEME, GRID
TABLES=ROOT/'analysis/interventions'
COLORS={'A':'#BF6919','B':'#1766AF','C':'#8550A9','D':'#008171'}
NAMES={'natural':'全车起点','clean_frame':'自然清洁帧','enriched':'事故前富集'}
CORE=('B','D')
MODEL_METHODS=[(g,m) for g in 'ABCD' for m in (['Q0','P0','M0'] if g in CORE else ['Q0','P0'])]


def display(x,k=3,scale=1,sign=False):
    if not np.isfinite(x):
        return '—'
    return f'{x*scale:+.{k}f}' if sign else f'{x*scale:.{k}f}'


def ci(row,key,scale=1,k=3,sign=True):
    if not np.isfinite(row.get(key,np.nan)):
        return '—'
    fmt=lambda suffix:display(row.get(key+suffix,np.nan),k,scale,sign)
    return f"{fmt('')} [{fmt('_lo')}, {fmt('_hi')}]"


def supported(row,key):
    return row.get(key+'_lo',np.nan)>0


def table(lines,head,rows):
    lines.extend(['','| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|'])
    lines.extend('| '+' | '.join(map(str,x))+' |' for x in rows)
    lines.append('')


def take(df,**where):
    use=np.ones(len(df),bool)
    for k,x in where.items():
        use &= (df[k]==x).to_numpy()
    part=df.loc[use]
    if len(part)>1:
        raise KeyError(where)
    return part.iloc[0] if len(part) else pd.Series(dtype=float)


def save(fig,name):
    for fmt in ('pdf','png'):
        target=ROOT/'figures'/(name+'.'+fmt)
        tmp=target.with_suffix('.partial')
        fig.savefig(tmp,format=fmt,facecolor='white',dpi=180,bbox_inches='tight')
        tmp.replace(target)
    plt.close(fig)


def figures(eff,choose):
    with plt.rc_context(THEME):
        pairs=MODEL_METHODS
        fig,axs=plt.subplots(2,2,figsize=(12,6.1))
        for i,(scope,title) in enumerate([('natural','全车起点'),('enriched','事故前富集')]):
            for j,(field,name,scale) in enumerate([('cost_gain','累计成本降幅',1),('incident_gain','事故率降幅（百分点）',100)]):
                ax=axs[i,j]
                ax.set_title(title+' · '+name,loc='left',fontsize=12)
                ax.axhline(0,color='#73879A',lw=.8)
                for x,(g,m) in enumerate(pairs):
                    r=eff(g,m,scope=scope,boundary='feasible_vs_random')
                    if np.isfinite(r.get(field,np.nan)):
                        ax.plot([x,x],[scale*r[field+'_lo'],scale*r[field+'_hi']],lw=1.6,color=COLORS[g])
                        ax.scatter([x],[scale*r[field]],s=26,color=COLORS[g])
                ax.set_xticks(np.arange(len(pairs)),[f'{g}·{m[0]}' for g,m in pairs],fontsize=9)
                ax.grid(axis='y',color=GRID,lw=.5)
        fig.text(.06,.01,'同一快照上，局部下降动作相对两次等幅随机扰动的改善。仅纳入可执行的下降方向。线段为场景配对 95% 区间。',fontsize=10)
        fig.tight_layout(rect=[0,.05,1,1])
        save(fig,'11_native_interventions')
        fig,axs=plt.subplots(2,2,figsize=(11,6))
        for i,(scope,title) in enumerate([('natural','全车起点'),('enriched','事故前富集')]):
            for j,(prefix,field,name,scale) in enumerate([('Q','cost_gain','累计成本降幅',1),('P','incident_gain','事故率降幅（百分点）',100)]):
                ax=axs[i,j]
                ax.set_title(title+' · '+name,loc='left',fontsize=12)
                ax.axhline(0,color='#73879A',lw=.8)
                for k,g in enumerate('ABCD'):
                    rows=[eff(g,prefix+h,scope=scope) for h in '013']
                    x=np.array([0,1,2])+.046*(k-1.5)
                    y=np.array([r.get(field,np.nan) for r in rows])*scale
                    ax.plot(x,y,marker='os^D'[k],ms=5,lw=1.35,color=COLORS[g],label=g)
                    for pos,row in zip(x,rows):
                        if np.isfinite(row.get(field,np.nan)):
                            ax.plot([pos,pos],[scale*row[field+'_lo'],scale*row[field+'_hi']],lw=1.1,color=COLORS[g],alpha=.7)
                ax.set_xticks([0,1,2],['G0 局部','G1 一步','G3 三步'])
                ax.grid(axis='y',color=GRID,lw=.5)
        fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,bbox_to_anchor=(.51,1.0))
        fig.text(.06,.01,'仅替换首个动作，后续由同一冻结策略接管。对照原动作，不可行方向保留原动作。误差线为场景配对 95% 区间。',fontsize=10)
        fig.tight_layout(rect=[0,.05,1,.94])
        save(fig,'12_horizon_effects')


def render(t):
    def eff(g,m,scope='natural',boundary='all_vs_base',protocol='common'):
        return take(t['effects'],group=g,method=m,scope=scope,boundary=boundary,protocol=protocol)
    def sel(g,m,scope='natural',protocol='common'):
        return take(t['selection'],group=g,method=m,scope=scope,protocol=protocol)
    def grad(g,m,scope='natural',protocol='common'):
        return take(t['gradients'],group=g,method=m,scope=scope,protocol=protocol)
    def diff(g,l,r,scope='natural',boundary='all',protocol='common'):
        return take(t['contrasts'],group=g,left=l,right=r,boundary=boundary,scope=scope,protocol=protocol)
    def pp(x,field='incident_gain'):
        return ci(x,field,100,2)
    def small(x,field='cost_gain'):
        return ci(x,field,1,4)
    def pct(x):
        return display(x,2,100)
    figures(eff,sel)
    lines=[]
    add=lines.append
    sample=eff('A','Q0')
    match=take(t['matching'],group='A',scope='natural')
    add('## 机制三至五　真实动作干预与安全梯度')
    add('')
    add(f"固定 256 个场景，参考策略为冻结的 V8-A 300K。共 {int(sample.n)} 个全车首生起点、"
        f"{int(eff('A','Q0','clean_frame').n)} 个从未发生事故的决策帧和 "
        f"{int(eff('A','Q0','enriched').n)} 个事故前快照，三类分别统计，重复快照共享原生状态。"
        "事故富集包含距离首次事故动作还有 1、2、10、20、30 次控制的状态，计入事故当步。富集组的净救回量不能外推为自然事故率降幅。")
    add('')
    add("统一续跑固定参考策略的全车首动作，仅替换目标车辆首个动作，随后目标车和周车都使用同一参考策略，正常响应轨迹变化。"
        "自身续跑使用各模型在相同快照的全车动作和后续策略。事故与到达同帧计入事故，首次事故后仍累计帧成本，按 0.997 折扣至首生结束。"
        f"统一续跑的原动作对照与归档首生记录有 {int(match.matched_safe)}/{int(match.n)} 个无事故到达标签、"
        f"{int(match.matched_cost)}/{int(match.n)} 个折扣成本一致（绝对差 ≤ 1e−6）。本文的配对差始终使用相同分支回放程序下的原动作。")
    add('')
    add("每个梯度方向均在归一化动作空间以 L2 = 0.10 测试下降、反向和两次可行随机动作。"
        "超出动作范围或梯度范数 ≤ 1e−12 时保留原动作。总体比较保留阻塞、平局和没有事故的样本，等幅随机比较限于可执行下降方向，反向比较限于双侧可行样本。"
        "所有降幅和收益均以正值代表改善，比例差以百分点报告。区间来自 20,000 次同场景配对 Bootstrap，同一场景内的车辆、快照、候选和重复同进同出。单训练 Seed，分层结果为探索性描述。")
    add('')
    add('### 真实事故与事故持续成本')
    data=[]
    for g,m in MODEL_METHODS:
        a=eff(g,m)
        rand=eff(g,m,boundary='feasible_vs_random')
        data.append([g+'·'+m[0],f"{int(rand.get('n',0))}/{int(a.n)}",small(a),pp(a),pp(a,'safe_gain'),
                     f"{int(a.avoided)}/{int(a.added)}",f"{int(a.lower_both)}/{int(a.higher_both)}",int(a.prevented_to_new_timeout)])
    table(lines,['全车起点','可行数','累计成本降幅','事故率降幅','无事故到达增幅','避免/新增事故','均事故且成本降/升','避免但新增超时'],data)
    add('Q、P、M 分别按累计事故成本、至少一次事故概率、条件事故成本的局部负梯度扰动。B、D 逐头保留 P 和 M 的对应关系，Q 用五头乘积的均值。M 单独干预使用五头条件成本均值。')
    add('')
    data=[]
    for scope,title in NAMES.items():
        for g,m in [('B','Q0'),('D','P0')]:
            x=eff(g,m,scope)
            y=eff(g,m,scope,boundary='feasible_vs_random')
            z=eff(g,m,scope,boundary='two_sided_vs_reverse')
            own=eff(g,m,scope,protocol='own')
            data.append([title,g+'·'+m[0],f"{int(x.avoided)}/{int(x.added)}",pp(x,'collision_gain'),pp(x,'offroad_gain'),
                         small(y),pp(y),small(z),small(own),pp(own)])
    table(lines,['样本','方向','避免/新增','碰撞率降幅','出界率降幅','相对随机降本','相对随机事故降幅','相对反向降本','自身续跑降本','自身续跑事故降幅'],data)
    add('![真实动作干预收益](figures/11_native_interventions.png)')
    add('')
    data=[]
    for k in ('natural_short_mid','natural_interaction','natural_follow','natural_merge','natural_crossing','natural_fast_long',
              'enriched_t1','enriched_t2','enriched_t10','enriched_t20','enriched_t30'):
        b,d=eff('B','Q0',k),eff('D','P0',k)
        if len(b):
            data.append([k,int(b.n),display(b.cost_gain,4),pct(b.incident_gain),pct(b.safe_gain),
                         display(d.cost_gain,4),pct(d.incident_gain),pct(d.safe_gain)])
    table(lines,['分层','快照数','B 降本','B 事故降幅','B 安全到达增幅','D 降本','D 事故降幅','D 安全到达增幅'],data)
    add('短中途按初始距离 <100 m 划分，高速长途同时要求当前速度 ≥15 m/s。跟车、汇入、交叉口使用预设相对位置、朝向与道路几何代理，可重叠，不等于交通事故责任标注。')
    add('')
    add('### 安全价值排序与选优收益')
    add('')
    add("同一快照合并参考动作、四个模型各自的原始动作及全部扰动，精确去重。各模型以自己的编码器独立评分，真实结果由统一策略续跑一次后复用。"
        "P 对比有无事故，Q 对比实际折扣成本。排序仅排除真实平局，预测平局记半分。预测最低风险出现并列时对并列动作的真实结果取平均。条件 M 排序只比较均发生事故的动作对，选优始终使用全部候选。")
    data=[]
    for g,m in MODEL_METHODS:
        s=sel(g,m)
        data.append([g+'·'+m[0],f"{int(s.n_distinguishable)}/{int(s.n)}",int(s.n_pairs),ci(s,'mean_rank_accuracy',100,2,False),
                     small(s),pp(s),pp(s,'safe_gain'),small(s,'cost_gain_vs_own_actor'),pp(s,'incident_gain_vs_own_actor')])
    table(lines,['全车起点','可区分快照','非平局对数','排序一致率 %','对参考降本','事故率降幅','无事故到达增幅','对自身首动作降本','对自身首动作事故降幅'],data)
    data=[]
    for scope in ('natural','enriched'):
        for g in ('B-A','D-C'):
            for m in ('P0','Q0'):
                x=diff(g,m,m,scope,'paired_candidate_minimum')
                data.append([NAMES[scope],g,m[0],pp(x,'accuracy_diff'),small(x),pp(x),pp(x,'safe_gain')])
    table(lines,['样本','模型差','评分','排序一致率差','选优降本差','事故率降幅差','无事故到达增幅差'],data)
    signals=[]
    for g in ('B-A','D-C'):
        for m in ('P0','Q0'):
            x=diff(g,m,m,boundary='paired_candidate_minimum')
            if supported(x,'accuracy_diff') and supported(x,'cost_gain' if m=='Q0' else 'incident_gain'):
                signals.append(g+'·'+m[0])
    add(('全车起点上，排序与相应真实选优收益的配对区间同时为正的比较为 '+ '、'.join(signals)+'。') if signals else
        '全车起点没有分解对照同时显示排序一致率和对应真实选优收益的配对区间均高于零。预测校准的改善无法据此直接推导为更好的动作决策。')
    add('')
    add('### 概率与条件成本的行为差异')
    data=[]
    for g in CORE:
        for scope,title in NAMES.items():
            x=take(t['directions'],group=g,scope=scope,protocol='common',left='P0',right='Q0')
            d=diff(g,'P0','Q0',scope,'common_feasible')
            y=diff(g,'P0','Q0',scope,'candidate_minimum')
            z=eff(g,'Q0',scope)
            data.append([title,g,int(d.get('n',0)),display(x.cos,3),pct(x.conflict),pct(x.different_incident),pct(y.different_choices),
                         pp(d),small(d),display(z.cost_gain_both,4)])
    table(lines,['样本','组','P/Q 共同可行','梯度余弦','冲突 %','事故结局改变 %','最低风险动作改变 %','P 相对 Q 额外降事故','P 相对 Q 额外降本','Q 两侧均事故降本贡献'],data)
    for g in CORE:
        x=eff(g,'Q0')
        add(f"{g} 的 Q 局部动作相对原动作，平均累计成本降幅 {x.cost_gain:+.5f}，其中避免事故贡献 {x.cost_gain_prevented:+.5f}、"
            f"新增事故贡献 {x.cost_gain_added:+.5f}、两侧均有事故贡献 {x.cost_gain_both:+.5f}。"
            f"两侧均发生事故的 {int(x.both_accident)} 辆中，{int(x.shorter_both)} 辆减少事故帧，{int(x.longer_both)} 辆增加事故帧。"
            +('本组存在降本而未减少事故车辆数的现象。' if x.cost_gain>0 and x.incident_gain<=0 else
              '当前观察不能把平均成本变化单独归因于缩短事故持续时间。'))
        add('')
    add('B 的显式策略安全目标是联合累计成本，D 的显式目标只有 P，M 在 D 中提供共享表征和辅助监督。这些首动作干预检验固定权重下的行为差异，不能反推训练时某个梯度分量的独立因果贡献。')
    add('')
    add('### SuperMimic 安全梯度探针')
    add('')
    add('正式即时 Cost Head 采用事故正例加权，未直接用作概率。各模型在最终完整 Replay 的训练地图上单独拟合四分类小探针，编码器、世界模型和策略均冻结。按地图固定划分，留出地图仅评价探针，仍来自原模型训练池。下表为纳入解析时钟后的留出结果，校准误差使用 10 个等宽区间。')
    data=[]
    for r in t['probe_fit'].itertuples():
        data.append([r.group,f'{r.train_maps}/{r.heldout_maps}',f'{r.train_frames}/{r.heldout_frames}',r.updates,
                     display(r.fit_seconds,2),f'{pct(r.e_actual)}/{pct(r.e_predicted)}',display(r.e_brier,5),
                     '/'.join(display(q,5) for q in (r.e_ece,r.u_ece,r.s_ece)),display(r.joint_nll,4)])
    table(lines,['组','训练/留出地图','训练/留出帧','额外探针更新','秒','事故实际/预测 %','事故 Brier','e/u/s ECE','联合 NLL'],data)
    add('用同一四类联合概率计算 e 为事故边际概率、u 为无事故且继续概率、s 为继续概率。事故同帧终止仍计成本。概率递推为 e + u × P_next，成本为 e + 0.997 × s × Q_next。'
        '在合法剩余步数内滚推，时限耗尽时尾值为零。每步只有一个世界模型预测的后继，近似条件后继价值。后续策略依据预测状态产生可微动作，实际干预仅改变真实首动作。')
    data=[]
    for g,m in [('B','Q'),('D','P')]:
        for h in (0,1,3):
            key=m+str(h)
            x=grad(g,key)
            y=eff(g,key)
            z=eff(g,key,boundary='feasible_vs_random')
            w=sel(g,key)
            tm=take(t['timing'],group=g,horizon=h,protocol='common')
            data.append([g+'·'+key,display(x.norm,5),display(x.cos_local,3),pct(x.feasible),
                         display(tm.ms_per_pair_gradient,4),small(y),pp(y),pp(y,'safe_gain'),
                         small(z) if m=='Q' else pp(z),ci(w,'mean_rank_accuracy',100,2,False)])
    table(lines,['方向','平均范数','对局部余弦','可行 %','P+Q 毫秒/快照','降本','事故降幅','无事故到达增幅','相对随机主效益','排序一致率 %'],data)
    add('相对随机主效益在 B 为降本，在 D 为事故率降低的百分点。耗时按同一批中 P 与 Q 两个首动作梯度合计，包含前向、反向和 CUDA 同步，不含快照重建与仿真。')
    add('')
    data=[]
    evidence=[]
    for g,m in [('B','Q'),('D','P')]:
        for h in (1,3):
            key=m+str(h)
            x=diff(g,key,m+'0')
            y=diff(g,key,m+'0',boundary='common_feasible_h013')
            s=diff(g,key,m+'0',scope='enriched')
            data.append([g+'·'+key,small(x),pp(x),pp(x,'safe_gain'),int(y.get('n',0)),small(y),pp(y),small(s),pp(s)])
            primary='cost_gain' if m=='Q' else 'incident_gain'
            if supported(x,primary) and supported(y,primary) and x.safe_gain>=0 and x.incident_gain>=0:
                evidence.append(g+'·'+key)
    table(lines,['相对 G0','全车降本','全车事故降幅','全车安全到达增幅','G0/G1/G3 均可行','匹配降本','匹配事故降幅','富集降本','富集事故降幅'],data)
    add('![不同展开长度的收益](figures/12_horizon_effects.png)')
    add('')
    if evidence:
        add('全车起点和共同可行子集上，'+'、'.join(evidence)+' 的主要安全收益区间均高于局部方向，且全车事故和无事故到达的点估计没有恶化。可优先验证对应安全梯度的受控策略更新，仍需独立判断任务收益。')
    else:
        add('未观察到同时在全车和共同可行子集上优于局部方向且没有点估计安全代价的跨步方向。现有证据不足以直接启动完整安全 BPTT 或任务与安全联合 BPTT。若继续，应先用相同干预口径验证任务梯度和使用条件。')
    add('')
    add('这里评价冻结模型的局部和跨步梯度。实际执行的是有限动作扰动，不是对原生仿真器求导。没有运行 MAGE 梯度监督训练或完整 SuperMimic 策略训练。')
    add('')
    add('完整数据位于 `analysis/interventions/`。各方向及控制条件见 `effects.csv`，可执行性与余弦见 `gradients.csv` 和 `directions.csv`，候选排序与成对差见 `selection.csv` 和 `contrasts.csv`，探针分桶校准见各组 `*_probe.json`。未定义的分母以空值表示。')
    add('')
    atomic_write_text(ROOT/'reports/interventions.md','\n'.join(lines))
    def compact(data,keys):
        items=[k+s for k in keys for s in ('','_lo','_hi') if k+s in data.index]
        return {k:(float(data[k]) if np.isfinite(data[k]) else None) for k in items}
    summary=dict(n=int(sample.n),n_reference_cost_match=int(match.matched_cost),n_reference_safe_match=int(match.matched_safe),
                 primary_endpoint='300K',unit='raw fractional gains, positive = better',
                 ranking_and_selection_improved=signals,positive_cross_time_evidence=evidence,
                 arms={},model_pairs={})
    for g,m in MODEL_METHODS:
        x=eff(g,m)
        key=g+'_'+m
        summary['arms'][key]=dict(effect=compact(x,['cost_gain','incident_gain','safe_gain','avoided','added','cost_gain_both']),
                    random=compact(eff(g,m,boundary='feasible_vs_random'),['cost_gain','incident_gain','n']),
                    own=compact(eff(g,m,protocol='own'),['cost_gain','incident_gain','safe_gain']),
                    selection=compact(sel(g,m),['mean_rank_accuracy','n_distinguishable','n_pairs','incident_gain','cost_gain','safe_gain']))
        if m!='M0':
            summary['arms'][key]['cross_time']={str(h):compact(diff(g,m[0]+str(h),m),['cost_gain','incident_gain','safe_gain']) for h in (1,3)}
    for pair in ('B-A','D-C','C-A','D-B'):
        summary['model_pairs'][pair]={k:compact(diff(pair,k,k,boundary='paired_candidate_minimum'),['accuracy_diff','incident_gain','cost_gain','safe_gain']) for k in ('P0','Q0')}
    atomic_write_json(TABLES/'summary.json',summary)
    print('Paired intervention summary and figures 11–12 complete',flush=True)
