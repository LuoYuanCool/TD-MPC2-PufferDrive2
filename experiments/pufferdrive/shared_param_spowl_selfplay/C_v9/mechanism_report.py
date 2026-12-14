"""C_v9 fixed-policy and deployed safety estimates for the final Chinese report."""
import numpy as np
from mechanisms import ROOT, SPEC, output
from driving_report import THEME, COLORS, save
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

MODELS='RABCD'
PHASE=('all','initial','clean','prior','first_event','post','short_mid','long','tail')
LABEL={'all':'全部','initial':'起点','clean':'动作前无事故','prior':'首次事故前','first_event':'首次事故动作',
       'post':'首次事故后','short_mid':'<100 m','long':'≥100 m','tail':'G≥10','normal':'全程正常',
       'interaction':'中短途近邻','positive':'G>0'}


def block(header, rows):
    cells=lambda fields:'| '+' | '.join(str(x) for x in fields)+' |'
    return '\n'.join([cells(header),cells(['---']*len(header)),*(cells(row) for row in rows)])


def num(x,precision=4):
    return f'{x:.{precision}f}' if np.isfinite(x) else '—'


def pct(x):
    return f'{100*x:.2f}%' if np.isfinite(x) else '—'


def one(frame, **keys):
    for k,v in keys.items():
        frame=frame.loc[frame[k]==v]
    if len(frame)!=1:
        raise ValueError(f'{keys}: expected one row, got {len(frame)}')
    return frame.iloc[0]


def pick(t,key,g,sub='all',panel='R',step=300000,**rest):
    return one(t[key],model=g,subset=sub,panel='own' if g=='R' else panel,step=step,**rest)


def interval(r):
    return f'{num(r.value)} [{num(r.lo)}, {num(r.hi)}]'


def diff(t,pair,metric,sub='all',panel='R'):
    return one(t['pairs'],panel=panel,contrast=pair,metric=metric,subset=sub)


def verdict(row, up=False):
    if not np.isfinite(row.lo+row.hi):
        return '有效样本不足'
    if row.lo>0:
        return '提高' if up else '误差增大'
    if row.hi<0:
        return '降低' if up else '误差减小'
    return '区间跨零'


def common(t,k,sub):
    return [pick(t,k,g,sub) for g in MODELS]


def costs(t):
    r=pick(t,'cost','R')
    taily=pick(t,'cost','R','tail')
    by_stage=[pick(t,'cost','R',k) for k in PHASE]
    share=r.td_gap/r.bias if abs(r.bias)>1e-9 else np.nan
    lead=[f'## 累计成本误差来自哪里',
          '固定 256 个场景、1,802 辆首生车，评估使用确定性 Actor。下文主表让所有 Critic 读取 R（V8-A@300K）的同一批原生观测和实际动作，'
          '并使用各自的编码器。各模型自身闭环的表格另列。各行按有效动作等权，起点行按车辆等权。除起点对照外均为 300K。'
          '区间按场景整体配对重抽 20,000 次，保留场景内全部车辆与帧，只描述本次 Seed 1。',
          'G 从当前动作起累计到首生到达或真实时间耗尽，逐帧事故成本按 0.997 折扣，首次事故后继续累计。'
          'Y 使用真实下一观测、对应训练策略和冻结的目标网络，在每一真实下一状态平均 8 次策略采样。'
          '另计算录制动作和策略均值版本，末步只用实际成本。Q 是当前网络在真实编码和实际动作上的五头均值。'
          'B/D 的 Y 取各成员条件目标与概率权重的乘积再求均值，等于累计成本 Bellman 的期望标签。'
          '这里衡量读出后的标量差，训练使用的分布交叉熵另计。',
          block(['R 层别','帧数','G','Y','Q','Y−G','Q−Y','Q−G','相对低估'],
                [[LABEL[u.subset],u.n,*[num(v) for v in (u.actual,u.td,u.prediction,u.td_gap,u.fit_gap,u.bias)],pct(u.under)]
                 for u in by_stage]),
          f'R 全帧 Q−G 为 {interval(pick(t,"intervals","R",metric="bias"))}。其中 Y−G 为 '
          f'{interval(pick(t,"intervals","R",metric="td_gap"))}，约占有符号差值的 {pct(share)}，'
          f'Q−Y 为 {interval(pick(t,"intervals","R",metric="fit_gap"))}。'
          f'沿用真实下一动作时 Y 均值为 {num(r.td_observed_action)}，用 Actor 均值为 {num(r.td_mean_action)}。'
          f'因此主要差异已出现在目标网络自举值。训练动作采样本身解释不了这一级差距。'
          f'G≥10 仅占 {pct(taily.frame_share)} 帧，却占净低估量的 {pct(taily.net_bias_share)}。'
          f'中短途占净低估量的 {pct(pick(t,"cost","R","short_mid").net_bias_share)}，两层可重叠。',
          f'将 R 同一组累计成本 logits 的读法从 symexp(E[bin]) 改为 E[symexp(bin)]，均值从 {num(r.prediction)} '
          f'变为 {num(r.alt)}，改变量 {interval(pick(t,"intervals","R",metric="alt_shift"))}，'
          f'偏差仍有 {num(r.alt_bias)}。非线性读出能解释部分差异。Two-hot 不保证是真实回报分布，'
          '这个离线对照不能识别重新训练的表示效应。Y−G 也包含价值函数、目标网络、策略和抽样误差。'
          '重复采样仅覆盖下一动作，不把一次已实现的 G 当作精确条件期望。',
          '### 同输入下的累计成本与动力学误差',
          block(['模型','G','Y','Q','偏差','相对低估','MAE','RMSE','末端 ΔMAE，H=1 / 2 / 3'],
                [[v.model,*[num(f) for f in (v.actual,v.td,v.prediction,v.bias)],pct(v.under),num(v.mae),num(v.rmse),
                  ' / '.join(num(v[f'delta_mae{h}']) for h in (1,2,3))] for v in common(t,'cost','all')]),
          'ΔMAE 用相同末端动作，比较真实动作前缀开环推进后的预测潜状态与直接编码真实末端观测的绝对误差。'
          '每个 H 仅使用存在该长度前缀的同车末端，差值大于零代表展开增加了误差。'
          '所有方法对 R 的同一未来结果评分。与各自策略的 TD 目标相比，这个面板还含续跑策略差异。']
    contrasts=['A-R','B-R','C-R','D-R','B-A','D-C','factorization']
    lead.extend([block(['同输入差值','Δ偏差','ΔMAE','ΔRMSE','尾部 ΔMAE'],
                  [[pair if pair!='factorization' else '分解主效应',
                    *(interval(diff(t,pair,m)) for m in ('bias','mae','rmse')),
                    interval(diff(t,pair,'mae','tail'))] for pair in contrasts]),
                 ' '.join(f'{pair} 的 MAE {verdict(diff(t,pair,"mae"))}，RMSE {verdict(diff(t,pair,"rmse"))}。'
                          for pair in ('B-A','D-C')),
                 ' '.join(f'{pair} 的平均偏差绝对值相对 R {("减小" if abs(pick(t,"cost",pair).bias)<abs(r.bias) else "未减小")}，'
                          f'尾部 MAE {verdict(diff(t,pair+"-R","mae","tail"))}。' for pair in 'ABCD')+
                 ' R 对比包含安全监督、表示、反馈和训练策略的共同变化，不能拆分为各自的独立效应。',
                 '### 自身首生闭环与事故前预测',
                 block(['模型','帧数','G','Q','相对低估','MAE','RMSE','起点 G / Q','首次事故前 3 / 2 / 1 秒 Q','共同车辆数'],
                    [own_row(t,g) for g in MODELS]),
                 '每个模型内，倒数 30、20、10 个有效动作只保留三个时点均存在的车辆，包含事故发生动作。'
                 '各模型可能在不同车辆上发生事故，跨模型直接比较该列有选择偏差。全部可用样本另见 cost.csv 的 lead30、lead20 和 lead10。',
                 '![累计成本分层](figures/07_cost.png)\n\n![高成本尾部](figures/08_tail.png)'])
    return lead


def own_row(t,g):
    x=pick(t,'cost',g,panel='own')
    start=pick(t,'cost',g,'initial','own')
    cost=t['cost']
    own=cost[(cost.model==g)&(cost.panel=='own')&(cost.step==300000)]
    rows=[own[own.subset==f'matched_lead{h}'] for h in (30,20,10)]
    counts=[int(v.iloc[0].n) if len(v) else 0 for v in rows]
    assert len(set(counts))==1
    return [g,x.n,num(x.actual),num(x.prediction),pct(x.under),num(x.mae),num(x.rmse),
            num(start.actual)+' / '+num(start.prediction),' / '.join(num(v.iloc[0].prediction) if len(v) else '—' for v in rows),counts[0]]


def probabilities(t):
    info=['## 事故概率与条件成本预测',
          'P 的标签为当前动作至首生结束期间 G>0。任务网络参考概率取 93 类中的碰撞和出界之和，排除超时。'
          '下表仅比较同一批动作前尚无事故的状态，含首次事故动作。ECE 使用 10 个等宽概率区间，'
          'AUPRC 用阶梯积分的平均精确率，ROC-AUC 对平分记 0.5。']
    rows=[]; differences=[]; comments=[]
    for g in 'ABCD':
        p,q=[pick(t,'probability',g,'clean',source=k) for k in ('P','taskP')]
        assert (p.n,p.positives)==(q.n,q.positives)
        for v in (p,q):
            rows.append([g+' '+('安全' if v.source=='P' else '任务'),f'{v.positives}/{v.n}',pct(v.pred),
                         pct(v.actual),num(v.brier),num(v.ece),num(v.auprc),num(v.auc)])
        ds=[diff(t,g+' safety-task',k,'clean') for k in ('brier','ece','auprc','auc')]
        differences.append([g,*map(interval,ds)])
        comments.append(f'{g} 的 Brier {verdict(ds[0])}，AUPRC {verdict(ds[2],up=True)}。')
    info.extend([block(['模型与输出','事故 / 帧','预测概率','真实概率','Brier','ECE','AUPRC','ROC-AUC'],rows),
                 block(['安全−任务','ΔBrier','ΔECE','ΔAUPRC','ΔROC-AUC'],differences),
                 ' '.join(comments)+' 事故后任务网络不再受结局监督。安全网络在事故后仍预测未来成本是否非零，详见分层数据。',
                 block(['分解对照','ΔBrier','ΔECE','ΔAUPRC','ΔROC-AUC'],
                       [[name if name!='factorization' else '分解主效应',
                         *(interval(diff(t,name,m,'clean')) for m in ('P_brier','P_ece','P_auprc','P_auc'))]
                        for name in ('B-A','D-C','factorization')]),
                 '![校准曲线](figures/05_probability.png)',
                 '### 自身策略的实际风险与预测',
                 block(['首生起点','实际事故率','P','P Brier','任务 Brier','P AUPRC','任务 AUPRC','G','Q'],
                       [initial_row(t,g,k) for g in 'ABCD' for k in (200000,300000)]),
                 '200K 的驾驶与轨迹相同，A/C 共享一次拟合，B/D 共享另一次拟合。300K 的各自轨迹可能不同，'
                 '不能把风险分布变化误读为纯预测器的变化。',
                 '### 条件累计成本 M',
                 '只在实际 G>0 的决策帧上核对条件均值。M 取五个成员各自预测的条件成本均值。'
                 '联合成本 Q 严格取配对乘积的均值，概率加权的条件读出 Q/P 仅作辅助。'
                 'M 衡量未来事故出现条件下的折扣事故帧数，包含持续或重复事故。'])
    vals=[]
    for g in 'BD':
        for key in ('positive','short_mid','long','tail'):
            v=pick(t,'cost',g,key)
            vals.append([g+' '+LABEL[key],v.n_pos,num(v.M_actual),num(v.M_mean),num(v.M_mix_mean),num(v.M_bias),num(v.M_mae),num(v.M_rmse)])
    info.extend([block(['组别','正样本','G','M','Q/P','M 偏差','MAE','RMSE'],vals),
                 '尾部按真实 G 选取，反映大额事故暴露下的预测缺口，不能将该层低估直接外推至所有驾驶状态。',
                 '![条件累计成本](figures/06_conditional.png)'])
    return info


def initial_row(t,g,k):
    p,q=[pick(t,'probability',g,'initial','own',k,source=s) for s in ('P','taskP')]
    c=pick(t,'cost',g,'initial','own',k)
    return [f'{g} {k//1000}K',pct(p.actual),pct(p.pred),num(p.brier),num(q.brier),num(p.auprc),num(q.auprc),num(c.actual),num(c.prediction)]


def conflict(t):
    lines=['## 安全动作梯度与 Actor 更新',
           '在归一化二维动作上，对同一输入分别求 gP=mean(Mᵢ∇Pᵢ)、gM=mean(Pᵢ∇Mᵢ) 和 gQ=∇mean(PᵢMᵢ)。'
           '未加 M、P 系数的直接概率与条件成本梯度单独保存。仅在两个梯度范数均大于 1e−10 的动作上计算余弦，'
           '负余弦记为冲突。任务梯度是最小化负的 clean × m × Sg，保留模型各自的尺度归一化。'
           '中短途近邻指起点距离低于 100 m 且有 15 m 内有效邻车。']
    rows=[]
    for g in 'BD':
        for sub in ('all','short_mid','long','normal','prior','post','interaction'):
            v=pick(t,'action_gradient',g,sub)
            rows.append([g+' '+LABEL[sub],str(v.partP_partM_cos_n)+'/'+str(v.n),
                         *[num(x) for x in (v.P_norm,v.M_norm,v.partP_norm,v.partM_norm,v.Q_norm,v.partP_partM_cos)],
                         pct(v.partP_partM_conflict),pct(v.active_task_conflict)])
    lines.extend([block(['同一 R 轨迹','有效余弦 / 帧','∇P','∇M','gP','gM','gQ','平均 cos','gP 与 gM 冲突','安全与任务冲突'],rows),
                  '安全与任务冲突按乘子应用前的安全目标统计。B 使用完整 Q，D 使用 clean × P，故 D 在首次事故后没有直接安全项。'
                  'B 和 D 的 gP、gM 仅用于拆解 Q，D 的安全梯度直接来自 P，M 的影响限于共享表征和辅助训练。'])
    for g in 'BD':
        v=pick(t,'action_gradient',g)
        ci=pick(t,'intervals',g,metric='gradient_partP_partM_conflict')
        x=one(t['actor_gradient'],model=g,step=300000,subset='all')
        lines.append(f'{g} 在共同输入上的动作冲突率为 {pct(v.partP_partM_conflict)}，95% 区间 [{pct(ci.lo)}, {pct(ci.hi)}]。'
                     f'逐帧动作梯度的最大向量残差为 {v.max_chain_residual:.2e}。'
                     f'在自身闭环全帧对确定性 Actor 求参数梯度，gP、gM 和 gQ 的均值向量范数分别为 '
                     f'{num(x.partP_norm)}、{num(x.partM_norm)}、{num(x.Q_norm)}，'
                     f'余弦 {num(x.partP_partM_cos)}，乘积法则残差 {x.identity_residual:.2e}。')
    df=t['online_gradients']
    live=[]; decomp=[]
    for g in 'ABCD':
        v=df[df.model==g]
        live.append([g,len(v),pct((v.lambda_eff>0).mean()),num(v.g_C_raw.mean()),num(v.g_C_normalized.mean()),
                     num(v.g_C_weighted.mean()),num(v.g_C_actor.mean()),num(v.ratio_to_task.mean()),
                     num(v.grad_ratio_rho_g.mean()),pct((v.cos_task_cost<0).mean())])
        if g in 'BD':
            valid=(v.g_P>1e-8)&(v.g_M>1e-8)
            decomp.append([g,num(v.g_P.mean()),num(v.g_M.mean()),num(v.g_Q.mean()),
                           num(v.loc[valid,'cos_P_M'].mean()),pct((v.loc[valid,'cos_P_M']<0).mean()),
                           num(v.effective_g_P.mean(),6),num(v.effective_g_M.mean(),6),f'{v.decomposition_error.max():.2e}'])
    lines.extend(['### 续训实际策略梯度',
                  block(['组','采样更新','λ>0','原始','除预算后','乘 λ 后','再除 1+λ','相对任务','相对总奖励','任务冲突'],
                        live),
                  block(['组','gP','gM','gQ','cos','冲突','实际概率项','实际 M 项','恒等式最大残差'],decomp),
                  '表中数值取实际训练日志诊断节点的 Actor 参数梯度范数或比例的均值。相对任务和相对总奖励分别以任务项梯度及'
                  '完整基础目标梯度为分母。实际两项已计入固定物理尺度、PID 乘子和 Stooke 分母。D 的实际概率项对应 ∇(clean × P)，'
                  '实际 M 项为零。梯度分量可反向抵消，其范数不能相加为联合梯度范数，也不能当作 Adam 最终参数位移的比例。'
                  '该表的 λ 激活率只覆盖低频采样更新，全量比例以 PID 汇总为准。',
                  '局部梯度冲突只能说明两项目标在归一化动作上可能指向不同方向。是否减少首次事故、是否只减少持续帧数，'
                  '应结合相同快照上的双向干预，以及首生事故率与事故后成本判断。',
                  '![概率与条件成本冲突](figures/10_conflict.png)',
                  '逐层结果保存在 analysis/mechanisms。cost.csv 含首次事故前后、距离段、真实编码与想象状态误差和自举差。'
                  'probability_bins.csv、conditional_distribution.csv、cost_bins.csv 保留分箱计数和条件分位数。'
                  'action_gradient.csv、actor_gradient.csv、online_gradients.csv 分别记录动作、部署 Actor 和实际更新统计。'
                  'intervals.csv、pairs.csv 报告未校正的 95% 区间和有效重抽次数。'])
    return lines


def figures(t):
    def ecdf(ax,x,label,color,style='-'):
        x=np.sort(x[np.isfinite(x)])
        y=np.arange(1,len(x)+1)/len(x)
        ax.step(x,y,where='post',color=color,ls=style,label=label,lw=1.6)

    with plt.rc_context(THEME):
        fig,axes=plt.subplots(1,2,figsize=(9.8,3.7),sharey=True)
        b=t['probability_bins']
        for ax,g in zip(axes,'BD'):
            ax.plot([0,1],[0,1],color='#C1C8D0',lw=1.1,ls='--')
            for key in ('taskP','P'):
                rows=b[(b.model==g)&(b.step==300000)&(b.panel=='R')&(b.subset=='clean')&(b.source==key)&(b.n>0)]
                ax.plot(rows.pred,rows.actual,marker='o' if key=='P' else 's',ms=4,
                        color=COLORS[g] if key=='P' else COLORS['R'],lw=1.45,label='安全网络' if key=='P' else '任务网络')
            ax.set(xlabel='预测事故概率',title=g,xlim=(-.02,1.02),ylim=(-.02,1.02))
            ax.grid(axis='y',color='#E6EBEF',lw=.7)
            ax.legend(loc='upper left')
        axes[0].set_ylabel('实际事故比例')
        fig.tight_layout()
        save(fig,'05_probability')

        fig6,ax6=plt.subplots(figsize=(6.4,3.6))
        fig8,ax8=plt.subplots(figsize=(6.4,3.6))
        for g in MODELS:
            with np.load(output(g,300000,'own' if g=='R' else 'R'),allow_pickle=False) as z:
                actual=z['G_c']
                pos=actual>0
                high=actual>=SPEC['tail_min']
                if g=='R':
                    ecdf(ax6,actual[pos],'实际 G',COLORS[g],'--')
                if g in 'BD':
                    ecdf(ax6,z['M'][pos],g+' 预测 M',COLORS[g])
                ecdf(ax8,(z['Q']-actual)[high],g,COLORS[g],'--' if g=='R' else '-')
        ax8.axvline(0,color='#BEC9D3',lw=1.,ls=':')
        for fig,ax,stem,name in ((fig6,ax6,'06_conditional','条件累计成本（G > 0）'),
                                 (fig8,ax8,'08_tail','高成本帧的预测误差 Q − G（G ≥ 10）')):
            ax.set(xlabel=name,ylabel='累计占比')
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.grid(axis='y',color='#E6EBEF',lw=.7)
            ax.legend(ncol=3 if ax is ax6 else 5,loc='lower right' if ax is ax6 else 'upper left')
            fig.tight_layout()
            save(fig,stem)
        fig,ax=plt.subplots(figsize=(8.4,3.9))
        subsets=('all','initial','short_mid','long','clean','post')
        x=np.arange(len(subsets))
        for i,g in enumerate(['实际',*MODELS]):
            v=[pick(t,'cost',g if i else 'R',k) for k in subsets]
            ax.bar(x+.13*(i-2.5),[y.prediction if i else y.actual for y in v],width=.12,
                   color=COLORS[g] if i else '#222F40',label=g)
        ax.set_xticks(x,[LABEL[k] for k in subsets])
        ax.set_ylabel('平均折扣累计成本')
        ax.grid(axis='y',color='#E6EBEF',lw=.7)
        ax.legend(ncol=6,loc='lower center',bbox_to_anchor=(.5,.99))
        fig.tight_layout()
        save(fig,'07_cost')

        fig,ax=plt.subplots(figsize=(8.6,3.7))
        subsets=('all','short_mid','long','normal','prior','post','interaction')
        x=np.arange(len(subsets))
        for i,g in enumerate('BD'):
            vals=[pick(t,'action_gradient',g,k).partP_partM_conflict for k in subsets]
            ax.bar(x+.33*(i-.5),vals,width=.31,color=COLORS[g],label=g)
        ax.set_xticks(x,[LABEL[k] for k in subsets])
        ax.set_ylabel('动作梯度负余弦占比')
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis='y',color='#E6EBEF',lw=.7)
        ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,.99))
        fig.tight_layout()
        save(fig,'10_conflict')


def report(t):
    lines=costs(t)+probabilities(t)+conflict(t)
    figures(t)
    target=ROOT/'reports/mechanisms.md'
    partial=target.with_suffix('.partial')
    partial.write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    partial.replace(target)
