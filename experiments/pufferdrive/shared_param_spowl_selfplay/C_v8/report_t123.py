"""Charts and result text for the T1, T2 and T3 sections of REPORT_CV8.md."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from C_v7.figures_cv7 import THEME, MID, GRID
from driving_report import STYLE, table

NAMES=dict(default_actor='默认确定',mixed_actor='混合确定',default_random='默认随机',mixed_random='混合随机')
CLASSES=dict(safe='无事故到达',collision='首次碰撞',offroad='首次出界',timeout='无事故超时')


def find(table,**keys):
    mask=np.ones(len(table),bool)
    for k,v in keys.items():
        mask &= table[k].eq(v).to_numpy()
    selected=table[mask]
    if len(selected)!=1:
        raise KeyError((keys,len(selected)))
    return selected.iloc[0]


def q(row,k,pct=False):
    if pct:
        return f"{100*row[k]:+.2f} [{100*row[k+'_lo']:+.2f}, {100*row[k+'_hi']:+.2f}]"
    return f"{row[k]:+.4f} [{row[k+'_lo']:+.4f}, {row[k+'_hi']:+.4f}]"


def step(row):
    return f'{row.group}@{int(row.step)//1000}K'


def layout(title,panels,names):
    fig,axes=plt.subplots(1,panels,figsize=(13.6,4.85))
    fig.subplots_adjust(top=.72,bottom=.22,left=.07,right=.975,wspace=.24)
    fig.text(.035,.92,title,fontsize=17,weight='bold')
    if names:
        handles=[Line2D([],[],color=STYLE[g][0],marker=STYLE[g][1],ls=STYLE[g][2],ms=6,lw=2,label=g) for g in names]
        fig.legend(handles=handles,ncol=len(handles),loc='upper left',bbox_to_anchor=(.033,.89))
    for ax in axes:
        ax.grid(axis='y',color=GRID,lw=.75)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(pad=5)
    return fig,axes


def finish(fig,name,note):
    fig.text(.035,.044,note,color=MID,fontsize=10)
    path=ROOT/'figures'/(name+'.png')
    tmp=path.with_suffix('.partial')
    fig.savefig(tmp,format='png',facecolor='white',dpi=160)
    tmp.replace(path)
    plt.close(fig)


def draw(ax,x,y,g,**kw):
    c,m,ls=STYLE[g]
    ax.plot(x,y,color=c,lw=2,marker=m,ms=6,mec='white',mew=.6,ls=ls,**kw)


def charts(t):
    plt.rcParams.update(THEME)
    cal=t['calibration']
    groups=[g for g in STYLE if g in cal.group.unique()]
    long=cal[(cal.band=='long')&(cal.scope=='decision')]
    priority=[g for g in ('D0','C') if g in groups]
    for title,panels,filename,note in [
            ('长途任务的概率与得分误差',[('brier','Brier 分数'),('ece','期望校准误差 ECE'),('score_mae','任务得分 MAE')],
             '04_task_errors','初距 ≥100 m，事故前有效决策状态等权，保留首次事故动作。ECE 用十个等宽分箱。'),
            ('安全到达时间的预测误差',[('decision','有效决策状态等权'),('initial','每车初始状态等权')],
             '07_timing','仅统计长途真实无事故到达且预测成功概率 > 0.000001 的样本。时间误差单位为原生动作步。')]:
        fig,axs=layout(title,len(panels),groups)
        for ax,(key,name) in zip(axs,panels):
            timed=key in ('decision','initial')
            y='time_mae' if timed else key
            data=cal[(cal.band=='long')&(cal.scope==key)] if timed else long
            for g in groups:
                rows=data[data.group==g]
                draw(ax,rows.step/1000,rows[y],g)
            ax.set_title(name+(' · MAE' if timed else ''),loc='left')
            ax.set_xlabel('正式更新（千次）')
            if y=='ece':
                ax.yaxis.set_major_formatter(PercentFormatter(1,0))
            ax.set_ylim(bottom=0)
        finish(fig,filename,note)
    bins=t['probability_bins']
    bins=bins[(bins.event=='safe') & (bins.band=='long') & (bins.scope=='decision') & (bins.n>0)]
    panels=[('D0',200000),('D0',275000),('D0',300000)]+([('C',300000)] if 'C' in groups else [])
    fig,axs=layout('长途任务的高置信度预测与实际到达',2,None)
    for ax,high in zip(axs,[False,True]):
        ax.plot([0,1],[0,1],ls='--',color='#869BAF')
        for (g,k),c,m in zip(panels,['#8E5691','#1559B8','#BC491B','#00756F'],'so^D'):
            x=bins[(bins.group==g)&(bins.step==k)]
            if high:
                x=x[x.low>=.8]
            ax.plot(x.predicted,x.observed,marker=m,ms=7,mec='white',mew=.6,lw=2,color=c,label=f'{g}@{k//1000}K')
        ax.set_title('预测成功率 ≥80%' if high else '全部概率区间',loc='left')
        ax.set(xlim=(.795 if high else -.02,1.02),ylim=(-.03,1.04),xlabel='分箱内的平均预测概率')
        ax.xaxis.set_major_formatter(PercentFormatter(1,0))
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    axs[0].set_ylabel('实际无事故到达率')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper left',ncol=4,bbox_to_anchor=(.033,.89))
    finish(fig,'05_reliability','长途有效决策状态等权。灰线表示完全校准，右图只保留 [80%,90%) 与 [90%,100%]，各箱样本数见附表。')
    fig,axs=layout('长途任务的预测概率与实际结局',2,priority)
    for ax,(scope,title) in zip(axs,[('initial','每车初始状态等权'),('decision','有效决策状态等权')]):
        for g in priority:
            x=cal[(cal.scope==scope)&(cal.band=='long')&(cal.group==g)]
            c=STYLE[g][0]
            ax.plot(x.step/1000,x.p_safe,color=c,ls='--',lw=1.8,marker='s',ms=5)
            ax.plot(x.step/1000,x.actual,color=c,lw=2.0,marker='o',ms=6)
            ax.fill_between(x.step.to_numpy()/1000,x.p_safe.to_numpy(),x.actual.to_numpy(),color=c,alpha=.08)
        ax.set_title(title,loc='left')
        ax.set_xlabel('正式更新（千次）')
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    finish(fig,'06_probabilities','虚线方点为平均预测概率，实线圆点为实际无事故到达率。右图按有效状态加权，耗时更长的首生轨迹占比更大。')
    qtab=t['cost_calibration']
    fig,axs=layout('同一批首生轨迹上的安全成本预测',2,None)
    x=qtab[(qtab.reference=='D275') & (qtab.subset=='all')]
    ids=np.arange(len(x))
    for ax,(key,title) in zip(axs,[('head','即时事故帧'),('q1','剩余折扣事故帧')]):
        ax.set_title(title,loc='left')
        ax.axhline(x[key+'_actual'].iloc[0],color='#AD461C',ls='--',lw=2,label='真实均值')
        ax.bar(ids+(-.175 if key=='q1' else 0),x[key+'_prediction'],width=.35 if key=='q1' else .58,
               color='#1559B8',label='原始解码')
        if key=='q1':
            ax.bar(ids+.175,x.q2_prediction,width=.35,color='#00837E',label='逐 bin 逆变换')
        ax.set_xticks(ids,[f'{r.group}\n{r.step//1000}K' for r in x.itertuples()],fontsize=9.5)
        ax.set_ylim(bottom=0)
    fig.legend(*axs[1].get_legend_handles_labels(),loc='upper left',ncol=3,bbox_to_anchor=(.033,.89))
    finish(fig,'10_costs','所有模型读取同一 D0@275K 的真实状态与动作。包含事故后全部决策。左图为正样本加权训练的即时头，右图为同一累计头的两种读数。')


def long_calib(row):
    return [step(row),row.n,f'{row.p_safe:.2%}',f'{row.actual:.2%}',f'{row.brier:.4f}',f'{row.ece:.2%}',
            f'{row.score_mae:.4f}',f'{row.time_mae:.2f}',f'{row.high_coverage:.2%}',f'{row.high_error:.2%}']


def t1_text(t,history):
    c=t['calibration']
    d=c[(c.band=='long')&(c.scope=='decision')]
    sel=d[(d.group=='D0')|(d.step==300000)|((d.group=='C')&d.step.isin((50000,200000,275000)))]
    old=t['replay_comparison']
    changes=old[['safe_success','success','collision','offroad','timeout','episode_length']].sum(axis=1)
    lines=['## T1　长途任务的概率失准与驾驶变化',
        f'用原权重补齐历史 D（D0）七个节点的概率。与保存的闭环逐车核对，到达、无事故到达、碰撞、出界、超时和首生长度共 {changes.sum()} 处不一致。'
        '下表长途指首生初距至少 100 m。每个有效决策状态等权，保留首次事故动作，事故后停止任务计分。每车等权看起点切片。高置信指预测成功率 ≥80%，错误率以这些预测为分母。总概率和时间分布均由五个成员各自解码后再平均。',
        table('组|有效状态|预测安全|实际安全|Brier|ECE|得分 MAE|成功时间 MAE 步|高置信覆盖|高置信错误',
              [long_calib(r) for r in sel.itertuples()])]
    def show_cell(data,g,k,scope,band):
        r=find(data,group=g,step=k,scope=scope,band=band)
        return f'{int(r.n):,} · {r.p_safe:.1%} / {r.actual:.1%} · {r.brier:.3f}'
    cells=[('D0',200000),('D0',275000),('D0',300000)]
    if not history:
        cells.extend([(g,300000) for g in ('R','A','B','E','C')])
    lines.extend(['同一批首生轨迹分两种权重。每格依次列样本数、平均预测安全率 / 实际安全率、Brier。决策状态等权时，行程较长的车辆对分母贡献更多。',
        table('组|全车起点|全车有效状态|长途起点',
              [[f'{g}@{k//1000}K',show_cell(c,g,k,'initial','all'),show_cell(c,g,k,'decision','all'),
                show_cell(c,g,k,'initial','long')] for g,k in cells]),
        '长途再按初始距离细分，下面按有效状态计。区间下界计入本段。',
        table('组|100 至 <150 m|150 至 <200 m|≥200 m',
              [[f'{g}@{k//1000}K',*[show_cell(c,g,k,'decision',b) for b in ('100–150','150–200','≥200')]]
               for g,k in cells if g in ('D0','C')])])
    dif=t['paired_task']
    subs=dif[dif.subset.eq('decision/long')&((dif.left.eq('D0'))|(dif.left.ne(dif.right)))]
    lines.extend(['长途误差配对差如下，ECE 用百分点，其余为原单位。按场景重抽 20,000 次得到 95% 百分位区间，同一场景的所有车辆、动作、时点和重复一起进入样本。每次都按留在样本中的有效帧数重算分母和分箱。单 Seed 仅反映场景抽样差异。',
        table('前者减后者|Brier|ECE 点|得分 MAE|时间 MAE 步',[[f'{r.left}@{r.left_step//1000}K − {r.right}@{r.right_step//1000}K',
            q(r._asdict(),'brier'),q(r._asdict(),'ece',True),q(r._asdict(),'score_mae'),q(r._asdict(),'time_mae')]
            for r in subs.itertuples()]),
        '![任务概率与得分误差](figures/04_task_errors.png)',
        '![预测与实际成功率](figures/06_probabilities.png)'])
    event=t['event_calibration']
    bins=t['probability_bins']
    entries=[('D0',200000),('D0',275000),('D0',300000)]+([] if history else [('C',300000)])
    sub=[]
    for g,k in entries:
        meta=dict(group=g,step=k,scope='decision',band='long')
        values=[]
        for cl in CLASSES:
            r=find(event,**meta,event=cl)
            values.append(f'{r.predicted:.2%} / {r.observed:.2%}')
        for j in (.8,.9):
            r=find(bins,**meta,event='safe',low=j)
            values.append(f'{int(r.n_actual):,}/{int(r.n):,} ({r.observed:.2%})')
        sub.append([f'{g}@{k//1000}K',*values])
    lines.extend(['四类结局按首个决定性事件归类，事故与到达同帧时事故优先。前四列为预测均值 / 实现频率。最后两列为对应成功概率分箱中实际安全到达的状态数和占比。每个分箱左闭右开，最后一箱含 100%。',
        table('组|安全到达|碰撞|出界|无事故超时|80% 至 <90%|90% 至 100%',sub),
        '![高置信度分箱](figures/05_reliability.png)',
        '![时间预测误差](figures/07_timing.png)'])
    mat=t['matched_states']
    h=mat[(mat.panel=='D275:300')&(mat.band=='long')]
    def two(a,b,key,spec='.2f'):
        return f'{a[key]:{spec}} → {b[key]:{spec}}'
    sub=[]
    for tick in (0,20,40,60):
        a,b=[find(h,tick=tick,step=k) for k in (275000,300000)]
        sub.append([tick,f'{a.n_active}/{b.n_active}',a.n_common,
                    *[two(a,b,key) for key in ('distance','progress_mps','action_long')],two(a,b,'steer','.4f'),
                    two(a,b,'p_safe','.1%'),two(a,b,'safe_success','.1%'),two(a,b,'score','.3f')])
    lines.extend(['按同场景同车匹配 D0@275K → 300K。每行只统计执行该动作前双方都仍有效的车辆，结局已定者退出，后续不补零。动作在归一化空间。推进速度为执行一步后目标余距减少量除以原生时间间隔。',
                  table('动作前步数|仍有效 275/300|共同|余距 m|推进 m/s|纵向|转向|预测安全|实际安全|预测得分',sub)])
    p=find(t['paired_states'],panel='D275:300',tick=60,band='long')
    lines.append('**D0 的变化集中在 275K 到 300K。** 初始状态等权时，长途 272 辆车平均预测安全率从 84.06% 到 83.41%，实际从 91.18% 降到 71.32%。起点纵向动作更大，第 20 步后推进速度偏低。'
                 f"第 60 步仍可配对者余距差为 {q(p,'distance')} m，推进速度差为 {q(p,'progress_mps')} m/s。"
                 '长途有效决策中，300K 的预测超时概率仅 2.30%，实际超时占 26.80%。成功条件时间 MAE 从 2.43 升到 6.38 步。条件误差只用实际安全到达且成功概率超过 0.000001 的状态。'
                 '失准与行为退化在同一轮检查点间出现。实际结局依赖后续动作，即使起点已有预测误差，也无法确定训练中谁先变化。')
    if not history:
        comp=find(dif,left='C',right='D0',left_step=300000,right_step=300000,subset='decision/long')
        indicators=[]
        for key,name in [('brier','Brier'),('ece','ECE'),('score_mae','得分 MAE'),('time_mae','时间 MAE')]:
            label='下降' if comp[key+'_hi']<0 else '上升' if comp[key+'_lo']>0 else '区间含零'
            indicators.append(name+label)
        lines.append('**条件分布 C 与 D0 同在 300K。** 长途决策口径的配对结果为'+'、'.join(indicators)+'。自身策略闭环可能访问不同状态，需结合共同快照上的任务排序和干预结果判断可用性。')
    lines.append('两套复评集另按相同定义计算[模型分层误差](analysis/t123/heldout_calibration.csv)、[误差配对差](analysis/t123/heldout_paired.csv)、[结局校准](analysis/t123/heldout_events.csv)和[概率分箱](analysis/t123/heldout_bins.csv)。R/E/A/B 的 200K 共同起点用 D0 的对应数据。')
    lines.append('[各距离段与起点切片](analysis/t123/calibration.csv) · [四类结局](analysis/t123/event_calibration.csv) · [十个等宽分箱](analysis/t123/probability_bins.csv) · [配对误差](analysis/t123/paired_task.csv) · [各版本有效车辆](analysis/t123/matched_states.csv) · [同车差](analysis/t123/paired_states.csv) · [历史重放](analysis/t123/replay_comparison.csv)')
    return lines


def t2_text(t):
    data=t['cost_calibration']
    own=data[(data.reference=='own') & (data.subset=='all')]
    ref=data[(data.reference=='D275') & (data.subset=='all')]
    def triple(r,key):
        return ' / '.join(f"{r[key+'_'+k]:.3f}" for k in ('mae','rmse','bias'))
    own_below=int((own.q1_bias_hi<0).sum())
    ref_below=int((ref.q1_bias_hi<0).sum())
    lines=['## T2　首生累计事故成本和解码敏感性',
           '每一碰撞或出界帧成本为 1，其他帧为 0。从真正到达或时限向前按 0.997 反推，首次事故之后继续计。即时头只对当帧事故，训练中事故正样本权重为 10。累计头对真实未来事故帧折扣和。下表均按完整轨迹所有动作帧等权。',
           '### 各模型自身确定性闭环',
           table('模型|帧数|真实当帧 / 即时头|即时 MAE / RMSE / Bias|真实累计|累计预测 Q1|累计偏差及 95% 区间',
                 [[step(r),r.n,f'{r.head_actual:.4f} / {r.head_prediction:.4f}',triple(r._asdict(),'head'),
                   f'{r.q1_actual:.4f}',f'{r.q1_prediction:.4f}',q(r._asdict(),'q1_bias')] for r in own.itertuples()]),
           '### 同一批物理输入与实际动作',
           '固定 D0@275K 的全部 63,527 帧及其后续驾驶。各组用本组编码器在相同观测与动作上前向。Q1 为原始解码 symexp(Σ pᵢ bᵢ)，Q2 为同一份 logits 的 Σ pᵢ symexp(bᵢ)，两者均逐成员计算再取均值。真实累计均值为 0.8132。异策略的共同续跑只用于固定标签对照。',
           table('模型|Q1|Q2|Q1 MAE / RMSE / Bias|Q2 MAE / RMSE / Bias|MAE 差 Q2 − Q1',
                 [[step(r),f'{r.q1_prediction:.4f}',f'{r.q2_prediction:.4f}',triple(r._asdict(),'q1'),
                   triple(r._asdict(),'q2'),q(r._asdict(),'q2_minus_q1_mae')] for r in ref.itertuples()]),
           '![累计和单步成本](figures/10_costs.png)']
    cases=data[(data.reference=='D275')&(data.group=='D0')&(data.step==300000)]
    names={'Gc=0':'真实成本零','0<Gc<1':'(0, 1)','1≤Gc<3':'[1, 3)','3≤Gc<10':'[3, 10)','Gc≥10':'≥10',
           'before_1':'事故前 1','before_5':'事故前 5','before_10':'事故前 10','before_20':'事故前 20',
           'H3_weighted':'H=3 窗口权重','long':'长途全部帧'}
    lines.extend(['D0@300K 对这批共同轨迹的分层结果。事故前 1 步指即将触发首次事故的动作，其他步数从该动作向前数。H=3 口径对可采样的完整车辆及车内合法起点分别等权，按每个窗口中的有效决策位置求总和比。',
        table('样本|帧数|预测当帧|真实累计|Q1|Q2|Q1 MAE|Q1 Bias',
              [[names[r.subset],r.n,*[f'{v:.3f}' for v in (r.head_prediction,r.q1_actual,r.q1_prediction,
                              r.q2_prediction,r.q1_mae,r.q1_bias)]] for r in cases.itertuples() if r.subset in names]),
        f'**历史 D 的全帧累计成本反复低估。** 在纳入的全部模型节点中，自身闭环 {own_below}/{len(own)}、共同轨迹 {ref_below}/{len(ref)} 个节点的累计 Q1 均值偏差区间完全低于零。'
        'D0@300K 在共同轨迹的低估主要出现在高成本区，零成本帧反而有正偏，长途均值也未表现同样的系统性低估。改为逐 bin 逆变换只将共同轨迹的均值从 0.3219 提到 0.3424，MAE 差的区间含零。Two-hot 的概率不必等于真实回报分布。这些数据无法将低估单独归因于 symlog 或解码。'
        '建议优先在冻结的同策略尾部高成本样本上逐步对比单步 TD 自举标签与实测累计成本，确定偏差首先出现的时点。本轮保留原解码与 PID。'])
    logs=t['training_pid']
    checkpoints=logs[(logs.step>=200000)&(logs.step%50000==0)&((logs.group=='D0')|(logs.step==300000))]
    lines.extend(['下列数值取自训练日志的实际重算节点。近期经验成本读取 empirical.c_emp，100K 标定值固定。PID 使用策略预测 cost_batch 的 EMA。近期完整车辆、混合回放小批次和验证轨迹的样本分布不同。',
        table('模型|近期经验|cost_batch|EMA|预算|积分|实际乘子',
              [[step(r),*[f'{v:.4f}' for v in (r.c_emp,r.cost_batch,r.ema_cost,r.d_k,r.I,r.lambda_eff)]] for r in checkpoints.itertuples()]),
        '[成本分层及区间](analysis/t123/cost_calibration.csv) · [同场景比较](analysis/t123/paired_cost.csv) · [训练成本及 PID](analysis/t123/training_pid.csv) · [共同候选动作成本排序](analysis/interventions/cost_ranking.csv)'])
    return lines


def t3_text(t):
    d=t['deployment']
    pairs=t['paired_deployment']
    rows=[]
    for mode,n in NAMES.items():
        row=[n]
        for k in (200000,275000,300000):
            all_v=find(d,variant=mode,step=k,band='all')
            long=find(d,variant=mode,step=k,band='long')
            row.append(f'{all_v.safe_success:.2%} / {long.safe_success:.2%}')
        diff=find(pairs,kind='time',left=mode,left_step=300000,right_step=275000,band='long')
        rows.append([*row,q(diff,'safe_success',True),f'{long.timeout:.2%}',f'{long.progress_mps:.2f}'])
    change=find(pairs,kind='change_difference',left='mixed_random',left_step=300000,right_step=275000,band='long')
    return ['## T3　训练式偏好和随机动作是否能避免退化',
        'D0 同一固定车群。每列为全车 / 长途无事故到达率。混合偏好按训练分布在生命周期开始时采样，10% 默认，其余均匀。随机 Actor 采用同一场景、槽位和时间步的配对噪声，三次重复在场景内共同重采样。确定性模式各一次。',
        table('偏好与动作|200K|275K|300K|长途 300K − 275K 点|长途 300K 超时|长途推进 m/s',rows),
        f"**四种模式的长途安全到达均下降。** 训练式混合随机比默认确定性减轻 {q(change,'safe_success',True)} 个百分点，仍下降 13.36 个百分点。"
        '切换部署条件可缓解部分跌幅，无法解释全部退化。此处只改变冻结策略部署偏好和是否采样动作，未复刻训练回放池的历史策略混合。',
        '[各距离段](analysis/t123/deployment.csv) · [场景配对](analysis/t123/paired_deployment.csv) · [各次随机重复](analysis/t123/individual_repeats.csv)']


def publish(t,history):
    charts(t)
    lines=t1_text(t,history)+t2_text(t)+t3_text(t)
    path=ROOT/'reports/t123.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n\n'.join(lines)+'\n')
    tmp.replace(path)
    print(path,flush=True)
