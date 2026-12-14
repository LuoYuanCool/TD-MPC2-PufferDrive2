"""Compact tables for C_v8, using paired branch labels saved in artifacts/interventions."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from C_v7.figures_cv7 import THEME, MID, GRID
from driving_report import table,STYLE
from common_sp import atomic_write_text

MODEL_STYLE = {'D300':'D0','C300':'C','R300':'R','B300':'B'}
NAMES = {'D275':'历史 D 275K','D300':'历史 D 300K','R300':'R','B300':'B','C300':'C'}
METHODS = dict(G1='局部 G1',G2='一步 G2',G3='三步 G3',segment='三动作片段')


def item(frame, **where):
    mask = np.ones(len(frame),bool)
    for key,v in where.items():
        mask &= (frame[key]==v).to_numpy()
    x = frame.loc[mask]
    if len(x)!=1:
        raise KeyError((where,len(x)))
    return x.iloc[0]


def fmt(x,k,pct=False):
    if not np.isfinite(x[k]):
        return '—'
    unit = 100 if pct else 1
    digits = 2 if pct else 4
    vals = [unit*x[k+t] for t in ('','_lo','_hi')]
    a,b,c = [f'{v:+.{digits}f}' for v in vals]
    return f'{a} [{b}, {c}]'


def save(fig,name):
    path = ROOT/'figures'/(name+'.png')
    tmp = path.with_suffix('.partial')
    fig.savefig(tmp,format='png',facecolor='white',dpi=165)
    tmp.replace(path)
    plt.close(fig)


def figures(world,effects):
    with plt.rc_context(THEME):
        fig,axes = plt.subplots(2,3,figsize=(13.4,8.2))
        fig.subplots_adjust(left=.069,right=.982,bottom=.13,top=.80,hspace=.47,wspace=.30)
        fig.text(.04,.94,'同一中段快照上的真实编码与多步展开',fontsize=18,weight='bold')
        keys = ['mae','brier','cost_mae','concordance','grad_cos','gain_ref']
        titles = ['任务得分 MAE','安全到达 Brier','累计成本 MAE','可区分动作对一致率','动作梯度与真实编码的余弦','选优收益 · 相对 D 275K 动作']
        for ax,k,title in zip(axes.flat,keys,titles):
            for model,g in MODEL_STYLE.items():
                c,m,ls = STYLE[g]
                y = [item(world,scope='middle',model=f'{model}/H{h}')[k] for h in range(4)]
                ax.plot(range(4),y,marker=m,ls=ls,color=c,lw=2,label=NAMES[model])
            ax.set_title(title,loc='left',fontsize=12)
            ax.set_xticks([0,1,2,3],['真实','1 步','2 步','3 步'])
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.grid(axis='y',color=GRID)
        fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=4,bbox_to_anchor=(.035,.90),loc='upper left')
        fig.text(.035,.027,'同一首生车辆在第 40 步动作前的状态。各模型分别编码第 37 至 40 步的观测，按已执行动作滚推至第 40 步，比较同一组候选。',fontsize=10,color=MID)
        save(fig,'11_world_model')

        fig,axes=plt.subplots(1,3,figsize=(13.6,5.1))
        fig.subplots_adjust(left=.11,right=.98,top=.75,bottom=.22,wspace=.18)
        fig.text(.04,.93,'真实分支的任务得分变化',fontsize=18,weight='bold')
        handles=[]
        for model,y in [('D300',-.12),('C300',.12)]:
            c,m,_=STYLE[MODEL_STYLE[model]]
            handles.append(Line2D([],[],color=c,marker=m,lw=2,label=NAMES[model]))
            for ax,(group,control,title) in zip(axes,[
                    ('available','base','正向减原动作'),('available','random','正向减等幅随机'),
                    ('both','neg','双侧可行时正向减反向')]):
                ax.set_title(title,loc='left',fontsize=12)
                for j,method in enumerate(METHODS):
                    row = effects[(effects.model==model)&(effects.method==method)&(effects.boundary==group)&
                                  (effects.intervention=='pos')&(effects.control==control)&(effects.scope=='all')]
                    if row.empty:
                        continue
                    r = row.iloc[0]
                    ax.plot([r.score_lo,r.score_hi],[j+y]*2,color=c,lw=2)
                    ax.plot(r.score,j+y,color=c,marker=m,ms=7)
                ax.set_yticks(range(4),list(METHODS.values()) if ax is axes[0] else [])
                ax.set_ylim(3.5,-.5)
                ax.axvline(0,ls='--',color=MID,lw=.9)
                ax.grid(axis='x',color=GRID,lw=.75)
                ax.xaxis.set_major_locator(MaxNLocator(5))
        fig.legend(handles=handles,ncol=2,bbox_to_anchor=(.035,.89),loc='upper left')
        fig.text(.04,.086,'点为实际折扣任务得分配对差，线为场景聚类 95% 区间。横轴各图独立，右图仅使用双侧均可执行的快照。',color=MID,fontsize=10)
        fig.text(.04,.041,'G1、G2、G3 只改变第一步。三动作片段连续改变三个控制点，各自使用局部梯度。',color=MID,fontsize=10)
        save(fig,'12_native_interventions')


def cross_section(cross):
    lines=['### T4　长途自车和周车分别换用后期策略',
           '固定 68 个场景、272 辆初距至少 100 m 的首生车。每个分支单独替换一辆研究车，其余受控车辆依指定周车策略驾驶。推进速度按起始距离减末距、再除以首生时长计算。表中数字为历史 D 的更新千次。']
    cells=[]
    for fixed in (0,1):
        part=cross[cross.fixed_first==fixed]
        for _,x in part.dropna(subset=['safe_n']).iterrows():
            cells.append(['锁首步' if fixed else '全程',x.ego[1:],x.bg[1:],f'{x.safe_n:.0f}/272 ({x.safe:.2%})',
                          f'{x.incident:.2%}',f'{x.timeout:.2%}',f'{x.advance:.2f}',f'{x.speed:.2f}',f'{x.end_distance:.2f}'])
    lines += [table('范围|自车|周车|无事故到达|事故|超时|推进 m/s|均速 m/s|余距 m',cells),
              '锁首步时，所有车辆第一步均执行同一份 275K 联合动作，从第二步起分别切换。自车和周车主效应为另一因素两种水平下的平均差。交互为新周车下的自车效应减旧周车下的自车效应。率差单位为百分点，括号中为 20,000 次场景配对 Bootstrap 的 95% 区间。']
    cells=[]
    for fixed in (0,1):
        for k,n in (('ego','自车'),('others','周车'),('interaction','交互'),('both','双方同时')):
            x=item(cross,fixed_first=fixed,name=k)
            cells.append(['锁首步' if fixed else '全程',n,fmt(x,'safe',True),fmt(x,'incident',True),
                          fmt(x,'timeout',True),fmt(x,'advance')])
    lines += [table('范围|效应|无事故到达差|事故差|超时差|推进速度差 m/s',cells)]
    a,b,c,d=[item(cross,fixed_first=0,name=k) for k in ('D275/D275','D300/D275','D275/D300','D300/D300')]
    delta=item(cross,fixed_first=1,name='interaction')
    diag=cross[(cross.fixed_first==0)&(cross.ego==cross.bg)]
    mism='/'.join(str(int(v)) for v in diag.safe_mismatches)
    lines += [f'相对 275K，自车单换和周车单换分别净少 {a.safe_n-b.safe_n:.0f}、{a.safe_n-c.safe_n:.0f} 辆，双方同时更换净少 {a.safe_n-d.safe_n:.0f} 辆，超时增加 {(d.timeout-a.timeout)*272:.0f} 辆。两者共同变化时退化明显超过两个单换点估计之和。锁住首步后，交互仍为 {fmt(delta,"safe",True)} 个百分点。这个结果支持后续车队交互放大退化，不能单独归因给某辆车或某种 Critic。',
              f'分支使用 64 槽快照批次。与历史 16 图评估逐车核对，200K、275K、300K 同策略分支分别有 {mism} 辆安全结局不同。上表仅在相同分支路径内配对，主结果沿用历史闭环。[交叉明细](analysis/interventions/cross.csv) · [配对区间](analysis/interventions/cross_summary.csv)']
    return lines


def world_section(world,cost):
    rows=[]
    for name in ('D275','D300','R300','B300','C300'):
        for h in range(4):
            x=item(world,scope='middle',model=f'{name}/H{h}')
            rows.append([NAMES[name],h,f'{x.native_mae:.4f}',f'{x.mae:.4f}',f'{x.brier:.4f}',f'{x.cost_mae:.4f}',
                         f'{x.concordance:.2%}',f'{x.gain_ref:+.5f}',f'{x.grad_cos:.3f}'])
    lines=['### T5　同一物理时刻的真实编码与模型展开',
           '取历史 D 275K 和 300K 在第 40 步前仍可执行且尚无事故的长途车辆，分别为 259 与 264 辆。同一辆车可贡献两份快照。各模型用自己的 Encoder 编码第 37、38、39 或 40 步观测，向前输入已执行动作，比较同一时刻、同一候选。没有跨越事故或重生。',
           '轨迹 MAE 用快照来源策略原动作，随后同策略续跑。其余列用统一去重首步池，含 9 个检查点的均值动作与 C、D 正反梯度和匹配随机动作。第一步周车及后续所有车辆固定为 D 275K。真实安全到达得分为 0.99 的到达前步数次幂，其他结局为零。预测并列最高按其真实得分等权，选优收益相对 D 275K 同快照动作。动作对仅计真实可区分者，预测同分计半。',
           table('模型|步|轨迹 MAE|候选 MAE|Brier|成本 MAE|动作排序|选优收益|梯度余弦',rows),
           '任务与成本误差按去重候选加权，选优收益按快照等权。余弦比较相同动作在展开和真实编码下的任务得分动作梯度，零梯度不参与。以下为同快照配对差。']
    contrasts=['D300/H3 - D300/H0','C300/H3 - C300/H0','B300/H0 - R300/H0','B300/H3 - R300/H3','(B300 - R300) H3-H0','C300/H0 - D300/H0','(C300 - D300) H3-H0']
    cells=[]
    for key in contrasts:
        x=item(world,scope='middle',model=key)
        cells.append([key,fmt(x,'mae'),fmt(x,'brier'),fmt(x,'concordance',True),fmt(x,'gain_ref')])
    lines += [table('对照|候选 MAE 差|Brier 差|排序差 pp|选优收益差',cells),
              'B 与 R 同时改变任务 TD 当前输入和经过动力学的梯度路径。应结合真实闭环和这里的配对差解释，不能把差异全部归给输入质量。',
              '![多步预测与决策误差](figures/11_world_model.png)',
              '[三种快照汇总及配对差](analysis/interventions/world_model.csv) · [去重候选及原始评分](artifacts/interventions/candidate_scores.csv.gz)',
              '#### T2 补充　候选成本排序',
              '这些是同一批首步动作干预。完整首生累计成本使用原生事故帧，首次事故之后继续按 0.997 累积。即时头只与当步事件比较。795 个快照中，所有同快照候选的首步事故标签均相同，可区分对数为零，即时头排序以横线标记。Q1 先取 symlog 期望再逆变换，Q2 对同一份 Logit 逐 bin 逆变换后取期望。每种预测逐成员解码再平均。降本为 D 275K 首步动作的实际成本减去预测最低成本动作的实际成本。']
    cells=[]
    for name in SPEC_MODELS:
        a,b,c=[item(cost,scope='all',model=name+'/'+kind) for kind in ('head','q1','q2')]
        cells.append([name,'—' if not a.distinguishable else f'{a.concordance:.2%}',f'{b.concordance:.2%}',f'{c.concordance:.2%}',
                      f'{b.mae:.4f}',f'{c.mae:.4f}',f'{b.bias:+.4f}',fmt(b,'gain_ref')])
    lines += [table('模型|即时头排序|Q1 排序|Q2 排序|Q1 MAE|Q2 MAE|Q1 Bias|Q1 降本',cells),
              '[成本选优、配对差及分层区间](analysis/interventions/cost_ranking.csv)。候选池中的误差反映固定 D 275K 续跑，不直接替代各模型自身闭环校准。']
    return lines


SPEC_MODELS = ('D200','D250','D275','D300','R300','E300','A300','B300','C300')


def gradient_section(coverage,effects,tails):
    lines=['### T6　实际动作干预和跨步尾值梯度',
           'G1 是当前任务得分对首动作的局部梯度。G2、G3 分别展开 1、3 步，对折扣后的尾部任务得分求首动作梯度。后续动作由冻结 Actor 根据预测状态产生，求导穿过策略输入和动力学。这三项回到原生模拟器均只改第一步。三动作片段另取基准自车前三步动作，在三份真实基准状态分别求局部梯度，按预先计算的动作序列干预。片段数据不计入单步 Critic 排序。',
           '按各自 Actor 均值为锚点，周车及干预后续跑固定为历史 D 275K。两模型基准均需前三步无决定性事件且仍可继续。干预本身触发提前事故或结束仍计入。不同模型的方向测试含锚点差异，同一候选池的评分对照另列。',
           '归一化动作空间的 L2 上限为 0.1。先缩到正反方向都可执行的半径，若不足 0.00001，单列可行侧，另一侧记零位移。随机对照用相同半径和相同角度流抽两次，按快照平均。分母为 272 个长途初始和 523 个中段快照，共 795。']
    cov=[]
    for model in ('D300','C300'):
        for m in METHODS:
            x=item(coverage,scope='all',model=model,method=m)
            cov.append([model,METHODS[m],f'{x.n}/{x.total} ({x.coverage:.2%})',f'{x.safe_n}/{x.failed_n}',
                        f'{x.two_steps}/{x.one_steps}/{x.zero_steps}',f'{x.mean_radius:.4f}',f'{x.full_radius:.2%}',fmt(x,'cos_to_local')])
    lines += [table('模型|探针|共同有效|基准安全/失败|双侧/单侧/零位移|均半径|足额率|与 G1 余弦',cov),
              '双侧、单侧和零位移按控制点计，片段有三个控制点。下表使用全部正向可行快照，片段要求三个控制点都能正向扰动。净变化按快照计数，同车多个时刻可重复。有效率为真实得分提高数除以非平局数。预测变化在 G2、G3 指尾值变化，片段指三处局部得分变化均值。',
              '#### 正向相对未扰动动作']
    rows=[]
    for model in ('D300','C300'):
        for m in METHODS:
            sel=dict(model=model,method=m,scope='all',intervention='pos',boundary='available')
            x=item(effects,control='base',**sel)
            r=item(effects,control='random',**sel)
            valid='—' if not np.isfinite(x.direction_valid) else f'{x.direction_valid:.2%}'
            rows.append([model,METHODS[m],int(x.n),f'{x.radius:.4f}',f'{x.predicted:+.4f}',fmt(x,'score'),fmt(r,'score'),
                         f'{x.changed:.2%}',valid,f'{x.rescued_n:.0f}/{x.lost_n:.0f}/{x.net_n:+.0f}',
                         f'{100*x.safe:+.2f}',f'{100*x.collision:+.2f}',f'{100*x.offroad:+.2f}'])
    lines += [table('模型|探针|n|半径|预测变化|真实得分差|相对随机得分差|可区分率|有效率|救回/转失/净增|安全 pp|碰撞 pp|出界 pp',rows),
              '#### 正向相对反向，仅双侧可行快照']
    by_origin=[]
    for model in ('D300','C300'):
        for m in METHODS:
            row=[model,METHODS[m]]
            for scope in ('start','D275','D300'):
                a=item(effects,scope=scope,model=model,method=m,intervention='pos',boundary='available',control='base')
                row.append(f'{a.rescued_n:.0f}/{a.lost_n:.0f}/{a.net_n:+.0f}（{int(a.n)}）')
            by_origin.append(row)
    lines.insert(-1,table('正向相对原动作|探针|长途起点|275K 中段|300K 中段',by_origin))
    lines.insert(-1,'分层列示救回、转失、净救回及括号中的可行车辆数。每列同车只计一次，不跨列相加为独立车辆。')
    rows=[]
    for model in ('D300','C300'):
        for m in METHODS:
            q=effects.loc[(effects.scope=='all')&(effects.intervention=='pos')&(effects.control=='neg')&
                          (effects.model==model)&(effects.method==m)]
            if q.empty:
                continue
            x=q.iloc[0]
            rows.append([model,METHODS[m],int(x.n),fmt(x,'score'),fmt(x,'safe',True),fmt(x,'collision',True),fmt(x,'offroad',True)])
    lines += [table('模型|探针|n|真实得分差|安全 pp|碰撞 pp|出界 pp',rows),
              '![真实动作干预](figures/12_native_interventions.png)',
              '#### 同一候选池里的局部与跨步价值排序']
    rows=[]
    for model in ('D300','C300'):
        for m in ('G1','G2','G3'):
            x=item(tails,scope='all',model=model+'/'+m)
            rows.append([model,m,f'{x.distinguishable:.2%}',fmt(x,'concordance',True),f'{x.top:.4f}',fmt(x,'gain'),fmt(x,'gain_ref')])
    lines += [table('模型|评分|可区分对|排序一致率 %|选优真实得分|较自身 Actor 收益|较 D 275K 收益',rows),
              '共同候选池在当前模型各自编码上独立评分。尾值在短期内没有显式事故项，其排序只能检验尾部信号本身。']
    pairs=pd.read_csv(ROOT/'analysis/interventions/gradient_pairs.csv')
    rows=[]
    for _,x in pairs[(pairs.scope=='all')&(pairs.intervention=='pos')].iterrows():
        rows.append([x.model,int(x.n),fmt(x,'score'),fmt(x,'safe',True),fmt(x,'collision',True),fmt(x,'offroad',True)])
    lines += ['每项变化先减自身未扰动基准，再在两边均能正向扰动的相同快照上比较。不同方向在动作边界的可行半径仍可能不同。',
              table('正向增益之差|共同 n|得分差|安全 pp|碰撞 pp|出界 pp',rows),
              '[覆盖率与梯度](analysis/interventions/coverage.csv) · [逐种边界与分层的真实收益](analysis/interventions/gradient_effects.csv) · [共同可行配对差](analysis/interventions/gradient_pairs.csv) · [同候选排序](analysis/interventions/tail_ranking.csv) · [方案](configs/interventions.json)']
    return lines


def conclusions(world,tails,effects):
    lines=['#### 机制结论']
    for k in ('D300','C300'):
        a=item(world,scope='middle',model=f'{k}/H3 - {k}/H0')
        b=item(tails,scope='all',model=f'{k}/G3 - {k}/G1')
        c=item(effects,scope='all',boundary='available',intervention='pos',control='base',model=k,method='G3')
        r=item(effects,scope='all',boundary='available',intervention='pos',control='random',model=k,method='G3')
        judgement='误差增大' if a.mae_lo>0 else ('误差减小' if a.mae_hi<0 else '误差变化区间覆盖零')
        verdict=('真实得分同时高于未扰动和随机对照，仍需结合事故代价解释。' if min(c.score_lo,r.score_lo)>0
                 else '真实得分没有同时显示优于未扰动和等幅随机动作的证据。')
        lines.append(f'{NAMES[k]} 三步展开相对真实编码的候选得分{judgement}，MAE 差 {fmt(a,"mae")}。'
                     f'G3 与 G1 的同候选排序差 {fmt(b,"concordance",True)} 个百分点。'
                     f'G3 正向干预相对 Actor 的得分差 {fmt(c,"score")}，碰撞差 {fmt(c,"collision",True)} 个百分点。{verdict}')
    benefit = effects[(effects.scope=='all')&(effects.boundary=='available')&(effects.intervention=='pos')
                     &(effects.method.isin(('G2','G3')))&(effects.control.isin(('base','random')))]
    harmful = (benefit.collision_lo>0)|(benefit.offroad_lo>0)|(benefit.safe_hi<0)
    if (benefit.score_lo<=0).any() or harmful.any():
        lines.append('本轮尚不足以支持直接启动正式 SuperMimic 训练。跨步方向的真实增益和安全代价尚未共同得到稳定支持，且边界可行性限制了方向比较。这里只验证任务尾值梯度，没有检验完整可微训练算法。')
    else:
        lines.append('跨步方向在这批快照的收益支持进一步验证，尚不能外推到不同训练种子或完整可微训练的安全性。')
    return lines


def publish(cross,world,tails,cost,coverage,effects):
    figures(world,effects)
    lines=(cross_section(cross)+world_section(world,cost)+gradient_section(coverage,effects,tails)+
           conclusions(world,tails,effects))
    atomic_write_text(ROOT/'reports/INTERVENTIONS.md','\n\n'.join(lines)+'\n')
