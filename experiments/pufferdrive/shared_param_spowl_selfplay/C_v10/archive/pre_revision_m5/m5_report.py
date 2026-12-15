"""Render M5 from the frozen fork outputs. No simulator or model calls."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from C_v7.figures_cv7 import THEME
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from common_sp import atomic_write_text,atomic_write_json

OUT=ROOT/'analysis/m5'
COVER=pd.read_csv(OUT/'coverage.csv').set_index('pool')
ROWS=pd.read_csv(OUT/'estimates.csv').set_index(['pool','model'])
PAIRS=pd.read_csv(OUT/'paired.csv').set_index(['pool','model','metric'])
NAMES={'natural':'自然','conflict':'冲突','effective':'可区分'}
MODELS=('P0','P1','P2','T93')
PHRASES=('P1-P0','P2-P1','P2-T93')
COLORS=['#5e6873','#21778b','#ba5408','#906697']


def comparison(pool,model,metric,scale=100,prec=2):
    r=PAIRS.loc[(pool,model,metric)]
    x,l,h=np.array([r.value,r.lo,r.hi])*scale
    return f'{x:+.{prec}f} [{l:+.{prec}f}, {h:+.{prec}f}]'


def figure():
    with plt.rc_context(THEME):
        fig,axes=plt.subplots(1,3,figsize=(12,3.8))
        for ax,pool in zip(axes[:2],('natural','conflict')):
            points=pd.read_csv(OUT/'calibration.csv')
            ax.plot([0,1],[0,1],'--',color='#9aabb4',lw=1)
            for key,color in zip(MODELS,COLORS):
                tab=points[(points.pool==pool)&(points.model==key)&(points.actions>0)]
                ax.plot(tab.predicted,tab.observed,'-',lw=.9,color=color,alpha=.86)
                ax.scatter(tab.predicted,tab.observed,s=10+1.35*np.sqrt(tab.snapshot_mass),
                           edgecolor='white',linewidth=.45,label=key,color=color)
            ax.set(xlim=[-.04,1.04],ylim=[-.04,1.04],xlabel='预测事故概率',title=NAMES[pool]+'决策帧')
            if pool=='natural': ax.set_ylabel('实际事故率')
            ax.xaxis.set_major_formatter(PercentFormatter(1,0))
        ax=axes[2]
        for k,color in zip(MODELS,COLORS):
            for group,fmt,dx in [('natural','o',-.10),('conflict','^',.10)]:
                x=MODELS.index(k)+dx
                r=PAIRS.loc[(group,k,'pair_rank')]
                ax.errorbar(x,r.value,yerr=[[r.value-r.lo],[r.hi-r.value]],fmt=fmt,color=color,
                            markersize=5,capsize=3,lw=1.1)
        ax.set(xticks=list(range(4)),xticklabels=MODELS,xlim=[-.45,3.45],ylim=[0,1],title='非平局排序一致率',xlabel='圆形为自然，三角为冲突')
        ax.axhline(.5,lw=.9,ls='--',color='#8796a7')
        for ax in axes:
            ax.yaxis.set_major_formatter(PercentFormatter(1,0))
            ax.grid(axis='y',color='#eceff2')
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,columnspacing=1.6)
        fig.tight_layout(rect=(0,0,1,.88))
        for ext in ['png','pdf']: fig.savefig(ROOT/f'figures/11_m5.{ext}',dpi=185,bbox_inches='tight')
        plt.close(fig)


def table(header,rows):
    return '\n'.join(['|'+header+'|','|---|'+'---:|'*header.count('|')]+['|'+'|'.join(map(str,row))+'|' for row in rows])


def report():
    fit=json.loads((OUT/'fit.json').read_text())
    train,held=fit['train'],fit['holdout']
    counts=pd.read_csv(OUT/'training_coverage.csv')
    samples=pd.read_csv(OUT/'selected.csv')
    by_model=samples.pivot(index='snapshot',columns='model',values=['choice','drop_incident','extra_timeout','safe_net','cost_reduction'])
    delta=by_model.xs('P2',level=1,axis=1)-by_model.xs('P1',level=1,axis=1)
    changes={name:int(v.ne(0).sum()) for name,v in delta.items()}
    stat=float((OUT/'stats_seconds.txt').read_text())
    sim_time=sum(v[k] for v in (train,held) for k in ('seconds','branches_s'))
    total=sim_time+fit['fit_phase_seconds']+stat
    meta=dict(sim_seconds=sim_time,fit_phase_seconds=fit['fit_phase_seconds'],stats_seconds=stat,measured_seconds=total,
              offline_updates=fit['P1']['updates']+fit['P2']['updates'],actual_target_steps=train['branch_agent_steps']+held['branch_agent_steps'],
              p2_p1_changed=changes,unique_forks=train['unique_actions']+held['unique_actions'])
    atomic_write_json(OUT/'summary.json',meta)
    out=[f"""## M5　反事实安全监督能否改善首动作选择

**普通反事实监督改善了自然样本上的动作排序，额外的风险差损失未带来可确认的驾驶收益。** P1 相对 P0 的自然组排序一致率提高 {comparison('natural','P1-P0','pair_rank')} 个百分点，净无事故到达多 4 次，增幅 {comparison('natural','P1-P0','safe_net')} 个百分点。P2 相对 P1 改变 {changes['choice']} 个快照的选中动作，事故标签翻转 {changes['drop_incident']} 次，无事故到达标签翻转 {changes['safe_net']} 次，累计成本变化 {changes['cost_reduction']} 次。当前留出数据缺乏额外收益证据，不能据此认定等效。

### 统一快照与监督

仅使用历史 V9-D@250K 冻结策略、编码器和世界模型。先从 WOMD 训练池随机划分两组各 768 张场景，排除固定验证及两套复评。实际抽中快照的拟合及留出场景各 {train['maps']} 和 {held['maps']} 张，交集为零。隔离限于本次离线拟合，历史策略可能已接触这些地图。

默认偏好下，首生首次事故前的真实决策帧均可入样。各组先均匀抽 2,048 个自然帧，再不重复抽 1,024 个冲突帧。冲突条件只看当前可见邻车，假设保持速度，中心最近时刻在未来 2 秒内且中心距离小于 4 m。该分层反映潜在接近，不等于必然事故。自然样本按决策帧抽取，同一车辆可能贡献多个快照，不能外推为全车起点事故率。

每个原生快照固定其他车辆及随机状态，仅替换焦点车首动作，随后全车沿共同策略响应到该车首生结束。归一化控制空间中保留原动作、纵向和转向各 ±0.10、两条可行等幅随机方向。轴向动作越界时裁剪，并为缩短后的非零幅度匹配随机方向，去除重复。累计成本为从干预时刻按 0.997 折扣的实际事故帧数。事故同帧到达计入事故，事故后继续累计。

P0 是原始安全头。P1 和 P2 都从 P0 的独立副本开始，用相同的空 Adam 状态、3×10⁻⁴ 学习率、32 快照批次、样本次序和随机流，各拟合 1,024 次。普通监督为五头事故 BCE 加有事故动作的条件成本 Two-hot 交叉熵。P2 仅增加系数 1 的动作对风险差平方误差，P 取成员均值。均先在快照内按有效动作或动作对平均，再按快照平均。拟合共 {train['unique_actions']:,} 条候选分支，{counts.distinguishable.sum():,}/{counts.snapshots.sum():,} 个快照提供非平局风险监督，其余快照的风险差目标为零。T93 读原 93 类任务头碰撞及出界两类概率之和，不将无事故超时计为事故。

### 留出状况与候选比较

同一场景的所有快照及候选整体配对重抽 20,000 次。概率指标和风险差误差按快照等权。ECE 用十个等宽区间，AUPRC 用按不同预测阈值累计的平均精度。排序分母为真实非平局动作对，预测平局记半分。选优取最低风险，预测并列时优先候选表前项，所有真实平局均保留。"""]
    out.append(table('样本|场景|快照|去重候选|可区分快照|非平局对/全部对|平局率|可避免/可新增事故的快照',[
            [NAMES[p],int(r.scenes),int(r.n),int(r.actions),f'{int(r.distinguishable)} ({r.coverage:.2%})',
             f'{int(r.non_tied_pairs)}/{int(r.valid_pairs)}',f'{r.ties:.2%}',f'{int(r.possible_prevent)}/{int(r.possible_added)}']
            for p,r in COVER.loc[list(NAMES)].iterrows()]))
    out.append('可区分行仅合并两类中真正出现过事故和无事故两种结局的快照，属于按事后结果选出的解释子集。下表避免、新增、安全到达净增和新增无事故超时都相对原 Actor，单位为快照次。相对随机按该模型选中的首动作位移匹配，未改动作时对照也保持原动作。该候选池包括随机方向，结果衡量池内选优。')
    out.append(table('样本|模型|Brier|ECE|AUPRC|风险差 MSE|排序 %|避免/新增|净安全到达|新增无事故超时|对随机降事故 pp',[
            [NAMES[p],m,f'{r.brier:.5f}',f'{r.ece:.4f}',f'{r.auprc:.4f}',f'{r.pair_mse:.6f}',f'{r.pair_rank*100:.2f}',
             f'{int(r.count_avoided)}/{int(r.count_added)}',f'{int(r.count_safe_net):+d}',f'{int(r.count_extra_timeout):+d}',
             comparison(p,m,'matched_drop_incident',100,3)]
            for (p,m),r in ROWS.iterrows() if p in NAMES]))
    out.append('以下各列为左减右，方括号为配对 95% 区间。排序和净安全到达列以百分点计。冲突组有一次重抽没有可排序动作对，排序区间用其余 19,999 次计算。')
    out.append(table('样本|对照|Brier 差 ×10³|排序差 pp|净安全到达差 pp|对随机降事故差 pp',[
            [NAMES[p],m,comparison(p,m,'brier',1000,3),comparison(p,m,'pair_rank'),
             comparison(p,m,'safe_net',100,3),comparison(p,m,'matched_drop_incident',100,3)]
            for p in NAMES for m in PHRASES]))
    out.append(f"""合并的 34 个可区分快照上，P2−P1 风险差 MSE 为 {comparison('effective','P2-P1','pair_mse',1,6)}，但排序变化为 {comparison('effective','P2-P1','pair_rank')} 个百分点。P2 相对 T93 在自然样本中能选出更多无事故到达动作，冲突样本中缺少同方向证据。P2 相对等幅随机在两个总体中的降事故区间均跨零。结论限于单一策略、幅度和候选池。

![M5 反事实条件下的概率校准与非平局排序](figures/11_m5.png)

左侧两图按概率分箱，点大小反映样本权重。右图为场景聚类区间，候选对数量不代表独立样本量。

### 按初始距离和高成本尾部核对

P 比较实际是否发生事故，M 只在有事故候选上比较条件累计成本，Q 为五个成员各自 P×M 的平均。每个格子依次为实测、P0、P1、P2。尾部按真实折扣成本 ≥10 筛选，反映极端样本上的误差，不能当作先验概率校准。""")
    scores=pd.read_csv(OUT/'strata.csv')
    tab=[]
    for pool in ('natural','conflict'):
        for band,cut,title in [('short_mid','all','<100 m'),('long','all','≥100 m'),('all','G>=10','高成本')]:
            r=scores[(scores.pool==pool)&(scores.band==band)&(scores.cost_slice==cut)].set_index('model')
            def val(k):
                vals=[r.loc['P0',k+'_true']]+[r.loc[m,k+'_pred'] for m in MODELS[:3]]
                return '/'.join(f'{s:.1%}' if k=='P' else f'{s:.3f}' for s in vals)
            tab.append([NAMES[pool],title,int(r.loc['P0','actions']),val('P'),val('M'),val('Q')])
    out.append(table('样本|分层|候选数|P|M|Q',tab))
    out.append(f"""自然长途候选的实际 Q 为 0.234，P0 估计 0.162，P2 估计 0.108，长途低估仍在。自然组高成本候选的 Q 从 P0 的 1.39 提高到 P2 的 4.10，距离实测 16.55 仍远。仅凭均值或非平局排序改善，还不足以将该监督纳入正式在线优化。

两套数据共 {meta['unique_forks']:,} 个去重首动作、{meta['actual_target_steps']:,} 次焦点车续跑转移。采样与分支核心计算 {sim_time:.1f} 秒，P1/P2 离线拟合 {fit['P1']['seconds']:.2f}/{fit['P2']['seconds']:.2f} 秒，拟合进程峰值 Torch 分配 {fit['peak_bytes']/2**20:.1f} MiB。计时不含进程启动及全部落盘开销。未修改正式模型。详见 [场景清单](analysis/m5/scenes.json)、[分箱](analysis/m5/calibration.csv)、[分层](analysis/m5/strata.csv)和[全部配对区间](analysis/m5/paired.csv)。""")
    atomic_write_text(ROOT/'reports/m5.md','\n\n'.join(out)+'\n')


if __name__=='__main__':
    figure()
    report()
