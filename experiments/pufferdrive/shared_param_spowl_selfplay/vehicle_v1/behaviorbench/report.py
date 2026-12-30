"""Produce Chinese server-side report and the two Table 1 comparisons from a completed run."""
from aggregate import A,B,U,V,NAMES,LABEL,TT,PAPER,sha,table_line,js,csvread,rounded
import numpy as np, math, os, json, subprocess, statistics
from pathlib import Path
d=A/'results/official/pilot29'
def plot(cells):
    os.environ['MPLCONFIGDIR']=str(A/'cache/mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.colors as mc
    import matplotlib.patches as mp
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.unicode_minus':False})
    fig=plt.figure(figsize=(14,7.35),facecolor='#FAFBFC')
    fig.text(.042,.918,'Pilot29  /  Behavior Benchmark',weight='bold',fontsize=22,color='#14273A')
    fig.text(.043,.864,'Score out of 100     ·     1,000 scenario–ego pairs per cell     ·     Higher is better',fontsize=12,color='#526575')
    cmap=mc.LinearSegmentedColormap.from_list('bench',['#f4f8fb','#cde5ef','#73bbcd','#0c7788','#103959'])
    for k,sp in enumerate(NAMES):
        y=.548-.35*k
        ax=fig.add_axes([.150,y,.804,.198])
        m=np.array([cells[sp],PAPER[sp]['PPO'],PAPER[sp]['PDM+PPO']])
        xx=np.column_stack((m,m.mean(1)))
        ax.imshow(xx,cmap=cmap,vmin=0,vmax=100,aspect='auto',interpolation='nearest')
        fig.text(.043,y+.24,NAMES[sp],fontsize=13,weight='bold',color='#14273A')
        ax.xaxis.tick_top()
        ax.tick_params(axis='both',length=0,labelsize=10.5,pad=8,colors='#334c60')
        ax.set_xticks(range(9),[*LABEL,'Mean'])
        ax.set_yticks(range(3),['Pilot29 130k','PPO *','PDM+PPO *'])
        for side in ax.spines.values():side.set_visible(False)
        for j in range(8):ax.axvline(j+.5,lw=3.6 if j==7 else 1.5,c='white')
        for i in [0,1]:ax.axhline(i+.5,lw=1.5,c='white')
        ax.get_yticklabels()[0].set_weight('bold')
        ax.get_xticklabels()[-1].set_weight('bold')
        for (r,c),v in np.ndenumerate(xx):
            ax.text(c,r,rounded(v),ha='center',va='center',color='white' if v>=58 else '#102A40',
                    fontsize=11.5,weight='bold' if r==0 or c==8 else 'normal')
    fig.text(.043,.105,'* Published means over three training seeds in Table 1, arXiv 2605.10034v2. Pilot29 uses one frozen checkpoint.',fontsize=10.5,color='#41586B')
    fig.text(.043,.066,'The Mean column is the unweighted average across traffic models, added here for comparison.',fontsize=10.5,color='#41586B')
    fig.savefig(d/'scores.png',dpi=175,facecolor=fig.get_facecolor());plt.close(fig)
def main():
    r=js(d/'summary.json')
    assert r['suite']=='official' and r['overall']['n']==16000 and r['verified']['pairs']==2000
    assert r['episode_sha256']==sha(d/'episodes.csv') and r['summary_sha256']==sha(d/'summary.csv')
    cells=r['scores']
    assert set(cells)==set(NAMES) and all(len(v)==8 for v in cells.values())
    scores=r['split_average']
    plot(cells)
    report=['# Pilot29 130k 在 Behavior Benchmark 上的表现','',
        f"Interactive1k 平均 **{scores['pufferinter']['score']:.2f}** 分，Random1k 平均 **{scores['pufferrandom']['score']:.2f}** 分。两组共 16,000 个回合，等权均值为 **{r['overall']['score']:.2f}/100**。论文以各测试组和周车模型的分项为准，均值是本报告补充的比较指标。",'',
        '![各组实测与论文结果](scores.png)','',
        '## 评测成绩','',
        '每个分项均覆盖完整的 1,000 个场景与主车组合，失败计零。表中 Pilot29 来自一次冻结权重的评测，另两行取论文表 1 中三个训练种子的均值。分差先计算再四舍五入，只用于描述这一检查点，不能据此推断统计显著性。','']
    for sp,title in NAMES.items():
        m=statistics.fmean(cells[sp]);assert abs(m-scores[sp]['score'])<1e-7
        delta=[m-statistics.fmean(PAPER[sp][x]) for x in ('PPO','PDM+PPO')]
        report+=[f'### {title}','','| 规划器 | '+' | '.join(LABEL)+' | 八项均值 |','|---|'+'---:|'*9,table_line('Pilot29 130k',cells[sp])]
        for k,v in PAPER[sp].items():report.append(table_line(k+'（论文）',v))
        report+=['',f'Pilot29 与论文 PPO、PDM+PPO 的八项均值之差分别为 {delta[0]:+.2f} 分和 {delta[1]:+.2f} 分。','']
    wins=sum(v>PAPER[k]['PPO'][i] for k in NAMES for i,v in enumerate(cells[k]))
    expert=next(row for row in csvread(d/'summary.csv') if row['split']=='Interactive1k' and row['traffic']=='Expert')
    report+=['## 周车类型的影响','',
        f"Pilot29 在 16 项中有 {wins} 项高于论文 PPO 的均值。对激进型、普通型和混合型周车，两组都高于该基线。对 IDM、PPO、SMART 和专家回放，两组都低于该基线。",'',
        f"高交互场景中，专家回放一项得分最低，为 {float(expert['score']):.2f} 分。该项到达率 {float(expert['goal_pct']):.1f}%，碰撞率 {float(expert['collision_pct']):.1f}%，主责碰撞率 {float(expert['at_fault_pct']):.1f}%。这类周车沿原始轨迹行驶，不会响应主车的动作。可以优先回看这一项的碰撞记录，检查主车在交汇处选择通过或让行的时机。",'']
    report+=['## 影响得分的因素','',
        '每场得分等于到达目标、没有主责碰撞且没有驶离道路三个条件同时成立时的行为质量分，否则为零。行为质量分由舒适度、车道方向对齐和居中三项按 20、50、30 的权重相加。事件发生率按回合统计，可能重叠。','',
        '| 测试组 | 到达率 | 碰撞率 | 主责碰撞率 | 驶离道路率 | 三项条件均满足 | 满足条件时平均分 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    keys=['goal_pct','collision_pct','at_fault_pct','offroad_pct','pass_gate_pct']
    for sp,k in NAMES.items():
        q=scores[sp]
        report.append('| '+k+' | '+' | '.join(f'{q[a]:.2f}%' for a in keys)+f" | {q['passed_score']:.2f} |")
    report+=['','下表将距满分的差额分解为四项。未满足三个条件的回合记在第一项，仅在满足条件的回合中计算后三项的扣分。各列按所有回合平均，单位为分。','',
        '| 测试组 | 未满足三个条件 | 舒适度 | 方向对齐 | 居中 |','|---|---:|---:|---:|---:|']
    for sp,k in NAMES.items():
        q=scores[sp];p=q['pass_gate_pct']
        loss=[100-p]+[p*w*(1-q['passed_'+key]) for w,key in zip((.2,.5,.3),('comfort','alignment','centering'))]
        assert abs(sum(loss)+q['score']-100)<1e-7
        report.append('| '+k+' | '+' | '.join(f'{v:.2f}' for v in loss)+' |')
    report+=['','## 模型与数据核查','',
        '- 按项目的同一套 768 张开发地图、4,861 辆有效车的全车安全到达数，比较 200 个可配对检查点。Pilot29 130k 的原始 Actor 排名第一，安全到达 4,517 次。仅测主车的旧记录不纳入排序。选型没有使用本次测试分数。',
        '- 使用训练好的状态编码器和策略头，输入含物理运动量、剩余时间和初始参考速度。采用 tanh 变换后的动作均值，单车逐步推理。保持原训练参数和评测时的默认偏好，不启用在线规划或再训练。',
        '- 沿用上游 classic 动力学、0.1 秒步长、2 米目标半径和终止条件。周车由官方交通控制器接管。邻车遵循新环境的距离排序，超过 31 辆时，入选集合可能与旧仿真器不同。',
        f"- WOMD 1.3.1 验证集来自 Waymo 官方存储桶。共 150 个分片，检查了云端对象校验值和 TFRecord 两级 CRC。按 ScenarioMax 规则排序并从原始数据补入车道连接。两个清单共 {r['verified']['distinct_maps']:,} 张不同原图，逐项复核指定主车和公开的交互分数。",
        '- 与官方默认流程逐字段对照了 32 个正式回合。除耗时外，结果一致。详见 [原始流程复核记录](parity.json)。',
        '- 通过 scenario_id 对比项目清单。表中统计重叠的不同原图数。10,000 张项目源图包含开发集，5,428 张是 Pilot29 的闭环校正候选地图。','','| 测试组 | 不同原图 | 与项目源图重叠 | 与校正池重叠 | 与选模开发集重叠 |','|---|---:|---:|---:|---:|']
    for sp,k in NAMES.items():
        q=r['source_membership'][sp]
        report.append('| '+k+' | '+' | '.join(str(q[key]) for key in ('unique_scenarios','train_shared_scenarios','conditioning_shared_scenarios','dev_shared_scenarios'))+' |')
    report+=['','## 复核材料','',
        '- [16 项分数、分项指标和均值差](summary.csv) · [逐回合分数](episodes.csv) · [完整统计](summary.json) · [独立复核和文件校验值](audit.json)',
        f"- 原始检查点 SHA-256 为 `{r['checkpoint']['checkpoint_sha256']}`",
        f"- Behavior Benchmark 代码提交为 `{r['benchmark_commit']}`",
        '- [论文 v2 的公式 1 和表 1](https://arxiv.org/pdf/2605.10034v2) · [官方复现说明](https://github.com/boschresearch/behavior-bench/blob/main-behavior-bench/BENCHMARK.md)','']
    assert js(d/'parity.json')['identical']==32
    (d/'REPORT.md').write_text('\n'.join(report),encoding='utf-8')
    print('report',d/'REPORT.md')
if __name__=='__main__':main()
