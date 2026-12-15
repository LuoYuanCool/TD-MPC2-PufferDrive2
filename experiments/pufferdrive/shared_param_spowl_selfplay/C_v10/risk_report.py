"""Render frozen first-action gradients. All contrasts are relative to same-run controls."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from C_v7.figures_cv7 import THEME, GRID
from C_v9.intervention_report import table,ci,take
from common_sp import atomic_write_text

OUT=ROOT/'analysis/risk'
SPEC=json.loads((ROOT/'configs/risk.json').read_text())
MODELS=list(SPEC['models'])
SHORT=['公共250K','R275K','R300K','G300K']
NAMES=dict(zip(MODELS,SHORT))
SCOPES={'natural':'自然起点','natural_short_mid':'中短途起点','natural_long':'长途起点',
        'clean_frame':'自然决策帧','enriched':'事故前','enriched_short_mid':'中短途事故前','enriched_long':'长途事故前'}
PATHS={'common':'统一','own':'自身'}
COLORS={'P':'#0a6c86','Q':'#cc5f22','T93':'#6b628e'}


def draw(feas):
    with plt.rc_context(THEME):
        fig,axes=plt.subplots(2,2,figsize=(11.4,5.9),sharex=True)
        for i,scope in enumerate(['natural','enriched']):
            for j,protocol in enumerate(PATHS):
                ax=axes[i,j]
                ax.set_title(f'{PATHS[protocol]}续跑 · {SCOPES[scope]}',loc='left',fontsize=12)
                ax.grid(axis='y',color=GRID,lw=.7)
                ax.axhline(0,color='#8f9ca6',lw=.85)
                for k,head in enumerate(COLORS):
                    x=np.arange(4)+.19*(k-1)
                    for pos,model in enumerate(MODELS):
                        r=take(feas,protocol=protocol,scope=scope,ref='random',model=model,head=head)
                        y=100*r.incident
                        ax.vlines(x[pos],100*r.incident_lo,100*r.incident_hi,color=COLORS[head],lw=1.5)
                        ax.scatter(x[pos],y,color=COLORS[head],s=25,label=head if pos==0 else None)
                if j==0:
                    ax.set_ylabel('事故率降幅（百分点）',fontsize=10)
                ax.set_xticks(range(4),SHORT)
                ax.set_xlim(-.48,3.48)
        h,l=axes[0,0].get_legend_handles_labels()
        fig.legend(h,l,ncol=3,loc='upper center',frameon=False)
        fig.text(.05,.008,'相对两次等幅随机扰动均值，仅纳入对应方向可执行的快照。误差线为按场景聚类的 95% 区间。',fontsize=10)
        fig.tight_layout(rect=(0,.04,1,.92))
        for ext in ['png','pdf']:
            fig.savefig(ROOT/'figures'/('11_risk.'+ext),dpi=180,bbox_inches='tight')
        plt.close(fig)


def main():
    (ROOT/'figures').mkdir(exist_ok=True)
    (ROOT/'reports').mkdir(exist_ok=True)
    summary=json.loads((OUT/'summary.json').read_text())
    eff,feas,pairs,grad=[pd.read_csv(OUT/(k+'.csv')) for k in ('effects','feasible','paired','gradients')]
    draw(feas)
    controls=pd.read_csv(OUT/'controls.csv')
    decomp=pd.read_csv(OUT/'coverage_attribution.csv')
    def effect(path,model,scope='natural',head='P'):
        return take(eff,protocol=path,scope=scope,model=model,head=head)
    def pair(comp,path='common',scope='natural',matched=False,reference='actor'):
        return take(pairs,protocol=path,scope=scope,comparison=comp,head='P',paired_feasible=matched,comparison_base=reference)
    def random(model,path='common',scope='natural'):
        return take(feas,protocol=path,scope=scope,model=model,head='P',ref='random')
    def signed(n):
        return f'{int(n):+d}'
    def title(comp):
        return '−'.join(NAMES[k] for k in comp.split('-'))
    lines=['## M5　降低预测事故概率能否减少真实事故','',
      '冻结公共 250K、R 275K、R 300K 和 G 300K。P 为五个事故概率的均值，主检验使用进入 V9-D 策略优化的 P 下降方向。Q 为五个成员的概率与条件成本各自相乘再平均。T93 为任务头首次碰撞与首次出界概率之和。三者均对归一化首动作求导。只改变一辆车的首动作，不更新网络。','',
      '沿用 C_v9 的 2,527 个原生快照，均为动作前未发生事故的有效首生状态，包含 1,802 个自然起点、256 个自然决策帧和 484 个事故前快照。分层存在重叠。事故前距首次事故还有 1、2、10、20 或 30 步，含事故当步。以参考策略未来结局筛出的富集样本只作机制解释。长途按初始距离 ≥100 m 划分。','',
      '统一口径固定 V8-A 300K 的全车首动作与确定性续跑，仅风险梯度来自待比较模型。自身口径保留相同初始快照，改用待测模型的全车动作和后续策略。后者同时受动作锚点、对车响应和梯度影响。原动作与干预在相同执行路径配对。对每个方向沿负梯度移动 L2=0.10，越界或梯度范数 ≤10⁻¹² 时保留原动作。随机对照为两次相同可行幅度的均值。','',
      '### 与回放原动作比较','',
      '事故率降幅和累计降本为原动作减干预，后者以 0.997 折扣至首生结束。无事故到达、无事故超时、速度和推进量为干预减原动作。推进量按快照时余距减末帧余距计算。方向表用全部自然起点作分母，包含未移动的动作。最后一列在可行子集与等幅随机比较。区间为同一场景全部车辆、决策帧、模型和动作共同重抽 20,000 次的 95% 区间。']
    lines+=['','原动作和等幅随机均在回放路径下执行。下表随机行按两条可行方向等权，覆盖全部起点，数量可为半辆。统一续跑的两行在四个模型间共用。']
    records=[]
    for path in PATHS:
        for model in (MODELS if path=='own' else MODELS[:1]):
            for action,label in [('actor','原动作'),('random','等幅随机')]:
                r=take(controls,protocol=path,model=model,scope='natural',arm=action)
                records.append([PATHS[path],NAMES[model] if path=='own' else 'V8-A',label,
                    f'{r.incident*r.n:g}',f'{r.safe*r.n:g}',f'{r.nohit_timeout*r.n:g}',f'{r.cost:.5f}',
                    f'{r.speed:.3f}',f'{r.progress_m:.3f}',f'{r.progress_mps:.3f}'])
    table(lines,['续跑','模型','动作','事故','安全到达','无事故超时','平均成本','车速 m/s','推进 m','推进 m/s'],records)
    records=[]
    for path in PATHS:
        for name in MODELS:
            for head in COLORS:
                r=effect(path,name,head=head)
                f=take(feas,protocol=path,model=name,head=head,scope='natural',ref='random')
                records.append([PATHS[path],NAMES[name],head,int(r.enabled),f'{int(r.avoid)}/{int(r.added)}',signed(r.net_safe),signed(r.extra_timeout),
                                f'{r.cost:+.5f}',f'{r.speed:+.4f}',f'{r.progress_m:+.4f}',ci(f,'incident',100,3)])
    table(lines,['续跑','模型','方向','可行 /1802','避免/新增事故','安全到达净增','无事故超时净增','累计降本','Δ车速 m/s','Δ推进 m','对随机降事故 pp'],records)
    lines+=['### P 方向的同快照变化','',
      '比较每组相对自己回放原动作的净收益，再做左减右。全样本含受边界限制的动作。共同可行列仅使用两组均能精确移动 0.10 的快照，控制可执行覆盖差异。事故前按快照计数，同车可能有多个时刻。']
    records=[]
    for path in PATHS:
        for scope in ('natural','enriched'):
            for comp in SPEC['paired']:
                r=pair(comp,path,scope)
                c=pair(comp,path,scope,True)
                records.append([PATHS[path],SCOPES[scope],title(comp),ci(r,'incident',100,3),ci(r,'cost',1,4),
                    ci(r,'safe',100,3),int(c.n),ci(c,'incident',100,3)])
    table(lines,['续跑','样本','比较','降事故差 pp','降本差','净安全到达差 pp','共同可行','共同可行降事故差 pp'],records)
    lines+=['![三种可行下降方向相对随机的真实事故率变化](figures/11_risk.png)','','### P 方向的分层表现','']
    lines+=['每格依次为可执行数、实际避免/新增事故数、无事故到达净增和无事故超时净增。数字均为快照次数。分层由干预前的车辆初始距离及参考策略轨迹决定。']
    records=[]
    for path in PATHS:
        for scope in SCOPES:
            if scope=='natural':
                continue
            results=[]
            for model in MODELS:
                r=effect(path,model,scope)
                results.append(f'{int(r.enabled)} · {int(r.avoid)}/{int(r.added)} · {signed(r.net_safe)} · {signed(r.extra_timeout)}')
            records.append([PATHS[path],SCOPES[scope],int(r.n),*results])
    table(lines,['续跑','样本','分母',*SHORT],records)
    lines+=['### 如何解释方向有效性','']
    extra=[]
    for comp in SPEC['paired']:
        factors=[take(decomp,comparison=comp,scope='natural',coverage=k) for k in ['joint','left_only','right_only']]
        total=sum(int(r.net_avoid) for r in factors)
        extra.append([title(comp),signed(total),*[f'{signed(r.net_avoid)}/{int(r.available)}' for r in factors]])
    lines+=['统一自然起点的 P 方向净避免事故数之差可以按能否移动拆开。后三列为对总差的贡献和对应车辆数。两边都无法执行时都沿用原动作，贡献为零。该分解只描述方向与动作边界的共同影响。']
    table(lines,['比较','净避免差','双方可行','仅左可行','仅右可行'],extra)
    r1=effect('common','R300')
    r2=effect('own','R300')
    r3=effect('common','R300','enriched')
    lines += [f'R 300K 的 P 方向在统一起点净避免 {signed(r1.net_avoid)} 次事故，自身起点净避免 {signed(r2.net_avoid)} 次。统一事故前快照净避免 {signed(r3.net_avoid)} 次，累计降本 {ci(r3,"cost",1,5)}。同一次首动作干预的事故次数和事故持续帧成本可能向不同方向变化。','']
    mismatches=pd.read_csv(OUT/'own_discrepancy.csv',dtype={'scenario_id':str})
    counter=[]
    for name in MODELS:
        sub=mismatches[mismatches.model==name]
        replay=int(round(effect('own',name).anchor_safe*1802))
        direct=replay-int(sub.safe.sum())+int(sub.safe_success.sum())
        counter.append(f'{NAMES[name]} {direct}/{replay}（{int((sub.safe!=sub.safe_success).sum())} 辆翻转）')
    lines+=['统一参考下，R 275K 到 300K 的 P 方向在全部起点上多避免 4 次事故，其中 3 次来自只有一组能按规定幅度执行的车辆。G 相对 R 少避免 2 次的差额也都来自这类车辆。共同可行子集上的三个阶段对照均无法确定变化方向。自然起点上，四个模型 P 方向相对等幅随机的 95% 区间均包含零。当前未证实 G 改善了首次事故的局部规避能力，也无法用单次动作扰动解释整个训练阶段的驾驶变化。','']
    for path in PATHS:
        r=random('G300',path)
        p=effect(path,'G300')
        q=effect(path,'G300',head='Q')
        t=effect(path,'G300',head='T93')
        cos=[take(grad,protocol=path,scope='natural',model='G300',head=h).cos_P for h in ('Q','T93')]
        lines += [f'G 300K 在{PATHS[path]}续跑下 P 可执行率为 {100*p.fraction:.1f}%，可行子集相对随机降事故 {ci(r,"incident",100,3)} 个百分点。Q 和 T93 对 P 的梯度余弦均值为 {cos[0]:.3f} 和 {cos[1]:.3f}。三者按 P、Q、T93 排列，净避免事故分别为 {signed(p.net_avoid)}、{signed(q.net_avoid)}、{signed(t.net_avoid)}。','']
    lines += [f'历史 V8-A 全车无事故到达 {summary["natural_reference_safe"]}/1802，统一原动作复现 {summary["natural_replay_safe"]}/1802。与归档相比，{summary["natural_safe_diff"]} 辆无事故到达标签、{summary["natural_cost_diff"]} 辆成本（差值 >10⁻⁶）发生变化。四个模型的统一原动作及两条随机基线逐项一致。上述计算仅采用同路径配对。','',
       '自身原动作按正式评估/快照回放列出无事故到达数，分母各为 1,802。'+'、'.join(counter)+'。原生快照分批与正式评估路径不同，微小偏差的来源未单独识别。首动作干预结果只与同一程序中的原动作比较，不能替代正式驾驶成绩。见[逐车差异](analysis/risk/own_discrepancy.csv)。','',
       f'共执行 {summary["forks"]:,} 条首动作分支、{summary["world_steps"]:,} 个单场景仿真步和 {summary["agent_steps"]:,} 个受控车转移。四次进程内运行合计 {summary["last_invocation_seconds"]:.1f} 秒，含首动作三个梯度及读出 {summary["grad_seconds"]:.2f} 秒，统计 {summary["stats_seconds"]:.1f} 秒，峰值 Torch 分配 {summary["peak_MiB"]:.1f} MiB，无训练更新。分层、覆盖、方向、成本、推进速度与配对区间见 [全样本](analysis/risk/effects.csv)、[可行子集](analysis/risk/feasible.csv)、[组间差](analysis/risk/paired.csv)、[梯度](analysis/risk/gradients.csv)。','']
    atomic_write_text(ROOT/'reports/risk.md','\n'.join(lines))


if __name__=='__main__':
    main()
