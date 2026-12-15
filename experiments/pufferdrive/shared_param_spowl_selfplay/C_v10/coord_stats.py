"""Read only completed updates. No gradients, simulation or model selection here."""
import json
from time import monotonic
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from driving_report import THEME, COLORS, figsave, table, ROOT
OUT=ROOT/'analysis'
def read(file):
    return json.loads((ROOT/file).read_text())
def rows(file):
    return pd.json_normalize([json.loads(x) for x in (ROOT/file).read_text().splitlines()])
def save(df,file):
    df.to_csv(OUT/(file+'.csv'),index=False)
    return df
def windows(df):
    return [('250–275',df[df.step<=275000]),('275–300',df[df.step>275000]),('250–300',df)]
def phase1(groups,md):
    allm=[]
    for g in groups:
        f=rows(g+'/logs/m1.jsonl')
        assert np.array_equal(f.step,np.arange(252000,300001,2000))
        f['group']=g
        f['k']=((f.step+4999)//5000)*5
        f['conflict']=(f.cos_SL<0).astype(float)
        f['strength']=(-f.cos_SL).clip(lower=0)
        f['weight_S']=1-f.weight_L
        f['fraction_S']=1-f.fraction_L
        allm.append(f)
    m=save(pd.concat(allm,ignore_index=True),'m1_train')
    q=m.groupby(['group','k'],sort=False).mean(numeric_only=True).reset_index()
    q=q.rename(columns={'step':'mean_sample_step'})
    for i,r in q.iterrows():
        d=read(f'{r.group}/evaluations/{int(r.k)}000/default_actor.json')
        for key,band in [('all','all_agents'),('L','long'),('S','short_mid')]:
            for field in ['n_safe_success','n_incident','average_speed','timeout_rate']:
                q.loc[i,key+'_'+field]=d[band][field]
        q.loc[i,'nodes']=len(m[(m.k==r.k)&(m.group==r.group)])
    save(q,'m1_time_alignment')
    r=m[m.group=='R']
    perm=rows('R/logs/random.jsonl')
    assert len(perm)==500 and perm.groupby('step').size().eq(20).all()
    cond=[]
    for a,b in ['SL','LS','SS','LL']:
        pair=a+b
        cond.append(pd.DataFrame(dict(step=r.step,source=pair,cs=r['g_C'+a],tl=r['g_T'+b],
            weight_C=r['weight_'+a],weight_T=r['weight_'+b],cos=r['cos_'+pair],I=r['I_'+pair])))
    per=perm.rename(columns={'cos_SL':'cos','I_SL':'I','weight_L':'weight_T'}).copy()
    per['source']='随机'
    per['weight_C']=1-per.weight_T
    y=pd.concat([*cond,per],ignore_index=True)
    y['strength']=(-y.cos).clip(lower=0)
    y['conflict']=y.cos.lt(0).astype(float)
    xy=save(y.drop(columns='draw').groupby(['step','source'],sort=False).mean().reset_index(),'m1_matched')
    diff=xy[xy.source=='SL'].set_index('step').drop(columns='source')-xy[xy.source=='随机'].set_index('step').drop(columns='source')
    save(diff.reset_index(),'m1_distance_minus_random')
    p=save(pd.concat([d.groupby('source',sort=False).mean(numeric_only=True).reset_index().assign(phase=name)
                      for name,d in windows(xy)],ignore_index=True),'m1_phase')
    amps=save(pd.concat([d.groupby('group',sort=False).mean(numeric_only=True).reset_index().assign(phase=name)
                      for name,d in windows(m)],ignore_index=True),'m1_phase_groups')
    md.extend(['## M1　共享 Actor 的真实训练梯度',
       'S、L 按首生初始距离 <100 m、≥100 m 划分。每个窗口的四个 Actor 状态共用该分组。所有分项取自同一前向、同一动作、同一参数向量，分子分组而保留完整批次分母。任务项包含事故前掩码、起点权重、任务得分、RunningScale 和时间权重。安全项为有效状态上的 clean × P / b，未乘 λ。符号 SL 表示中短途安全对长途任务，LS 为反向，SS、LL 为组内。I 为沿任务梯度单位方向的负投影长度，c 为负余弦的正部。',
       '每组每 2K 记录一次，共 25 个时点。R 在每个时点内对全池和近期各 128 个窗口分别随机置换 20 次，先在时点内平均。下表是训练过程的描述统计，500 次置换没有充当 500 个独立试验。权重为该组占全批有效状态的比例。',
       table('更新区间 K|方向|cos|冲突率|平均 c|平均 I|安全范数|任务范数|安全组权重|任务组权重',
             [(s.phase,s.source,f'{s.cos:+.3f}',f'{s.conflict:.1%}',f'{s.strength:.3f}',f'{s.I:.5f}',f'{s.cs:.5f}',f'{s.tl:.5f}',f'{s.weight_C:.1%}',f'{s.weight_T:.1%}') for s in p.itertuples()]),
       f'真实 SL 减同节点随机对照，平均冲突率差 {100*diff.conflict.mean():+.2f} 个百分点，c 差 {diff.strength.mean():+.4f}，I 差 {diff.I.mean():+.5f}。其中 {int((diff.I>0).sum())}/25 个时点 I 更大。I 同时取决于方向与安全贡献的大小。',
       '### R 的时间对齐',
       table('节点 K|诊断次数|cos SL|c|I|λ|全车安全|长途安全|中短途安全|长途事故|长途速度 m/s',
          [(int(j.k),int(j.nodes),f'{j.cos_SL:+.3f}',f'{j.strength:.3f}',f'{j.I_SL:.5f}',f'{j.lambda_eff:.4f}',int(j.all_n_safe_success),int(j.L_n_safe_success),int(j.S_n_safe_success),int(j.L_n_incident),f'{j.L_average_speed:.2f}') for j in q[q.group=='R'].itertuples()]),
       '在每个右闭的 5K 区间内平均 2 或 3 次梯度诊断，闭环结果取区间末精确权重。两种观测的采样间隔不同，先后关系不能独立识别训练因果。',
       '### 分支梯度的实际介入',
       table('组|全收益|任务|未加权安全|原方向显式项|与基础项合成前安全修正合量|cos SL|λ|熵|尺度|裁剪率|Adam 位移',
        [(j.group,*[f'{v:.5f}' for v in [j.g_R,j.g_T,j.g_C,j.g_explicit,j.g_effective]],f'{j.cos_SL:+.3f}',f'{j.lambda_eff:.4f}',f'{j.entropy:.3f}',f'{j.scale:.3f}',f'{j.clip:.2%}',f'{j.adam_step:.5f}') for j in amps[amps.phase=='250–300'].itertuples()]),
       f'表内原方向显式项已含分支的安全尺度、λ 和共同分母，修正合量还包括 G/W 的长途方向。A/C 只保留基础项的共同分母。梯度合成与直接求导最大逐参数绝对差 {m.err.max():.3g}。分支和时点详情含样本占比、clean 权重和时间权重，见 [时点表](analysis/m1_train.csv) 及 [5K 对齐表](analysis/m1_time_alignment.csv)。',
       '![安全与任务梯度](figures/05_gradients.png)','![分组对照](figures/06_alignment.png)'])
    if (OUT/'m1_fixed.csv').is_file():
        fixed=pd.read_csv(OUT/'m1_fixed.csv')
        md.extend(['### 固定观测复核',
          f'固定公共 250K 闭环的 4,096 个动作前无事故状态，含 {int(fixed.n_long.iloc[0])} 个长途状态。各模型用自己的编码器、确定性策略和价值网络重新计算，全体状态等权。200K 的安全乘子为零，给出潜在方向。归一化与采样动作和训练批次有差异，这一对照固定了输入分布，无法把全部剩余差异归给 Actor。',
          table('组|K|λ|中短途安全|长途安全|中短途任务|长途任务|cos SL|cos LS|cos SS|cos LL|I SL',
          [(j.group,j.step//1000,f'{j.lambda_eff:.4f}',*[f'{a:.5f}' for a in [j.g_CS,j.g_CL,j.g_TS,j.g_TL]],*[f'{a:+.3f}' for a in [j.cos_SL,j.cos_LS,j.cos_SS,j.cos_LL]],f'{j.I_SL:.5f}') for j in fixed.itertuples()])])
    fig,axes=plt.subplots(1,2,figsize=(10.1,3.7))
    for ax,col,title in zip(axes,('g_CS','g_TL'),('中短途安全梯度范数','长途任务梯度范数')):
        for g in groups:
            f=q[q.group==g]
            ax.plot(f.k,f[col],color=COLORS[g],lw=1.7,ls='--' if g=='W' else '-',label=g)
        ax.set(xlabel='更新数（千次）',ylabel=title)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=7,loc='upper center')
    fig.tight_layout(rect=(0,0,1,.90))
    figsave(fig,'05_gradients')
    fig,axes=plt.subplots(1,2,figsize=(10.6,3.8))
    for key,color in zip(['SL','随机','LS','SS','LL'],['#0868ab','#cb6a26','#529e8a','#9b639c','#5e646e']):
        f=xy[xy.source==key]
        a=f.groupby(((f.step+4999)//5000)*5)[['I','strength']].mean()
        for ax,col,title in zip(axes,['strength','I'],['冲突强度 c','负投影长度 I']):
            ax.plot(a.index,a[col],ls='--' if key=='随机' else '-',color=color,label=key)
            ax.set(xlabel='更新数（千次）',ylabel=title)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc='upper center')
    fig.tight_layout(rect=(0,0,1,.90))
    figsave(fig,'06_alignment')
def phase2(md):
    m=rows('R/logs/m2.jsonl')
    assert np.array_equal(m.step,np.arange(252000,300001,2000))
    m['gain_over_shrink']=m.gain-m.shrink_gain
    m['risk_shrink']=m['U3.CS']-m['U0.CS']
    m['cos_damage']=-m['cos']
    save(m,'m2_actual')
    obs=m.harm.to_numpy()
    stats=[]
    for key,name in [('cos','原始余弦'),('I','负向投影长度'),('cs','安全梯度范数'),('marginal','边际参数位移范数'),('pred','一阶损害')]:
        x=m[key].to_numpy()
        pred=x.copy()
        if key!='pred':
            for i in range(len(x)):
                mask=np.arange(len(x))!=i
                design=np.column_stack([np.ones_like(x),x])
                pred[i]=design[i]@np.linalg.lstsq(design[mask],obs[mask],rcond=None)[0]
        stats.append(dict(feature=key,label=name,pearson=m[key].corr(m.harm),spearman=m[key].rank().corr(m.harm.rank()),
            sign_measured=(np.sign(x)==np.sign(obs)).mean() if key=='pred' else np.nan,
            sign_rate=(np.sign(pred)==np.sign(obs)).mean(),mae=np.abs(pred-obs).mean(),rmse=np.sqrt(np.mean((pred-obs)**2))))
    scores=save(pd.DataFrame(stats),'m2_predictors')
    phases=[]
    for name,d in windows(m):
        for k,s in [('all',d),('conflict',d[d['cos']<0]),('nonconflict',d[d['cos']>=0])]:
            phases.append(dict(phase=name,kind=k,n=len(s),n_harm=(s.harm>0).sum(),harm=s.harm.mean(),gain=s.gain.mean(),
                   risk=s.risk.mean(),shrink_gain=s.shrink_gain.mean(),risk_shrink=s.risk_shrink.mean(),
                   marginal=s.marginal.mean(),gain_over_shrink=s.gain_over_shrink.mean(),n_beats_shrink=(s.gain_over_shrink>0).sum()))
    p=save(pd.DataFrame(phases),'m2_phase')
    variants=save(pd.DataFrame([dict(variant=v,**{c[3:]:m[c].mean() for c in m.columns if c.startswith(v+'.')}) for v in ('U0','U1','U2','U3')]),'m2_variants')
    md.extend(['## M2　相同 Adam 动量下的单步参数干预',
       '在 R 每次诊断的真实更新前，以同一前向和同一裁剪前梯度构造 U0 原始、U1 移除中短途显式安全项、U2 投影、U3 等幅缩小。U0 是实际更新，其他 75 次使用临时 Actor 和优化器副本。统一冻结世界模型与 Critic，在上述 4,096 条独立于训练的观测上评价确定性策略。TL、TS 为相应组负归一化任务值的组内均值，CS、CL 为组内预测概率除预算标尺。动作差相对更新前，归一化控制量。',
       table('版本|长途任务|中短途任务|中短途风险|长途风险|参数位移 L2|纵向差|转向差|纵向绝对差|转向绝对差|长途纵向差|中短途纵向差',
       [(v.variant,*[f'{x:.7f}' for x in v[2:]]) for v in variants.itertuples()]),
       'D_harm = TL(U0) − TL(U1)，正值指中短途安全项增加了长途代理损失。D_gain = TL(U0) − TL(U2)，D_risk = CS(U2) − CS(U0)。后两项正值分别表示投影改善任务、提高预测风险。缩小按 U3 同式计算。',
       table('区间 K|条件|损害次数|平均损害|投影收益|投影风险差|缩小收益|缩小风险差|投影胜缩小|边际位移 L2',
        [(v.phase,{'all':'全部','conflict':'冲突','nonconflict':'其余'}[v.kind],f'{v.n_harm}/{v.n}',*[f'{y:+.3e}' for y in (v.harm,v.gain,v.risk,v.shrink_gain,v.risk_shrink)],f'{v.n_beats_shrink}/{v.n}',f'{v.marginal:.6f}') for v in p.itertuples() if v.n]),
       '一阶预测取更新前留出任务损失梯度与真实参数差 θ(U0) − θ(U1) 的点积，直接和实际损害比较。其他指标的方向及量纲不统一，相关性使用原值，方向命中与误差仅用留一时点的线性映射做描述对照。时点有自相关，不能当作独立验证。',
       table('特征|Pearson|Spearman|方向一致率|MAE|RMSE',
           [(s.label,f'{s.pearson:+.3f}',f'{s.spearman:+.3f}',f'{s.sign_rate:.1%}',f'{s.mae:.3e}',f'{s.rmse:.3e}') for s in scores.itertuples()]),
       f'额外按负余弦直接判断损害方向，命中 {int((np.sign(m.cos_damage)==np.sign(obs)).sum())}/25。总是预测零的 MAE 为 {np.mean(abs(obs)):.3e}。一阶预测依赖实际更新后的参数差，不能在尚未计算参数更新时视作免费的训练信号。代理量的改善还需对照原生闭环。',
       '![边际影响](figures/08_adam.png)'])
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    ax=axes[0]
    ax.axhline(0,color='#92969a',lw=.9)
    for c,title,col in [('harm','实际损害','#165785'),('pred','一阶预测','#cb6a26')]:
        ax.plot(m.step/1000,m[c]*1e6,label=title,color=col,ls='-' if c=='harm' else '--')
    ax.set(xlabel='更新数（千次）',ylabel='长途代理损失差（百万分之一）')
    ax.legend()
    ax=axes[1]
    ax.axhline(0,color='#92969a',lw=.9)
    ax.axvline(0,color='#92969a',lw=.9)
    ax.scatter(m['cos'],m.harm*1e6,s=23,color='#165785')
    ax.set(xlabel='中短途安全与长途任务的余弦',ylabel='实际损害（百万分之一）')
    fig.tight_layout()
    figsave(fig,'08_adam')
def projection(md):
    cols=read('configs/coordination.json')['projection_columns']
    d={g:pd.read_csv(ROOT/g/'logs/projection.csv',header=None,names=cols,float_precision='round_trip') for g in 'GW'}
    perm=np.load(ROOT/'configs/shuffle.npz')
    idx=perm['source_update']-250001
    for a in range(0,50000,5000):
        assert np.array_equal(np.sort(idx[a:a+5000]),np.arange(a,a+5000))
    assert np.array_equal(d['G'].c.to_numpy()[idx],d['W'].used_c)
    def stats(g,f,k):
        assert np.isfinite(f.to_numpy()).all() and (f.extra<=f['bound']+1e-6).all()
        return dict(group=g,end=k,n=len(f),natural_conflict=(f.c>0).mean(),applied=f.projected.mean(),
            w_mean=f.w.mean(),extra_mean=f.extra.mean(),extra_sum=f.extra.sum(),max_excess=(f.extra-f['bound']).max(),
            extra_p50=f.extra.quantile(.5),extra_p95=f.extra.quantile(.95),extra_p99=f.extra.quantile(.99),
            clip=f.clipped.mean(),adam_mean=f.adam_step.mean(),adam_sum=f.adam_step.sum(),
            corr_extra=f.extra.corr(f.c),corr_used=f.used_c.corr(f.c),when_nonconflict=((f.c==0)&(f.extra>0)).sum())
    allrows=[]
    for g,f in d.items():
        assert np.array_equal(f.step,np.arange(250001,300001))
        allrows.append(stats(g,f,0))
        allrows.extend(stats(g,r,k) for k,r in f.groupby((f.step+4999)//5000*5000))
    by=save(pd.DataFrame(allrows),'projection_summary')
    md.extend(['## 梯度协调与置换对照',
       'G 根据当前中短途安全和长途任务梯度在完整 Actor 参数向量上的余弦决定 c = max(0, −cos)。附加损失为 w × 长途任务项，w = λ/(1+λ) × 安全范数 / 任务范数 × c，权重停止求导。无有效贡献时修正为零。合成后统一裁剪一次并执行一次 Adam。W 对 G 每个 5K 区间的 c 独立置换，使用自身的 λ 和两项梯度范数，不依当前冲突再次筛选。已逐项核对 50,000 个置换系数和区间。完整原始序列在 G、W 各自 logs/projection.csv，表头及置换索引分别见 configs/coordination.json 和 configs/shuffle.npz。',
       table('组|冲突|修正|无冲突仍修正次数|均值|累积|P50|P95|P99|裁剪|Adam 位移均值|位移和|修正范数与当前 c 相关|使用值与当前 c 相关',
         [(r.group,f'{r.natural_conflict:.2%}',f'{r.applied:.2%}',r.when_nonconflict,*[f'{x:.6g}' for x in (r.extra_mean,r.extra_sum,r.extra_p50,r.extra_p95,r.extra_p99)],f'{r.clip:.2%}',f'{r.adam_mean:.6g}',f'{r.adam_sum:.3f}',f'{r.corr_extra:.4f}',f'{r.corr_used:.4f}') for r in by[by.end==0].itertuples()]),
       '均值、累积和分位数对额外梯度范数统计，含零值。位移和是逐步参数路径长度。两组额外梯度均受 λ/(1+λ) × 中短途安全范数约束。系数边际分布匹配不能保证后续梯度大小、PID 和参数轨迹匹配。完整分段结果见 [G/W](analysis/projection_summary.csv)。',
       '![修正强度](figures/07_projection.png)'])
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.6))
    for g,f in d.items():
        curve=by[(by.group==g)&(by.end>0)]
        axes[0].plot(curve.end/1000,curve.extra_sum,color=COLORS[g],label=g)
        axes[1].plot(np.linspace(0,100,len(f)),np.sort(f.extra),label=g,color=COLORS[g],ls='--' if g=='W' else '-')
    axes[0].set(xlabel='更新数（千次）',ylabel='每 5K 附加梯度范数之和')
    axes[1].set(xlabel='百分位',ylabel='单次附加梯度范数')
    axes[1].set_yscale('symlog',linthresh=.0001)
    for ax in axes:ax.legend()
    fig.tight_layout()
    figsave(fig,'07_projection')

def timing(groups,md):
    perf=[]
    for g in ('shared',*groups):
        x=read(g+'/logs/complete.json')
        elapsed=x['train_seconds']
        a=x['initial_counts']
        perf.append(dict(group=g,updates=x['new_updates'],**{k:x[k]-a[k] for k in ('total_world_steps','agent_transitions','replay_committed_transitions')},
            train_seconds=elapsed,eval_seconds=x['eval_seconds'],ups=x['new_updates']/elapsed,
            peak_gib=x['peak_gpu_bytes']/2**30,start_config=read(g+'/configs/resolved.json')['start_time'],finish=x['timestamp']))
    t=save(pd.DataFrame(perf),'compute')
    assert t.updates.sum()==400000
    speed=t.set_index('group').ups
    md.extend(['## 计算量与恢复状态',
       table('组|新增更新|世界步|全车转移|写入首生转移|训练秒|闭环评估秒|更新/秒|峰值 GiB',
         [(v.group,v.updates,v.total_world_steps,v.agent_transitions,v.replay_committed_transitions,f'{v.train_seconds:.1f}',f'{v.eval_seconds:.1f}',f'{v.ups:.2f}',f'{v.peak_gib:.2f}') for v in t.itertuples()]),
       f'共 {t.updates.sum():,} 次正式更新、{t.total_world_steps.sum():,} 世界步、{t.agent_transitions.sum():,} 全车转移，首生完整提交 {t.replay_committed_transitions.sum():,} 条。训练累计 {t.train_seconds.sum()/3600:.3f} 小时，正式评估 {t.eval_seconds.sum()/60:.2f} 分钟。计时含训练循环内遥测和写盘，训练时间扣除评估子进程。峰值为训练进程 Torch 分配，未含旁路评估。完整首生提交与实际交互可跨边界。每条分支从相同在途状态继续，不能视为互异的地图数。',
       f'每次更新用时相对 R 的变化，G {speed.R/speed.G-1:+.1%}、W {speed.R/speed.W-1:+.1%}。相对不含单步副本分析的 A，分别为 {speed.A/speed.G-1:+.1%} 与 {speed.A/speed.W-1:+.1%}。R 含随机分组和 M2，其他并行研究也会影响耗时，无法据此单独估计投影算子耗时。'])
if __name__=='__main__':
    import sys
    groups=list(sys.argv[1] if len(sys.argv)>1 else 'RGWABCI')
    md=[]
    start=monotonic()
    with plt.rc_context(THEME):
        phase1(groups,md)
        phase2(md)
        if 'W' in groups:projection(md)
        if len(groups)==7:timing(groups,md)
    name='coordination.md' if len(groups)==7 else 'coord_partial.md'
    (ROOT/'reports'/name).write_text('\n\n'.join(md)+'\n')
    print(name,round(monotonic()-start,2))
