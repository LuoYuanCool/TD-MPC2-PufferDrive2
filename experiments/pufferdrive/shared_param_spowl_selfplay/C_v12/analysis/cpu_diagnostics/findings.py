"""Regenerate the readable report and three source-specific sets of estimates."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from inputs import OUT, GROUPS

plt.rcParams.update({'font.family':FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),
                     'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,
                     'font.size':10.5,'axes.labelcolor':'#22364b','axes.titlecolor':'#12314c',
                     'axes.edgecolor':'#bdc9cf','axes.titlepad':10,'xtick.color':'#31495a','ytick.color':'#31495a'})
colors = ['#1867a0','#c75224']


def read(name):
    return pd.read_csv(OUT/(name+'.csv'))


def graph(inter):
    fig,axes = plt.subplots(1,3,figsize=(12.6,4.95))
    fig.subplots_adjust(top=.79,bottom=.22,left=.07,right=.99,wspace=.20)
    fig.text(.07,.925,'D1 固定集首帧  ·  两个价值头对首生事故的预测',fontsize=16,color='#102c44')
    fig.text(.07,.863,'每个节点 1,802 辆，按预测概率等宽分为 10 箱。点越大，箱内样本越多。虚线表示预测值与观察频率相同。',color='#37546a')
    data = read('deployment_bins')
    for ax,step in zip(axes,[100000,200000,300000]):
        b = data[(data.source=='fixed_start')&(data.model=='D1')&(data.step==step)]
        ax.set(xlim=(-.035,1.035),ylim=(-.035,1.035),xlabel='箱内预测均值')
        ax.grid(True,alpha=.2)
        ax.plot([0,1],[0,1],ls='--',color='#7e959e',lw=1)
        for i,(head,label) in enumerate([('task','任务头'),('cost','独立安全头')]):
            s = b[(b['head']==head)&(b.frames>0)]
            ax.scatter(s.pred,s.actual,s=20+5*np.sqrt(s.frames),c=colors[i],alpha=.83,
                       edgecolors='white',linewidths=.7,label=label,zorder=4,marker=['o','s'][i])
        ax.set_title(str(step//1000)+'K',loc='left')
    axes[0].set_ylabel('箱内事故频率')
    axes[0].legend(loc='upper left',frameon=False)
    fig.text(.07,.035,'横轴、纵轴均为概率。空箱留空，右侧小样本点波动较大。各箱精确分母见 deployment_bins.csv。',fontsize=9,color='#536b79')
    fig.savefig(OUT/'calibration.png',dpi=165)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(12.6,5.05))
    fig.subplots_adjust(top=.79,bottom=.24,left=.08,right=.985,wspace=.29)
    fig.text(.08,.925,'D1 300K  ·  近邻与三步展开误差',fontsize=16,color='#102c44')
    fig.text(.08,.863,'Replay 中可覆盖全部步长的目标帧。纵轴是展开相对真实编码的 Brier 增量，正值表示变差。',color='#37546a')
    for ax,head,label in zip(axes,('task','cost','incident'),('任务头 · 剩余事故','安全头 · 剩余事故','即时读出 · 当步事故')):
        ax.axhline(0,lw=.9,color='#708b9c')
        ax.grid(axis='y',alpha=.21)
        for i,(lev,kind) in enumerate([('near','≤ 15 米'),('far','> 15 米或无近邻')]):
            for scope,style in [('unmatched','--'),('matched','-')]:
                rows = inter.loc[(inter.level==lev)&(inter.scope==scope)&(inter.h>0)]
                ax.plot(rows.h,1000*rows['delta_'+head],lw=2,marker='o' if scope=='matched' else '^',
                        color=colors[i],ls=style,alpha=1 if scope=='matched' else .68,
                        label=kind+('，匹配后' if scope=='matched' else '，全量'))
        ax.set(xticks=[1,2,3],xlabel='真实动作展开步数')
        ax.set_title(label,loc='left')
    axes[0].set_ylabel('Brier 增量 × 1,000')
    axes[0].legend(ncol=4,loc='upper left',bbox_to_anchor=(-.04,-.23),frameon=False,fontsize=10)
    fig.savefig(OUT/'interaction.png',dpi=165)
    plt.close(fig)


def select(df,**kwargs):
    for k,v in kwargs.items():
        df = df[df[k]==v]
    return df


def base(df):
    return select(df,model='D1',step=300000)


def value(x,k):
    return f'{x[k]:+.5f} [{x[k+"_lo"]:+.5f}, {x[k+"_hi"]:+.5f}]'


def table(df,kind):
    rows = ['| 模型与更新 | 事故车 / 车辆 | 有效帧 | 实际 | 预测 T / P | Brier T / P | P−T 及 95% 区间 | AUPRC T / P | 平均绝对分歧 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _,r in df.sort_values(['model','step','scope']).iterrows():
        suffix = '' if kind=='start' else ' 首帧' if r.scope=='first' else ' 车均'
        rows.append(f'| {r.model} {r.step//1000}K{suffix} | {r.vehicles_positive:,} / {r.vehicles:,} | {r.frames:,} | '
                    f'{r.rate:.2%} | {r.task_pred:.3f} / {r.cost_pred:.3f} | {r.task_brier:.5f} / {r.cost_brier:.5f} | '
                    f'{value(r,"cost_minus_task")} | {r.task_auprc:.3f} / {r.cost_auprc:.3f} | {r.abs_gap:.4f} |'.replace('nan','NA'))
    return '\n'.join(rows)


def four(df):
    lines=['| 模型与更新 | 帧 / 事故动作 | 真实 T / P | 展开 T / P | T 增量与区间 | P 增量与区间 | P 增量减 T 增量 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for _,x in df.sort_values(['model','step']).iterrows():
        lines.append(f'| {x.model} {x.step//1000}K | {x.frames:,} / {x.incidents} | {x.real_task:.5f} / {x.real_cost:.5f} | '
                     f'{x.roll_task:.5f} / {x.roll_cost:.5f} | {value(x,"delta_task")} | {value(x,"delta_cost")} | '
                     f'{value(x,"delta_cost_minus_task")} |')
    return '\n'.join(lines)


def report():
    coverage = read('coverage')
    nodes = read('vehicles/nodes')
    logged = read('logged_gradients')
    dep = read('deployment_calibration')
    rep = read('replay_calibration')
    pub = read('public_calibration')
    ref = select(dep,source='fixed_R_reference')
    starts = select(dep,source='fixed_start')
    gradients = read('action_gradients')
    tail = read('tail')
    roll = read('roll')
    inter = select(base(read('interaction')),source='replay')
    windows = select(base(read('windows')),source='replay',h=3,scope='common')
    counts = select(base(coverage),source='replay').iloc[0]
    real = base(starts).iloc[0]
    fit = select(base(rep),scope='within_car').iloc[0]
    main = select(base(roll),source='replay',scope='common').sort_values('h')
    h3 = main.iloc[-1]
    h1 = main.iloc[1]
    late = select(roll,h=3,scope='common')
    g = select(base(gradients),source='fixed_start',scope='first').set_index('coords')
    a = g.loc['normalized']
    t = select(base(tail),space='actor').mean(numeric_only=True)
    act = select(base(tail),space='action')
    rc = select(coverage,source='fixed_R_reference')
    p = select(coverage,source='V9_D_300K').iloc[0]
    cov = select(coverage,source='replay')
    pre = select(base(read('deployment_readout')),scope='clean',cohort='fixed').iloc[0]
    graph(inter)
    complete = nodes.groupby('model').size()
    lines = ['# C_v12　逐车失败、首生事故预测与三步展开','',
             f'已读 {len(nodes)} 个完成评估。固定集每次 256 个场景、1,802 辆，保留起步圈内车辆。复评一和复评二各 256 个场景、1,691 和 1,843 辆。'
             '以下只报告有结束标记的评估和独立存档。','',
             '| 分支 | 固定集节点 / 最新 K | 已完成复评 | 双头首帧 K | 完整 Replay K |',
             '|---|---:|---:|---|---|']
    for name in GROUPS:
        if name not in complete:
            continue
        n = select(nodes,model=name,cohort='fixed')
        fmt = lambda df: '、'.join(str(v//1000) for v in sorted(df.loc[df.model==name,'step'])) or '—'
        lines.append(f'| {name} | {len(n)} / {n.step.max()//1000} | {complete[name]-len(n)} / 2 | {fmt(starts)} | {fmt(cov)} |')
    missing = [g for g in GROUPS if g not in complete]
    cp = read('vehicles/complementarity')
    if not (cp.kind=='all_nine').any():
        m2='暂时无法判断跨算法互补是否超过跨 Seed 波动。** 300K 的 R/B/D 三种方法与三种训练种子尚未配齐。'
    else:
        fixed = cp[cp.cohort=='fixed']
        m2 = f'固定集跨方法平均翻转 {fixed[fixed.kind=="across_methods"].mean_flip.mean():.2%}，跨种子 {fixed[fixed.kind=="across_seeds"].mean_flip.mean():.2%}。** 单凭此差值不足以确认方法专长。'
    lines += ['',('未读到完整评估的分支有 '+ '、'.join(missing)+'。' if missing else '')+
              'A1 单列作机制对照。三类来源分表，缺失车和缺失检查点均不算失败。','',
              f'- **本轮确定性闭环。** 固定集可重建每车首帧。已读的 readout_frames.npz 有动作和事件，缺原始观测，无法恢复完整的逐帧双头梯度。R 的 5K、10K、50K 另存每次 4,096 个锚点及至多三帧后继，去重后共 {rc.frames.sum():,} 个事故前有效决策，含首次事故动作。两套复评缺匹配观测。',
              f'- **训练 Replay。** 每存档固定抽取 2,048 条完整首生。D1 300K 覆盖 {counts.clusters:,} 张地图、{counts.frames:,} 个有效决策。没有真实 track_id，不能认作验证车。',
              f'- **历史公共输入。** V9-D 300K 固定抽取 256 辆、{p.clusters} 个场景、{p.frames:,} 个有效决策。模型间共用其真实动作，后续结局只用于评价对历史行为的拟合。','',
              '[评估清单](vehicles/coverage.csv) · [模型样本与核验](coverage.csv) · [逐车细表与完整 M1/M2](vehicles.md) · [C_v13 草案](DESIGN_CV13.md)','',
              '## 五个判断','',
              '**1. 失败有一部分反复出现。** D1 300K 安全到达 1,597/1,802（88.62%）。达到 92% 需净救回 **61 辆**，93% 需 **79 辆**。'
              '205 辆失败中，71 辆末五次全败，106 辆前四次有成有败，28 辆仅末次失败。100K 曾成功的有 112 辆。','',
              '**2. '+m2+'同一场景的周车也会换策略，事后择优不可用作部署分数。','',
              f'**3. 固定集首帧未分出高下，Replay 车均误差支持独立安全头。** D1 300K 首帧 Brier 差（安全头减任务头）为 {value(real,"cost_minus_task")}，'
              f'按 Replay 车内平均再按车平均为 {value(fit,"cost_minus_task")}。正值有利于任务头。D1 200K 的固定集首帧也支持安全头。','',
              f'**4. 一步后最突出的偏差来自当步无事故到达读出。** D1 300K Replay 上，H1 的到达、事故 Brier 分别增加 {h1.delta_safe_goal:.5f}、{h1.delta_incident:.5f}。'
              f'两头剩余首生风险的 H3 增量为 {h3.delta_task:+.5f}、{h3.delta_cost:+.5f}，全量区间均含零。'
              '匹配后，两头在近邻组都变差，在远或无近邻组点估计都变好。','',
              f'**5. 换尾值对风险方向和总梯度的影响不同。** D1 300K 的三个冻结批次中，整网风险梯度平均转动 {t.risk_angle:.1f}°，'
              f'实际乘子下总损失梯度转动 {t.loss_angle:.1f}°，相对变化 {t.loss_relative:.1%}。'
              '方向改变无法证明替换有益。建议只检验把风险展开从三步缩到一步，收益仍展开三步。','',
              '## M1 与 M2　逐车结局','',
              'D1 固定集终点仅碰撞 66 辆，仅出界 50 辆，碰撞和出界都有 12 辆，无事故超时 77 辆。'
              '首次事故在第一个动作出现的有 4 辆，都是出界。超时车中 69 辆从未进入 3 米，8 辆进入过。'
              '25–50 米组 61/357 失败，其中 48 辆发生事故。该组末五点失败率均高于全车，五次均未排到六个距离层之首。','',
              '70K 无事故超时的 433 辆中，351 辆在 100K 安全到达。该段共救回 440 辆、转失 37 辆，净增 403 辆。'
              '固定集历史 V8-A、V10-C、V10-I 三组均成功、有成有败、均失败复核为 1,511 / 219 / 72。','',
              '![D1 固定集逐车转移](vehicles/transitions.png)','',
              '详见[分层、前十场景、跨种子与三套名单](vehicles.md)、[原始转移](vehicles/transitions.csv)、[候选集合](vehicles/complementarity.csv)和[逐对翻转](vehicles/flips.csv)。','']
    lines += ['## M3　两种首生事故概率','',
              'T 为任务头合法类别归一化后 90 和 91 类之和，92 类是无事故超时。P 为独立安全头五个成员的事故概率均值。两者都以同一个归一化动作查询。'
              '首次事故动作保留，事故后全部屏蔽。标签是从该动作至首生真实结束是否发生过碰撞或出界，同帧到达仍计事故。','',
              '首帧每车一票。车均行对每车的有效帧等分该车权重，再汇总均值、Brier、绝对分歧与校准箱。AUPRC 用同样样本权重计算阶梯式平均精度，同分合并，单类记 NA。'
              '每个来源按 0.1 等宽分十箱，表内 frames 是原始帧数，mass 是加权分母。','',
              '### 固定集本轮首帧','',table(starts[starts.step>=100000],'start'),'',
              '![固定集首帧校准](calibration.png)','',
              '三套场景的逐车 CSV 无完整观测。固定集沿用相同的初始化、地图、默认偏好和首生身份，从 V9-D 归档按键恢复动作前输入，只关联 C_v12 自己的结局。'
              'D、B 等有读出分支直接取本轮首动作，并核对当步读出。R 的全车首动作按同一确定性均值策略重算，标为 recomputed_det。'
              'R 在较晚节点没有全量归档动作可逐一核验，其重算结果依赖初始状态一致性。训练期的随机动作和默认偏好确定性驾驶会访问不同分布。','',
              f'D1 300K 固定集另有 {pre.frames:,} 个事故前有效帧可直接读到**当步**预测，'
              f'事故 {pre.incidents}/{pre.frames:,}，Brier {pre.brier_incident:.5f}，当步无事故到达 {pre.clean_goals}/{pre.frames:,}，'
              f'Brier {pre.brier_goal:.5f}，过程奖励 MAE {pre.drive_mae:.5f}。这些预测不用于反推双头。'
              '[逐文件 keys 与即时统计](deployment_readout.csv) · [含早期节点的校准](deployment_calibration.csv) · [分箱](deployment_bins.csv)','',
              '### R 早期同模型的已存观测和动作','',
              f'按场景、车号及 tick 合并重复观测，核对标志与真实结束，标签取该车同次完整评估的首次事故步。R 早期样本中合计 {rc.starts.sum():,} 个首帧与按键取出的 V9-D 同车初始观测逐元素相同。'
              '车均只覆盖实际抽到的帧，首帧子样本也受抽样限制。该表与完整首帧表有重叠，不相加。','',table(ref,'ref'),'',
              '### 训练 Replay 对混合行为结局的拟合','',
              '样本来自含旧策略、随机探索与不同驾驶偏好的已完成首生轨迹，可能被本模型用于训练，不能据此推断当前部署或验证泛化。','',
              table(rep,'rep'),'','[Replay 校准](replay_calibration.csv) · [分箱](replay_bins.csv)','',
              '### 公共观测与 V9-D 原动作','',
              '候选模型均读取相同的 V9-D 300K 观测、归一化动作和历史行为标签。此处的事故率属于 V9-D，不能作为任一候选的部署真值。','',
              table(pub,'pub'),'','[公共样本 ID](common_ids.csv) · [行为拟合](public_calibration.csv) · [分箱](public_bins.csv)','',
              '### 动作方向、饱和与收益冲突','',
              f'D1 300K 固定集首帧上，T、P 的动作梯度平均范数分别为 {a.task_norm_mean:.5f}、{a.cost_norm_mean:.5f}。'
              f'夹角中位数 {a.median_angle:.1f}°，负余弦 {a.cos_negative:.0f}/{a.defined:.0f}（{a.negative_rate:.1%}）。'
              f'纵向分量异号 {a.long_opposite:.0f}/{a.long_defined:.0f}，转向分量异号 {a.steer_opposite:.0f}/{a.steer_defined:.0f}。'
              f'两头范数近零各 {a.task_zero:.0f}、{a.cost_zero:.0f} 个。范数或分量绝对值 ≤10⁻⁷ 分别从夹角或符号分母剔除。','',
              '| 首帧的动作坐标 | T / P 平均范数 | 纵向近零 T / P | 转向近零 T / P | 有效夹角数 |',
              '|---|---:|---:|---:|---:|']
    for key,label in [('actor_normalized','确定性动作'),('actor_pretanh','乘 tanh 导数后')]:
        z = g.loc[key]
        lines.append(f'| {label} | {z.task_norm_mean:.5f} / {z.cost_norm_mean:.5f} | {z.long_task_zero:.0f} / {z.long_cost_zero:.0f} | '
                     f'{z.steer_task_zero:.0f} / {z.steer_cost_zero:.0f} | {z.defined:.0f} |')
    z = g.loc['actor_normalized']
    lines += ['',f'纵向和转向绝对值 ≥0.99 分别有 {z.long_saturated:.0f}/1,802、{z.steer_saturated:.0f}/1,802。'
              '在同状态均值动作上，用 1−a² 逐分量乘动作导数。未执行的替代动作只参与导数诊断。'
              '双头方向相近也可能同时出错。[逐动作统计](action_gradients.csv) 中 within_car 标识首帧之外还纳入了每车其余有效帧，梯度分布按动作计数。','',
              f'收益与安全的冲突另算。在下面的 D1 300K 虚拟批次，+∇J_R 与 −∇J_P 的首动作向量有 '
              f'{int(act.reward_vs_minus_risk_opposite.sum()):,}/{int(act.reward_vs_minus_risk_defined.sum()):,} 个负余弦，'
              f'整网 Actor 对应夹角平均 {t.reward_vs_minus_risk:.1f}°。这里 J_R 为缩放后的驾驶与任务目标，熵另计入总损失。'
              f'该方向和双头同号比较的符号定义不同。[已归档训练梯度](logged_gradients.csv) 收录截至最新完整评估的 {len(logged)} 个 2K 诊断时点。'
              f'D1 300K 原训练批次含熵的收益上升与风险下降夹角为 {base(logged).angle_deg_selected.iloc[0]:.1f}°。原训练和虚拟批次的样本不同。','',
              '### 仅替换风险尾值的离线导数','',
              '每个节点用固定种子 1213 抽三批，每批 256 个完整三步窗口，近期和全池各半，每窗按原掩码最多取四个起点。'
              '起点隐状态断开，冻结读出、动力学、价值网络与 RunningScale，只开放 Actor 参数并保留输入梯度。'
              '保持同一批起点、初始动作、后继噪声、Q 抽头和分母。D 对风险全程反传，B 截断后继。R 只有局部对照。'
              '前两者用当前随机 Actor 闭环采样。下表为三个批次各自求范数、角度或比值后的均值，各行不跨种子。','',
              '变化项为 w₃ × (T₃ − P₃)，保留 w₃ 梯度。w₃ 含初始无事故掩码、连续三次无事故且未到达的模型概率和剩余时间指示。'
              '风险对有效状态数取均值，乘 λ_eff / [(1+λ_eff) b_P] 得总损失变化。b_P = 154 / 2,048。'
              '相对量分母用原梯度范数。首动作行将同批首动作向量拼接，整网行将 Actor 参数展平。','',
              '| 模型 | 空间 | λ_eff | 平均 w₃ | 原始风险变化范数 / 相对量 | 风险转角 | 加权变化范数 | 总损失相对变化 / 转角 |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for (model,step,space),df in tail[tail.h==3].groupby(['model','step','space']):
        r = df.mean(numeric_only=True)
        lines.append(f'| {model} {step//1000}K | {"首动作" if space=="action" else "整网"} | {r.lambda_eff:.5f} | {r.w3:.3f} | '
                     f'{r.risk_delta_norm:.6f} / {r.risk_relative:.1%} | {r.risk_angle:.1f}° | '
                     f'{r.weighted_delta_norm:.6f} | {r.loss_relative:.1%} / {r.loss_angle:.1f}° |')
    lines += ['',f'截至 100K 显式乘子为零，加权增量为零，零向量无角度。D1 300K 原始风险导数与换尾值后的导数，'
              f'在 {int(act.old_vs_new_opposite.sum()):,}/{int(act.old_vs_new_defined.sum()):,} 个首动作上方向相反（余弦小于零）。'
              '逐动作分母先还原均值权重，再要求两向量范数大于 10⁻⁸。离线计算未复现历史 Adam 更新，无法推出闭环收益。'
              '[各批原始与加权范数、掩码及方向](tail.csv)','',
              '## M4　真实动作展开','',
              '对固定目标动作 u，真实编码直接取 E(oᵤ)，展开编码从 u−h 递推至 u。递推输入依次为该车已执行的前 h 个动作，两者均以 aᵤ 查询。'
              '每个目标帧等权。只用连续且事故前仍有效的动作，四个步长共用相同目标帧。四格为 T 和 P 在真实与展开编码下的剩余首生事故 Brier。','',
              '### 已存真实闭环的 H3','',
              '只有 R 的早期抽样观测能直接做同模型多步比较。R 无联合即时读出。当前 D1、B 等的首帧不足以做部署分布 H3。','',
              four(select(late,source='fixed_R_reference')),'',
              '### 训练 Replay 的 H3','',four(select(late,source='replay')),'',
              '### V9-D 公共动作的 H3','',four(select(late,source='V9_D_300K')),'',
              '此处始终使用 V9-D 的后续行为，并且缺 reward−r_goal，故无公共样本过程奖励误差。','',
              '### D1 300K 在 Replay 的误差从哪里开始','',
              f'{counts.frames:,} 个有效动作含 {counts.first_events} 次首次事故。其中起步前三步有 {counts.early_0_2} 次（碰撞 {counts.early_collision}，出界 {counts.early_offroad}）。'
              f'共同目标还有 {counts.common_frames:,} 帧、{counts.common_incidents} 次事故。下表前两列的可用量随步长改变，误差列固定共同目标。','',
              '| h | 可用帧 / 首次事故 | T / P 绝对漂移 | T / P Brier 增量 | 即时事故 / 干净到达 Brier | 过程 MAE | 动态相对误差 / 余弦距离 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    avail = select(base(roll),source='replay',scope='available').set_index('h')
    for r in main.itertuples():
        x = avail.loc[r.h]
        lines.append(f'| {r.h} | {x.frames:,} / {x.incidents} | {r.task_drift:.5f} / {r.cost_drift:.5f} | {r.delta_task:+.5f} / {r.delta_cost:+.5f} | '
                     f'{r.roll_incident_err:.5f} / {r.roll_safe_goal_err:.5f} | {r.roll_drive_err:.5f} | {r.physical_normalized:.4f} / {r.physical_cos_dist:.4f} |')
    lines += ['','真实编码和展开编码都查询目标帧的实际动作。即时事故用 c+b，干净到达用 g，二者与当步标签算 Brier，过程用 reward−r_goal 算 MAE。'
              '动态相对误差为每帧前 512 维差向量的二范数除以真实编码前 512 维范数。余弦距离为 1 减余弦。偏好和解析时钟都排除，'
              '不能把隐状态误差解释成周车轨迹误差。H0 为同一输入，抽查两次查询完全一致。'
              '[四格、全可用样本及起步三步事故](roll.csv)','',
              '### 动作前的周车距离','',
              '沿用 C_v9 近邻定义，取动作前观测第 8 至 224 列（从 0 计），拆为 31 × 7，宽度为正才有效。'
              '局部位置前两维乘 50 得米，最近中心距 ≤15 米为近邻，较远或无有效周车为另一组。所有里程均纳入。'
              '初距每 10 米、剩余每 5 步、自车有符号速度（第 2 列乘 100）每 2 m/s 分格，同一格内随机一对一无放回匹配。'
              '分组、匹配均不用未来事故信息。','',
              '| D1 300K H3 | 帧 / 原组 | 覆盖 | 首次事故 | 初距 m / 余步 / 速度 m/s | T 增量 | P 增量 | 当步事故增量 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in select(inter,h=3).itertuples():
        label = ('全量' if x.scope=='unmatched' else '匹配后')+('近邻' if x.level=='near' else '远或无')
        lines.append(f'| {label} | {x.frames:,} / {x.pool:,} | {x.frames/x.pool:.1%} | {x.incidents} | '
                     f'{x.initial:.1f} / {x.remaining:.1f} / {x.speed:.2f} | {x.delta_task:+.5f} | {x.delta_cost:+.5f} | {x.delta_incident:+.5f} |')
    contrasts = base(read('horizon_contrasts'))
    def pair(scope,comp,key):
        r = select(contrasts,scope=scope,comparison=comp,term=key).iloc[0]
        return f'{r.delta:+.5f} [{r.low:+.5f}, {r.high:+.5f}]'
    lines += ['','![D1 三步近邻分层](interaction.png)','',
              '下表直接比较相同目标帧。不重复匹配，按地图整组重抽，近邻减远组在每次抽样内分别重算分母。'
              '区间条件于现有匹配样本。H3−H1 用来判断缩短展开的候选方案，H3−H0 用于定位编码误差。','',
              '| 对比 | T 的 Brier 差 | P 的 Brier 差 | 当步事故差 | 当步无事故到达差 |',
              '|---|---:|---:|---:|---:|']
    for scope,label in [('all','全量'),('matched_near','匹配后近邻'),('matched_near_minus_far','匹配后近邻减远组')]:
        for comp in ('H3-H0','H3-H1'):
            lines.append('| '+label+' '+comp+' | '+' | '.join(pair(scope,comp,k) for k in ('task','cost','incident','safe_goal'))+' |')
    lines += ['','[各组配对区间](horizon_contrasts.csv) 中，匹配后的近邻帧在 H1 的两个风险头与当步事故误差都小于 H3。'
              '当步无事故到达的方向相反，H1 时误差更高。目标帧的读出误差和完整 Actor 风险积分是两个指标，仍需要真实闭环验证。','',
              '全量与匹配后，近邻的两个剩余风险头 H3 误差均增加，远或无近邻组均下降。即时事故读出在两组都变差。'
              '匹配后近邻组保留不到三分之一，样本只代表有重叠的状态。不能凭此推断周车响应造成了误差。'
              '[全部节点、步长与匹配覆盖](interaction.csv)','',
              '### 按首次事故动作对齐','',
              '只作定位，以下样本全部来自后续会发生事故的首生，不能用于总体校准。每行是 D1 300K Replay 共同目标帧的 H3 相对真实编码误差增量。','',
              '| 首次事故 | 提前步数 | 帧 / 车 | 近邻帧 | T 增量 | P 增量 | 当步事故增量 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for x in windows.itertuples():
        lead = x.lead.split('-')[0] if x.lead!='4-6' else '4–6'
        lines.append(f'| {"碰撞" if x.event_type=="collision" else "出界"} | {lead} | {x.frames} / {x.vehicles} | {x.near} | '
                     f'{x.delta_task:+.5f} | {x.delta_cost:+.5f} | {x.delta_incident:+.5f} |')
    lines += ['','碰撞前 2、3 和 4–6 步，两个头的 H3 增量均为正，事故当步安全头增量转负。出界窗口内方向不同。'
              '混合两类事故会淡化这种差异。[各步长、提前量、当步标签和样本数](windows.csv)','',
              '## 核验及复跑','',
              f'- **车辆和时间。** 原子写出的 default_actor.json 为完成标记，同时核对配套文件、场景数、车辆键和真实终止。'
              'Replay 只从未覆写的完整 span 取样。观测、条件及解析时钟在 ix，动作、事件、到达、时限及过程奖励在下一物理行，按环容量取模。'
              '检查同 episode、同地图、世界步差 16、时钟与结束边界。R 抽样观测不再平移，不跨缺帧递推。',
              f'- **前向与求导。** 在所有可核对的本轮输入里，确定性动作与归档的最大绝对差 {coverage.actor_max.max():.3g}，联合概率 {coverage.joint_max.max():.3g}，过程预测 {coverage.drive_max.max():.3g}。'
              f'各节点各来源固定首 24 个状态，双精度中心差分步长 10⁻⁵，对照单精度自动求导，最大绝对差 {coverage.fd_abs_max.max():.3g}。'
              f'直接相减新旧损失求导与解析加权增量最大差 {tail.delta_check_max_abs.max():.3g}。没有保存原双头逐帧输出，不能直接核对其历史数值。',
              '- **重采样。** 区间按场景（Replay 按地图）先聚合配对分子分母，再有放回重采样 20,000 次，取 2.5% 和 97.5% 分位数。'
              '这些区间只反映该种子下的场景或地图差异，不包含训练种子波动，也未作多重比较校正。','',
              '在本目录执行以下命令，单进程、两线程、nice 15、CPU mmap，每个节点完成后落小表并释放存档。无需模拟器、GPU 或队列改动。','',
              '```bash','./run_cpu.sh','```','',
              '默认增量处理截至启动时已完成的节点。每份独立 resume-更新号.pt 抽样使用固定种子 1213，按完整首生均匀无放回抽最多 2,048 条，'
              '抽样索引见 nodes/组名_更新号/ids.csv。优先处理 D1、B1、R1 三个节点，再处理其他已完成分支及早期观测。'
              '仅重建报告可用 `./run_cpu.sh --refresh`。本次结果用于提出假设，原 C_v12 十次运行、300 万次更新和预注册主终点不变。'
              '主终点仍为九条 R/B/D 曲线在共同总车辆转移区间的无事故到达率归一化面积差 D−R。']
    (OUT/'REPORT_CPU.md').write_text('\n'.join(lines)+'\n')
