"""Refresh the review from the three compact tables. No checkpoint or rollout here."""
from shared import *
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def chart(f):
    ks=list(f.groupby(['model','step'],sort=False))
    rows=(len(ks)+1)//2
    plt.rcParams.update({'font.family':FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),
                        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bac4c9',
                        'xtick.color':'#31495a','ytick.color':'#31495a','font.size':11})
    fig,axes=plt.subplots(rows,2,figsize=(11.3,4.1*rows+1.45),squeeze=False)
    fig.subplots_adjust(top=1-1.36/(4.1*rows+1.45),bottom=.72/(4.1*rows+1.45),left=.085,right=.97,wspace=.22,hspace=.37)
    fig.text(.08,1-.39/(4.1*rows+1.45),'固定集首帧  ·  完整首生事故风险校准',size=17,color='#112e46')
    fig.text(.08,1-.72/(4.1*rows+1.45),'每车一票，按预测值等宽分十箱。虚线表示完全校准。点越大，箱内车辆越多。',color='#335674')
    for ax,((g,k),part) in zip(axes.flat,ks):
        ax.set_title(f'{g}     {k//1000}K',loc='left',color='#173c58',fontsize=13)
        ax.plot([0,1],[0,1],ls='--',color='#8598a2',lw=1,zorder=0)
        for key,c,style,label in [('J0','#878890','s','J0  独立安全头'),('J1','#c55722','^','J1  一步'),('J3','#0068a2','o','J3  三步')]:
            b=part[(part.scope==key)&(part.vehicles>0)]
            ax.scatter(b.prediction,b.rate,s=27+4*np.sqrt(b.vehicles.values),marker=style,
                       edgecolors=c,facecolors='none',linewidths=1.55,alpha=.9,label=label)
        ax.set_xlim(-.04,1.04);ax.set_ylim(-.04,1.04)
        ax.set_axisbelow(True);ax.grid(alpha=.19)
    for ax in axes.flat[len(ks):]: ax.axis('off')
    fig.legend(*axes.flat[0].get_legend_handles_labels(),ncol=3,bbox_to_anchor=(.07,1-.77/(4.1*rows+1.45)),
               frameon=False,loc='upper left',fontsize=10)
    fig.supylabel('同箱车辆的实际首生事故率',x=.014,fontsize=12)
    fig.supxlabel('箱内预测均值',y=.023,fontsize=12)
    fig.savefig(OUT/'calibration.png',dpi=145)
    plt.close(fig)

def ci(r,k,n=6):
    return f"{r[k]:+.{n}f} [{r[k+'_low']:+.{n}f}, {r[k+'_high']:+.{n}f}]"

def label(g,k):return f'{g} {k//1000}K'
def name(r):return label(r.model,r.step)

def pooled(df):
    n=df.n.sum()
    # L2 norm of the concatenation, matching raw and transformed components.
    raw=np.linalg.norm(df.raw_norm)
    pre=np.linalg.norm(df.pretanh_norm)
    return dict(n=n,pos=df.positive_n.sum(),neg=df.negative_n.sum(),sat=df.saturated_n.sum()/n,
                raw=raw,pre=pre,retained=pre/raw if raw else np.nan,raw_tiny=df.raw_tiny_n.sum()/n,
                pre_tiny=df.pretanh_tiny_n.sum()/n)

def write():
    instant=pd.read_csv(OUT/'immediate.csv')
    first=pd.read_csv(OUT/'first_risk.csv')
    grad=pd.read_csv(OUT/'gradients.csv')
    chart(first[first.kind=='calibration'])
    cohorts=first[first.kind=='cohort']
    allc=cohorts[cohorts.scope=='all']
    main=allc[allc.model.eq('D1')&allc.step.eq(300000)].iloc[0]
    sub=cohorts[cohorts.model.eq('D1')&cohorts.step.eq(300000)].set_index('scope')
    i=instant.iloc[0];top=instant[instant.label=='top_1pct'].iloc[0]
    base=i.rate
    plus=i.pos_bs-base*(1-base)**2
    minus=i.neg_bs-(1-base)*base**2
    gg=grad[grad.row=='gradient']
    ss=grad[grad.row=='saturation']
    d3=gg[gg.model.eq('D1')&gg.step.eq(300000)&gg.space.eq('actor')]
    dss=ss[ss.model.eq('D1')&ss.step.eq(300000)]
    act=pooled(dss[(dss.horizon=='H3')&(dss.scope=='reparameterized')&(dss.axis=='long')])
    st=pooled(dss[(dss.horizon=='H3')&(dss.scope=='reparameterized')&(dss.axis=='steer')])
    b=allc[allc.model.eq('B1')&allc.step.eq(300000)]
    binfo=(f'B1 300K 的差为 {ci(b.iloc[0],"bs3_minus_1")}，点估计同向，区间含零。' if len(b) else 'B1 300K 尚缺完整存档或评估。')
    absent=[label(g,k) for g,k in GROUPS if not ((allc.model==g)&(allc.step==k)).any()]
    lines=['# 一步与三步风险的直接比较','',
           '**建议暂缓 C_v13 的 600K 三种子续训，保留 D 的三步风险。** 现有数据更支持先对当步事故概率做一次训练集内的单参数校准检验。','',
           f'**1. 即时概率逊于常数，仍有排序能力。** D1 300K 的技能分数为 {i.skill:.1%} [{i.skill_low:.1%}, {i.skill_high:.1%}]。'
           f'事故帧占总平方误差的 {i.pos_bs/i.bs:.1%}。相对常数，事故帧降低了误差，非事故帧的高预测使总分变差。AP 为 {i.ap:.2%}，发生率参照为 {i.rate:.3%}。','',
           f'**2. D1 终点的 H3 更准，优势主要出现在第二步。** 同一批 {main.vehicles:,} 辆首生车，BS(J3)−BS(J1) 为 {ci(main,"bs3_minus_1")}。'
           f'从一步加到两步贡献 {main.bs2_minus_1:+.6f}，从两步加到三步贡献 {main.bs3_minus_2:+.6f}，后者的区间含零。'+binfo,'',
           f'**3. 缩短路径确实改变梯度。** D1 300K 三个批次的整网风险梯度平均转动 {d3.risk_angle.mean():.1f}°，'
           f'计入实际乘子、收益和熵后总梯度平均转动 {d3.loss_angle.mean():.1f}°，相对变化 {d3.loss_relative.mean():.1%}。'
           f'重参数化样本的纵向饱和率为 {act["sat"]:.1%}。缺少新策略的真实闭环结局，梯度变化本身不能证明降险。','',
           '**4. 当前不支持为 H1 投入三种子预算。** 首帧近邻组、25–50 米组都未显示 H1 优势。'
           '纵向导数受到明显压缩，但同类现象也出现在普通状态。保留现有动作变换、熵和奖励，仅建议下文的一项离线检验。','',
           '本次完成 '+ '、'.join(name(r) for _,r in allc.iterrows())+'。'+('未纳入的节点为 '+'、'.join(absent)+'，截至快照未同时具备完整评估与独立续训存档。' if absent else '')+
           '所有区间为固定集场景配对 20,000 次重采样的 95% 百分位区间，同一场景的所有车辆和帧共同抽取。'
           '这些区间不刻画训练种子差异。B 和 D 的事故真值来自各自轨迹。','',
           '[即时概率与分箱](immediate.csv) · [首帧配对与残差](first_risk.csv) · [梯度与饱和](gradients.csv) · [增量入口](run.sh)','',
           '## 1　当步事故读出是否有预测价值','',
           f'D1 300K 固定集原始读出文件共 {int(i.raw_frames):,} 帧。逐车核对首次事故步、连续序号、到达或时限结束，'
           f'再与 clean_before 核对。保留 {i.frames:,} 帧、{i.incidents} 次首次事故，含 {int(i.same_step)} 次事故与到达同帧。'
           '原类别顺序为无事故未到达、无事故到达、事故未到达、事故且到达。取后两项概率之和 q，和该动作的原始事件标签逐帧计算。'
           '分母、事件数与原报告一致。','',
           '| 同帧预测 | 平均概率 | Brier | 场景区间 |',
           '|---|---:|---:|---:|']
    for term,mean,k in [('模型 q',i['mean'],'bs'),('恒报零',0.,'zero'),('恒报同批事故率',base,'constant')]:
        lines.append(f'| {term} | {mean:.5%} | {i[k]:.8f} | [{i[k+"_low"]:.8f}, {i[k+"_high"]:.8f}] |')
    lines+=['',f'模型减常数为 {ci(i,"bs_minus_constant",7)}，减恒零为 {ci(i,"bs_minus_zero",7)}。'
            '事故率常数使用同批标签，仅作描述。每次重抽都按总帧数重算发生率 p、常数 Brier p(1−p) 与技能分数 1−BS(q)/[p(1−p)]。'
            f'AP 为 {i.ap:.3%} [{i.ap_low:.3%}, {i.ap_high:.3%}]，约为发生率的 {i.ap/base:.1f} 倍，采用同分合并的阶梯式平均精度。','',
            '| 帧类别 | 数量 | 平方误差和 | 除以全部帧 | 类内均值 | 相对常数的贡献差 |',
            '|---|---:|---:|---:|---:|---:|',
            f'| 事故，(1−q)² | {i.incidents} | {i.pos_sum:.5f} | {i.pos_bs:.9f} | {i.pos_within:.8f} | {plus:+.9f} |',
            f'| 未事故，q² | {i.negative:,} | {i.neg_sum:.5f} | {i.neg_bs:.9f} | {i.neg_within:.8f} | {minus:+.9f} |','',
            f'两类贡献和为 {i.pos_bs+i.neg_bs:.9f}。最高 1% 向上取整为 {top.frames} 帧，含 {top.incidents} 次事故和 {top.negative} 帧当步未事故。'
            f'这组平均预测 {top["mean"]:.2%}，实测 {top.rate:.2%}，负例平方误差和 {top.neg_sum:.4f}，折合总体 Brier 的 {top.neg_per_all:.8f}，'
            f'占全部负例误差 {top.neg_share:.2%}。其余帧中仍有 {i.incidents-top.incidents} 次事故。'
            '当步标签会惩罚提前预警，需要与后续是否出事故分开解释。','',
            '### 初距分层与等频箱','',
            '| 初距 | 事故 / 帧 | 平均预测 | 发生率 | Brier | 常数 Brier | 技能分数 | AP |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for _,r in instant[instant.kind=='initial_distance'].iterrows():
        lines.append(f'| {r.label} m | {r.incidents} / {r.frames:,} | {r["mean"]:.4%} | {r.rate:.4%} | {r.bs:.7f} | {r.constant:.7f} | {r.skill:.1%} | {r.ap:.2%} |')
    lines+=['','按 q 从高到低稳定排序后等分十箱。同分保持原始帧顺序，每箱约 7,062 帧。','',
            '| 箱序 | 事故 / 帧 | 平均 q | 实际率 | 负例平方误差和 |','|---|---:|---:|---:|---:|']
    for _,r in instant[instant.kind=='decile_high_first'].iterrows():
        lines.append(f'| {r.label} | {r.incidents} / {r.frames:,} | {r["mean"]:.4g} | {r.rate:.4%} | {r.neg_sum:.4g} |')
    lines+=['','### 首次事故对齐','',
            '以下按未来首次事件类型分组，单元格为目标帧数和平均 q。q 始终是碰撞或出界的合并概率。起步不够早的车没有相应提前帧。'
            '窗口仅用于定位，不能估计总体校准。','',
            '| 提前步数 | 全部 | 首次碰撞 | 首次出界 |','|---|---:|---:|---:|']
    for lead in ('4-6','3-3','2-2','1-1','0-0'):
        sl=instant[instant.label==lead].set_index('kind')
        lines.append('| '+('4–6' if lead=='4-6' else lead[0])+' | '+' | '.join(f'{sl.loc[key,"frames"]} / {sl.loc[key,"mean"]:.2%}' for key in ('lead_all','lead_collision','lead_offroad'))+' |')
    lines+=['','整体平均 q 在事故前已经抬升，最高点在事故动作。事故后的状态按要求屏蔽，因此不能检查事故之后是否有更晚的峰值。','',
            '## 2　用同一辆车的首帧预测完整首生事故','',
            '首生事故是从首动作到真实首生结束的碰撞或出界并集，和上节当步事故的标签及分母都不同。'
            '从已核验的 V9-D 公共观测按场景和轨迹号只恢复第零帧，首动作使用被测组实际归档值，后续三步取预测隐状态上的确定性 Actor 均值。'
            '没有输入真实后续动作或终止。联合事件概率、原解析时钟及在线 P 五成员均值全程冻结。','',
            '令 w₀=1，qⱼ=cⱼ+bⱼ，sⱼ=nⱼ×aliveⱼ₊₁，wⱼ₊₁=wⱼsⱼ。J0=P₀，J1=q₀+w₁P₁，J3=q₀+w₁q₁+w₂q₂+w₃P₃。'
            'J2 仅用来分解相邻步长。所有截止点共用一条想象轨迹，时限耗尽后不计尾值。下表 **正差有利于 H1，负差有利于 H3**。','',
            '| 节点 | 事故 / 车 | J0 均值 / Brier / AP | J1 均值 / Brier / AP | J3 均值 / Brier / AP | BS(J3)−BS(J1) 与区间 |',
            '|---|---:|---:|---:|---:|---:|']
    for _,r in allc.iterrows():
        stats=' | '.join(f'{r[x+"_mean"]:.2%} / {r[x+"_bs"]:.6f} / {r[x+"_ap"]:.3f}' for x in ['J0','J1','J3'])
        lines.append(f'| {name(r)} | {r.incidents} / {r.vehicles:,} | {stats} | {ci(r,"bs3_minus_1")} |')
    lines+=['',f'D1 100K、200K 的主差区间均含零。D1 300K 的 J3 相对 J0 为 {ci(main,"bs3_minus_0")}，这个比较仍不能确定优劣。'
            '首帧风险分数与本轮确定性闭环结局可直接配对，训练时的随机策略、偏好和访问分布另有差异。','',
            '![首帧校准](calibration.png)','',
            f'每车首动作逐分量最大绝对差要求 <0.002，联合读出 <0.001。全部节点中最大实测偏差分别为 {allc.actor_max.max():.3g} 和 {allc.joint_max.max():.3g}。'
            f'未通过首动作比对共 {allc.bad_actions.sum():.0f} 辆次，任一核验未通过 {allc.mismatch.sum():.0f} 辆次，剔除对主差的最大绝对影响 {allc.influence_exclusion.abs().max():.3g}。'
            '各节点数量、对应事故数及校准箱分母见 first_risk.csv。','',
            '### 近邻与初距','',
            '首帧局部坐标中，取宽度为正的周车，中心距最小值 ≤15 米为近邻。非近邻包括没有有效周车的起点。25–50 米含下界，不含上界。'
            '各子组仍从原 256 个场景联合重抽，按抽中的组内车辆数重算。每格为事故数 / 车数及 BS(J3)−BS(J1)。','',
            '| 节点 | 近邻 | 非近邻 | 25–50 米 | 其余车辆 |','|---|---:|---:|---:|---:|']
    for (g,k),df in cohorts.groupby(['model','step'],sort=False):
        df=df.set_index('scope')
        lines.append('| '+label(g,k)+' | '+' | '.join(f'{df.loc[x,"incidents"]}/{df.loc[x,"vehicles"]}　{ci(df.loc[x],"bs3_minus_1",5)}' for x in ('near','far','25-50','other'))+' |')
    lines+=['','### 是哪段展开改变了风险','',
            '令 δⱼ=qⱼ+sⱼPⱼ₊₁−Pⱼ。J3−J1=w₁δ₁+w₂δ₂，每个起点的加和恒等式已核验，'
            f'最大绝对偏差 {allc.identity_max.max():.3g}。前两列分别列有符号均值和绝对均值。抵消比例为 1−Σ|u+v|/Σ(|u|+|v|)，u、v 对应这两项。','',
            '| 节点 | w₁δ₁ | w₂δ₂ | 异号数 / 分母 | 抵消 | BS(J2)−BS(J1) | BS(J3)−BS(J2) |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for _,r in allc.iterrows():
        lines.append(f'| {name(r)} | {r.term1:+.5f} / {r.abs1:.5f} | {r.term2:+.5f} / {r.abs2:.5f} | {r.opposite_n:.0f}/{r.vehicles} | {r.cancel:.2%} | {ci(r,"bs2_minus_1")} | {ci(r,"bs3_minus_2")} |')
    lines+=['','残差衡量相邻估值的变化，不能直接归因于动力学、即时读出或尾值中的某一个。'
            '上一份 M4 比较的是用日志动作向同一目标帧递推后，单个头的误差变化。这里从同一首帧起步，比较当前 Actor 的整段累计风险与尾值，两种差异允许方向不同。','',
            '下表按事后结局分组，分数差 J3−J1 以概率百分点列出。D1 300K 对安全到达车平均下调、对事故车平均上调，对无事故超时车也上调。后者增加了这一类的预测误差。','',
            '| 节点 | 结局 | 车数 | 均值 | P10 / 中位 / P90 | 上调辆数 |','|---|---|---:|---:|---:|---:|']
    for _,r in first[first.kind=='outcome'].iterrows():
        typ={'safe':'安全到达','incident':'事故','timeout':'无事故超时'}[r.scope]
        lines.append(f'| {name(r)} | {typ} | {r.vehicles} | {100*r.gap:+.3f} | {100*r.p10:+.3f} / {100*r["median"]:+.3f} / {100*r.p90:+.3f} | {r.positive_gap:.0f} |')
    lines+=['','## 3　保持原收益路径，比较风险梯度','',
            '沿用父目录 tail.py 的固定批次。每个检查点以 1213 为种子，从未覆写的完整首生中均匀抽至多 2,048 条。'
            '在其中取三批，每批 128 个全池、128 个近期窗口，每窗覆盖至多四个有效起点。D1 与原批次的索引、有效计数、无事故计数、风险、收益和梯度范数都做了核对。'
            'B1 先前没有对应的离线批次表，使用相同抽样协议。','',
            '起点隐状态断开，冻结网络更新，只对首动作和 Actor 参数求导。每批只采一次首动作、三步高斯噪声和收益 Q 成员。'
            '共享收益 H3、熵、RunningScale、PID 和在线独立 P。D 保留动力学跨步导数，B 仅在风险路径截断后继隐状态，两组均保留 w 导数与各步 Actor 参数导数。'
            '无事故掩码控制风险分子，分母为所有有效起点数，未按三步存活筛选。','',
            '总损失梯度包含原收益及熵的负梯度除以 (1+λ)，加上 λ/[(1+λ)b_P] 倍的风险梯度。'
            '以 H3 为分母，变化量为 ‖g₁−g₃‖/‖g₃‖。角度和相对量均先逐批计算。首动作拼接同批全部首动作，整网拼接全部 Actor 参数。'
            '这里测的是展开长度，原报告的换头角度不参与计算。','',
            '| 节点及路径 | 批 | λ | 无事故 / 有效 | 首动作风险 角度 / 变化 | 整网风险 角度 / 变化 | 首动作总损失 角度 / 变化 | 整网总损失 角度 / 变化 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for (g,k,batch),df in gg.groupby(['model','step','batch'],sort=False):
        df=df.set_index('space');r=df.loc['actor']
        pair=' | '.join(f'{df.loc[s,h+"_angle"]:.1f}° / {df.loc[s,h+"_relative"]:.1%}' for h in ('risk','loss') for s in ('action','actor'))
        lines.append(f'| {label(g,k)} {r.risk_path} | {batch:.0f} | {r.lambda_eff:.5f} | {r.clean:.0f} / {r.n} | {pair} |')
    lines+=['',f'D1 100K 的 λ 为零，两条总梯度逐元素相同。H3 和原公式风险值最大绝对差 {gg.reference_error.max():.3g}，'
            f'直接总梯度差与加权风险梯度差最大绝对偏差 {gg.direct_error.max():.3g}。'
            f'使用旧表相同的 FP32 分量合并与范数算法，D1 总梯度范数最大差 {gg.archived_norm_diff.abs().max():.3g}。'
            '新表的总梯度直接从损失求导，角度与范数用双精度归约。没有进行优化器更新，不能据此推断历史 Adam 位移或执行新策略后的事故率。','',
            '### 纵向饱和发生在哪些状态','',
            '固定集取确定性均值动作。虚拟批次取重参数化动作，三批按无事故有效位置合并。Replay 取已执行的归一化首动作，'
            '未来动作由该检查点的确定性 Actor 在模型内生成，比较完整 H1/H3 的首动作导数。日志行为的结局只用于标识窗口，不赋给替代动作。'
            '近零为各分量绝对值 ≤10⁻⁷，边界为 a≥0.99 或 a≤−0.99。','',
            '下表为 D1 300K。原始导数为 ∂J/∂a，变换后为 (1−a²)∂J/∂a。按每个轴拼接样本后计算二范数。'
            '贴边列顺序为正、负、合计。H1 与 H3 使用同一动作。其余节点和逐批 RMS、原始计数见 [gradients.csv](gradients.csv)。','',
            '| 来源 | 轴 | 动作数 | 贴边率 正 / 负 / 合计 | H1 范数 前→后 | H1 近零 前→后 | H3 范数 前→后 | H3 近零 前→后 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for scope,title in [('fixed_actor','确定性首帧'),('reparameterized','重参数化'),('pre_2_6_all','事故前 2–6 步'),('pre_2_6_matched','匹配后事故前'),('ordinary_matched','匹配普通状态')]:
        for axis,desc in [('long','纵向'),('steer','转向')]:
            part=dss[(dss.scope==scope)&(dss.axis==axis)]
            if not len(part):continue
            pairs=[]
            for h in ('H1','H3'):
                q=pooled(part[part.horizon==h])
                pairs.append(f'{q["raw"]:.5f} → {q["pre"]:.5f} | {q["raw_tiny"]:.1%} → {q["pre_tiny"]:.1%}')
            lines.append(f'| {title} | {desc} | {q["n"]:,} | {q["pos"]/q["n"]:.1%} / {q["neg"]/q["n"]:.1%} / {q["sat"]:.1%} | '+' | '.join(pairs)+' |')
    lines+=['',f'D1 300K 重参数化样本中，H3 的纵向范数在乘 tanh 导数后保留 {act["retained"]:.1%}，转向保留 {st["retained"]:.1%}。'
            '这一比例衡量单个动作分量的局部压缩，整网还接收后续动作等路径的梯度。','',
            'Replay 按首个事故动作向前取 2–6 个动作，控制组取无事故首生中的普通帧。按初距 10 米、剩余 5 步、有符号速度 2 m/s 分格，格内固定随机一对一不放回。'
            '事件标签在动作前行的下一行，已核对环形边界、episode、时钟与真实结束。','',
            '| 节点 | 匹配对 / 候选事故前帧 | 初距 m 两组 | 余步两组 | 速度 m/s 两组 | 纵向饱和两组 | H3 变换后纵向近零两组 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for (g,k),part in ss[(ss.horizon=='H3')&(ss.axis=='long')].groupby(['model','step'],sort=False):
        part=part.set_index('scope')
        if 'pre_2_6_matched' not in part.index: continue
        x=part.loc['pre_2_6_matched'];y=part.loc['ordinary_matched']
        lines.append(f'| {label(g,k)} | {x.n}/{x.pool:.0f} | {x.distance:.1f} / {y.distance:.1f} | {x.remaining:.1f} / {y.remaining:.1f} | {x.speed:.2f} / {y.speed:.2f} | {x.saturated:.1%} / {y.saturated:.1%} | {x.pretanh_tiny:.1%} / {y.pretanh_tiny:.1%} |')
    lines+=['','每格依次为事故前和匹配普通状态。D1 300K 两组纵向均高度饱和，事故前组变换后近零占比没有更高。'
            '饱和可能限制纵向调整，但没有证据显示它只在接近事故时出现，也无法从日志识别它对事故的因果贡献。','',
            '## 4　唯一建议与否定条件','',
            '**保留 H3，只做一个训练池内的当步事故概率校准检验。** D1 300K 高分帧明显高估、其余帧平均低估，同时 AP 高于发生率。'
            '这给出一个可证伪的方向，即保留排序，把极端概率向训练分布的发生率收缩。','',
            '拟议后续检验在每个训练种子内按训练地图预先隔离拟合组和检验组，并使用相同定义的真实首生决策帧。仅从拟合组计算发生率 p_train，'
            '只估一个收缩系数 α，令 q′=(1−α)q+α p_train，0≤α<1，α=0 为原模型。'
            '仅在风险积分中按原比例分配两类事故概率总和 q′ 与两类非事故概率总和 1−q′，由此重算 n 和生存权重。收益、尾值 P、时钟、动作变换和展开长度全部保持原样。','',
            '先在隔离的训练地图检验组复核当步 Brier 和完整 H3 首生 Brier，按地图配对。若当步没有优于原读出及同批常数，或完整 H3 变差，放弃该修正。'
            '结果不明确则保留原模型。即使通过，也只说明值得后续闭环验证。此次没有拟合参数、挑选验证车辆、修改 C_v12 或启动 C_v13。','',
            '## 复跑','',
            '在本目录执行 `./run.sh`。脚本以 nice 15、双线程、CPU mmap 运行，依次读取已有结束标记和独立存档的 D1 300K、100K、200K，再补已具备条件的 B/D 300K。'
            '三张小表按检查点落盘，已齐备的节点跳过。首帧校准图和本报告由这些表重建。仅补新数据可用 `./run.sh --data-only`。'
            '首轮判断针对 D1 与 B1，后到种子分列，原 C_v12 终点不变。']
    (OUT/'RISK_HORIZON_REVIEW.md').write_text('\n'.join(lines)+'\n')
