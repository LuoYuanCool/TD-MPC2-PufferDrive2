"""Render the audit from tables. No GPU or environment imports."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'history'
SETS=('fixed','independent','fresh')
NAME={'B':'B','D':'D','Dplus':'D+','D-B':'D−B'}
GRPS=('B','D','Dplus')
TRUTH=['safe_success','incident','dnf']


def table(h,lines):
    head=h.split('|')
    def row(vals):
        vals=list(vals)
        assert len(vals)==len(head)
        return '|'+'|'.join(str(v) for v in vals)+'|'
    return '\n'.join([row(head),row(['---']*len(head))]+[row(vals) for vals in lines])


def pct(x):
    return f'{100*x:.2f}'


def ci(q,k):
    y=q.loc[k]
    return f'{y.difference:+.2f} [{y.ci_low:+.2f}, {y.ci_high:+.2f}]'


def averagetable(df):
    rows=[]
    for k in [260000,300000]:
        for _,r in df[(df.start==k)].sort_values(['stop','group']).iterrows():
            name=f'{r.start//1000}–{r.stop//1000}K' if r.start!=r.stop else '300K'
            rows.append([name,NAME[r.group],*map(pct,[r.safe_success_rate,r.incident_rate,r.dnf_rate,
               r.collision_rate,r.offroad_rate,r.long_safe_rate,r.long_dnf_rate]),f'{r.average_speed:.2f}',f'{r.events_per_km:.3f}'])
    return table('固定集|组别|安全到达|事故|净超时|碰撞|出界|长途安全到达|长途净超时|m/s|事故段/km',rows)


def node_table(d):
    # signed change uses the previous checkpoint on the exact same roster
    rows=[]
    keys=['n_safe_success','n_incident','n_dnf','n_collision','n_offroad','long_safe','long_dnf','average_speed']
    for s in range(200000,300001,10000):
        for g in NAME:
            r=d.loc[(s,g)]
            def fmt(k):
                x=r[k]
                if g=='D-B':
                    return f'{x:+.2f}' if k=='average_speed' else f'{x:+.0f}'
                if s>200000:
                    change=x-d.loc[(s-10000,g),k]
                else:
                    code={'long_safe':'long_safe_rate','long_dnf':'long_dnf_rate','average_speed':'average_speed'}
                    col=code.get(k,k[2:]+'_rate')
                    change=r['delta10k_'+col]*(1 if k=='average_speed' else (r.long_n if k.startswith('long_') else r.n_vehicles))
                return f'{x:.2f} ({change:+.2f})' if k=='average_speed' else f'{x:.0f} ({change:+.0f})'
            rows.append([s//1000,NAME[g],*map(fmt,keys)])
    return table('K|组|安全到达|事故|净超时|碰撞|出界|长途安全到达|长途净超时|m/s',rows)


def train_table(d):
    rows=[]
    for s in range(200000,300001,10000):
        for g in GRPS:
            r=d.loc[(s,g)]
            rows.append([s//1000,NAME[g],f'{r.train_new_incident_rate:.2%} / {r.train_latest_2048_rate:.2%}',
                         f'{r.nominal_budget:.3%}',f'{r.pid_I:.4f}', f'{r.lambda_pid:.4f} / {r.lambda_eff_mean:.4f}',
                         f'{r.lambda_active:.1%}',f'{r.safety_temporal_applied:.5f} / {r.safety_if_full_increment:.5f}',
                         f'{r.sat_long:.1%} / {r.sat_steer:.1%}',f'{r.longitudinal_saturation_rate:.1%}',
                         f'{r.recent_long:.1%} / {r.recent_incident_life:.1%}'])
    return table('K|组|新车事故 / 近期 2048|预算|积分 I|末 PID / 均有效乘子|激活率|加权跨步实际 / 若全开|训练饱和纵 / 横|评估纵向饱和|近期长途 / 事故车',rows)


def transitions():
    t=pd.read_csv(ROOT/'transitions.csv')
    rows=[]
    t=t[(t.source=='B')&(t.destination=='D')]
    for c in (*SETS,'pooled'):
        for band in ('all','short','long'):
            s=t[(t.band==band)&(t.cohort==c)]
            x=s.pivot(index='old',columns='new',values='vehicles').loc[TRUTH,TRUTH].values
            rows.append([c,{'all':'全体','short':'<100 m','long':'≥100 m'}[band],x.sum(),
                *(' / '.join(map(str,y)) for y in x), f'{x[:,0].sum()-x[0].sum():+}'])
    return table('集合|初距|车数|B 安全到达 → D 三类|B 事故 → D 三类|B 净超时 → D 三类|安全到达净差',rows)


def endpoints():
    df=pd.read_csv(OUT/'archive_endpoints.csv').set_index(['cohort','group'])
    rows=[]
    for c in (*SETS,'pooled'):
        for g in GRPS:
            r=df.loc[(c,g)]
            rows.append([c,NAME[g],f'{r.n_safe_success:.0f}/{r.n_vehicles:.0f}',f'{r.n_incident:.0f}',
                         f'{r.n_dnf:.0f}',f'{r.n_collision:.0f}',f'{r.n_offroad:.0f}',f'{r.long_safe:.0f}/{r.long_n:.0f}',
                         f'{r.target_outside_safe:.0f}/{r.target_outside_n:.0f}',f'{r.distance_km:.2f}',
                         f'{r.average_speed:.2f}',f'{r.events_per_km:.2f}',f'{r.long_stationary_rate:.2%}'])
    return table('集合|组|安全到达|事故|净超时|碰撞|出界|长途安全到达|圈外指定车安全到达|总 km|m/s|事故段/km|长停',rows)


def trend_ci(df):
    out=[]
    for c in SETS:
        periods=[('single','300000')]
        if c=='fixed':
            periods=[('node_mean','260000,270000,280000,290000'),
                     ('node_mean','260000,270000,280000,290000,300000')]+periods
        for period,ns in periods:
            s=df[(df.cohort==c)&(df.period==period)&(df.nodes==ns)&(df.comparison=='D-B')].set_index('metric')
            label=f"{int(ns.split(',')[0])//1000}–{int(ns.split(',')[-1])//1000}K" if ',' in ns else '300K'
            out.append([c,label,*[ci(s,k) for k in ('safe_success','incident','dnf','offroad','long_safe')]])
    return table('集合|节点|安全到达|事故|净超时|出界|长途安全到达',out)


def supplement():
    path=OUT/'adjacent.csv'
    if not path.exists(): return '两套历史复评的 280K 与 290K 待补齐，正式 300K 结果不变。'
    df=pd.read_csv(path).set_index(['group','cohort','step'])
    rows=[]
    for c in SETS:
        for n in (280000,290000,300000):
            if not all((g,c,n) in df.index for g in ('B','D')): continue
            x,y=(df.loc[g,c,n] for g in ('B','D'))
            summary=lambda m:f'{m.n_safe_success:.0f} / {m.n_incident:.0f} / {m.n_dnf:.0f}'
            rows.append([c,n//1000,summary(x),summary(y),
                         f'{x.n_offroad:.0f} / {y.n_offroad:.0f}', f'{x.long_safe:.0f} / {y.long_safe:.0f}',
                         f'{100*(y.long_safe_rate-x.long_safe_rate):+.2f}',f'{100*(y.offroad_rate-x.offroad_rate):+.2f}'])
    n=(len(df)-10)*256 if len(df)>=10 else 0
    return f"""补评共 {n:,} 个场景回合。GPU 型号与原配置的 NVIDIA RTX PRO 6000 Blackwell 一致。原评估表未单记物理卡序列号，复核同节点权重路径、最高 FP32 精度、TF32 关闭和种子一致。固定集和 300K 沿用原节点。三类依次为安全到达、事故、无事故超时。人数按各自名单，差值为百分点。

{table('集合|K|B 三类|D 三类|出界 B / D|长途安全到达 B / D|D−B 长途成功|D−B 出界',rows)}

在两套复评中，D 的 280K 长途安全到达率均比 B 低 20 个百分点以上，290K 差距缩小且仍为负，300K 转为正差，同时任意出界率高于 B。相邻快照的方向翻转在三套场景中一致，支持节点敏感性，不能证明跨训练种子稳定或周期振荡。[相邻复评明细](history/adjacent.csv)。"""


def ordering():
    if not (OUT/'first_counts.csv').is_file(): return '正在复用原 Actor 补齐逐帧先后，不以任意出界代替首事故出界。'
    s=pd.read_csv(OUT/'first_counts.csv').set_index(['cohort','group'])
    rows=[]
    for c in (*SETS,'pooled'):
        for g in GRPS:
            x=s.loc[c,g]
            rows.append([c,NAME[g],x.incident,x.collision_only,x.offroad_only,x.col_then_off,x.off_then_col,
                         x.first_collision,x.first_offroad,x.same_native,x.unknown,x.first_geom_dual,x.any_geom_dual])
    q=pd.read_csv(OUT/'new_offroad_overlap.csv')
    v=[[r.cohort,'首事故' if r.mode=='first_offroad' else '任意',r.added_D,r.added_Dplus,r.lost_D,r.lost_Dplus,
        r.only_D,r.only_Dplus,r.intersection,r.union,f'{r.jaccard:.2%}'] for r in q.itertuples()]
    switches=pd.read_csv(OUT/'first_switches.csv')
    switches=switches[(switches.band=='all')&(switches.cohort=='pooled')&(switches.source=='B')&(switches.destination=='D')]
    mat=switches.pivot(index='source_event',columns='destination_event',values='vehicles').values
    cp=pd.read_csv(OUT/'paired_history.csv')
    q=cp[(cp.period=='first_order')&(cp.comparison=='D-B')].set_index(['cohort','metric'])
    intervals=[[c,*[ci(q.loc[c],k) for k in ['first_offroad','first_collision','designated_outside_safe']]] for c in SETS]
    b=s.loc['pooled','B']
    d=s.loc['pooled','D']
    return f"""原生逐车每帧至多一个事故类，碰撞优先。原生同帧双类为零受编码限制。几何双命中用相同 Classic 动作推进的车体与道路边线相交、且原生标记碰撞单独核对，保留原生事故分类。最后两列为首事故帧与任意帧的几何双命中车数。重置事故位不带入首生。

{table('集合|组|事故|仅碰撞|仅出界|先撞后出|先出后撞|首碰|首出|同帧双类|未知|首帧双命中|任意双命中',rows)}

B 和 D 均有 27 辆两类事故车。仅据任意出界无法从 +61 至 +115 辆之间定点。逐帧确认首事故为出界从 {b.first_offroad} 增至 {d.first_offroad} 辆，净增 {d.first_offroad-b.first_offroad} 辆。任意出界净增 {d.offroad-b.offroad} 辆。[逐车顺序](first_events.csv)记录原生首事故类型和两类首次触发序号，未出现为 −1。原生事件 0、1、2 依次对应无事故、碰撞、出界。

D−B 在 300K 的场景配对差和 95% 区间，单位为百分点。

{table('集合|首出界|首碰撞|圈外指定车安全到达',intervals)}

B→D 的首事故类型中，碰撞转出界 {mat[1,2]} 辆，出界转碰撞 {mat[2,1]} 辆，无事故转首事故出界 {mat[0,2]} 辆，首事故出界转无事故 {mat[2,0]} 辆。无事故含安全到达和净超时。[三类首事故转移](history/first_switches.csv)按集合和初距分层。

### 相对 B 的新增出界

每种口径分别减去同一身份的 B 对应事件集合。“移出”两列为 B 有该事件而对照组没有的车数。交并比为两组新增名单的交集数除以并集数。

{table('集合|口径|D 新增|D+ 新增|D 移出|D+ 移出|仅 D 新增|仅 D+ 新增|交集|并集|交并比',v)}

[出界重叠明细](history/new_offroad_overlap.csv)"""


def context():
    path=OUT/'new_offroad_summary.csv'
    if not path.exists(): return ''
    z=pd.read_csv(path).set_index(['mode','group','case'])
    rows=[]
    examples=[]
    for kind in ('first_offroad','offroad'):
        mode={'first_offroad':'首次','offroad':'任意'}[kind]
        for g in ('D','Dplus'):
            t=z.loc[kind,g,'all']
            examples.append([mode,NAME[g],int(t.n),int(t.n_previous_collision),int(t.n_early),int(t.n_b_ended_early),
                             int(t.n_b_incident_by_t),int(t.n_reset_incident),int(t.n_initial_critical),int(t.n_missing_initial_margin),
                             f'{int(t.n_known_speed)} / {int(t.n_known_speed_near)}',int(t.n_speed_outlier),int(t.n_return),int(t.n_return_overlap)])
            if kind!='first_offroad': continue
            for case in ('same_tick','non_special','turn','both_new','single_new'):
                r=z.loc[kind,g,case]
                def val(k,s=2):
                    x,y=r['B_'+k+'_mean'],r[k+'_mean']
                    return '—' if np.isnan(x+y) else f'{x:.{s}f} / {y:.{s}f}'
                labels=dict(same_tick='同帧',non_special='排特殊',turn='有弯',both_new='共同新增',single_new='单组新增')
                rows.append([NAME[g],labels[case],int(r.n),val('speed_minus5'),val('v_t'),val('steer_minus5'),
                             val('steer_lead',1),val('margin_minus5'),val('margin_t'),val('curvature_max',3),val('neighbors_minus5',1)])
    change=[]
    for g in ('D','Dplus'):
        x=z.loc['first_offroad',g,'same_tick']
        change.append([NAME[g],f"{x.speed_minus5_higher:.0f}/{x.speed_minus5_pairs:.0f}",
            f"{x.margin_minus5_delta_mean:+.2f}",f"{x.turn_v_delta_mean:+.2f} ({x.turn_v_pairs:.0f})",
            f"{x.turn_steer_delay_s_delta_mean:+.2f} ({x.turn_steer_delay_s_pairs:.0f})",
            f"{x.steer_lead_delta_mean:+.2f} ({x.steer_lead_pairs:.0f})",
            f"{x.neighbors_minus5_delta_mean:+.2f}"])
    return f"""## 出界前局部驾驶

按新增组首次触发出界的动作 t 对齐 B 的同一绝对时刻。特殊标签可重叠。历史不足指 t < 10，初始临界为初始车身距可见边线 ≤0.5 m，缺边线单列。异常地图按验收时速度跳变清单，分别列任意时刻和局部窗口内含此类背景帧的场景对应车辆数，另列前 1 秒内速度超过 40 m/s 的高速车。回场按 t−10 至 t 同一场景有背景重新出现，重叠要求本车与回场对象实际重叠。该标签不单独证明事故原因。

{table('口径|组|新增|已先撞|历史不足|B 已结束|B 已事故|初始事故|临界|初距未知|异常地图 / 同窗|高速|回场|重叠',examples)}

下表为 B / 新增组的均值。每车仅保留首次事故是出界的新增病例，且 t≥10、B 到 t 仍有动作且截至 t 无事故。每组第 2 行再排除初始临界、重置事故、异常地图、高速和背景回场。转向为绝对转角，单位 rad，提前量按 t−10 至 t 内首次达到 0.10 rad 的动作距离 t 的帧数，仅计达到阈值的车辆。余量为动作前车身至近邻道路边线距离，单位 m，未检出边线不补值。曲率为前瞻 10 m 的原车道匹配代理值，取窗口内最大值，单位 1/m，未匹配时按 0。至少一次 ≥0.01 记有弯。密度为 15 m 内其他有效参与者数。两个策略可在 t 之前已走到不同位置，差值只描述所选病例。不能据此单独归因给速度、转向或 D+ 监督。

{table('对照|子集|配对车|速度 t−5|速度 t|转角 t−5|转向提前帧|余量 t−5|余量 t|曲率|邻车 t−5',rows)}

下表单独按双方都可计算的车取配对差，括号中为配对数。入弯代理时点取前 1 秒窗口内首次可见曲率 ≥0.01 的帧。转向相对延迟指首次转向时间减去该时点，正差表示新增组较迟。已在转弯的车辆只能定位到窗口左界。

{table('相对 B|t−5 更快|t−5 余量差 m|入弯速度差 m/s|转向相对延迟差 s|转向提前帧差|邻车数差',change)}

D 和 D+ 相对 B 的新增首出界车中，只有 32 辆共同出现。两组在出界前 0.5 秒的同车对照里边界余量均少约 0.6 m。D 的提速更明显，D+ 的平均速度差小得多。相对入弯的转向延迟差方向不一致，邻车数均值也未增加。结合回场重叠为零的记录，现有数据不足以把两组出界统一归因于过快、晚转向或回场碰撞。

[逐车同帧测量](history/new_offroad_vehicles.csv)及[分层均值、中位数、有效分母与配对差](history/new_offroad_summary.csv)另列入弯代理帧车速、转向时点、角度变化和边界余量。"""


def main():
    t=pd.read_csv(ROOT/'node_metrics.csv').set_index(['step','group'])
    r=pd.read_csv(OUT/'node_ranges.csv')
    b=pd.read_csv(OUT/'paired_history.csv',dtype={'nodes':str})
    text=f"""# 机动车第一轮历史核查 · Seed 1

固定集 300K，D 比 B 多 19 辆长途无事故到达，也多 32 辆发生过出界的车。此前四个节点平均，两个差值均反向。原终点和邻近节点要一起看。

## 训练时钟与身份

逐个核对 B、D、D+ 的 190K 至 300K 共 36 份轻量模型，覆盖 200K 开始的每个 10K 比较和相邻前值。模型、读出、对应学习曲线的更新计数与评估记录一致。来源为 `pilot_01`，Seed 1，评估种子 20261119，全车同组默认确定性 Actor。三组均开启收益跨步，B 截断风险跨步，D 和 D+ 开启。D+ 另改事件读出监督。训练采集为随机 Actor 与混合偏好，自身训练轨迹的近期反馈不能当作固定集验证值。

按清单中的场景 ID 与轨迹 ID 验证车槽、初距、目标车和圈外起步身份。固定集 256 场、1,462 辆，长途 271 辆，圈外指定车 224 辆。每项为绝对值，括号是相较前 10K 的变化，首行参照 190K。D−B 用同节点人数或速度差。表中“安全到达”均指首生无碰撞无出界到达，“净超时”指未到达、无碰撞且无出界。

{node_table(t)}

## 固定集分段

每个节点等权。率为 %，差为百分点。末五点均值逐项与原表核验。[完整节点](node_metrics.csv)含各指标、相邻变化、训练侧附表及同节点 D−B，率以 0 至 1 存储。[分段均值](history/node_ranges.csv)单列。

{averagetable(r)}

- 230K 至 240K，D 长途安全到达已从 261 降至 226，之后 260K 回到 252。270K 至 280K 从 241 降为 189，长途净超时由 10 增至 75。全车净超时同增 65 辆，增量恰好都在长途。290K 长途安全到达回升 54 辆，出界由 46 降至 33。300K 长途再增 11 辆，出界增至 69。
- B 的长途从 260K 的 235 连升至 290K 的 259，到 300K 回落到 235。同期末段均速 13.05 降至 11.45 m/s，出界从 68 降到 37，碰撞从 73 增至 99。两组反向变化共同使 D−B 在 290K 到 300K 之间的长途安全到达差从 −16 辆变为 +19 辆，出界差从 −35 辆变为 +32 辆。
- D+ 长途安全到达从 260K 的 256 降至 280K 的 234，290K、300K 为 235、234。出界数 260K 至 270K 从 25 增至 96，300K 为 61。其监督和实测读出见 [D+ 复核](dplus_check.md)。

### 同场景配对差

按场景整组重采样 20,000 次，固定 20261119，保留场景内所有车和节点，共用抽样权重，逐次重算分母。D−B 单位为百分点，方括号为 95% 百分位区间。300K 与原配对文件一致。单个 Seed、已查看场景的区间不能代替跨种子结果。[配对完整明细](history/paired_history.csv)含相邻节点和分层差。

{trend_ci(b)}

## 训练反馈和动作

每 10K 窗口新完成首生的事故率 / 节点最近 2,048 辆事故率。名义预算为当前归一化预算乘 154/2048。末 PID 是最后有效反馈的原始输出，平均有效乘子和激活率来自累计计数差，覆盖全部一万次更新。跨步列为每 2K 一次、每窗五批的加权风险梯度增量范数均值，B 的“若全开”只作离线参照。训练饱和率来自当前采集时钟内已在 300K 前完整入池的真实动作，剔除占位行，在途首生未补值。纵向和转向各按绝对归一化动作 >0.95 统计。评估纵向率来自原确定性逐车数据。

每组从 100K 父断点的采样随机状态与各自入池顺序重建 Replay 抽样。每个 10K 窗口覆盖近期池与全池各 128 万次三步抽样。近期为最新 20 万行，按实际抽中次数计长途和首生最终有过事故的车辆比例，后者与三步内发生事故的窗口比例分开。[Replay 构成](history/replay.csv)同时给出两池重叠、事故后起点及窗口内事故比例。

{train_table(t)}

D 的 280K、290K、300K 窗口平均有效乘子依次为 0.0352、0.0383、0.0507，积分 0.0332、0.0356、0.0387，均持续激活。同期加权跨步增量 0.01052、0.01097、0.01153，未见与验证曲线等幅跳变。B 在这三个窗口的训练纵向饱和约 88%，确定性验证从 85.57% 降至 68.88%。D 的 300K 新完成训练事故率约 7.06%，近期反馈 8.40%，确定性固定集事故率 9.44%。三者对应不同时间窗和驾驶分布。数据不能确定 PID 振荡或某次更新引起了变化。

## 280K 与 290K 补评

{supplement()}

## 300K 三套首生

按集合、场景和轨迹配对。三套合并按车等权，仅作描述。事故段/km 用两类事件段总数除以里程。长停为速度不足 0.5 m/s 连续至少 3 秒。

{endpoints()}

圈外指定车安全到达 B 632/736，D 625/736，D+ 603/736。B 到 D 的全车增量为 +40，圈外指定车为 −7。分母和方向均不同。

### 三类结局

每格三个数依次对应 D 的安全到达、事故、净超时。每行三个来源格共同给出完整 3×3 人数。所有组对见 [转移表](transitions.csv)。

{transitions()}

B→D 中，事故转安全到达 160，安全到达转事故 190，净超时转安全到达 104，安全到达转净超时 34。事故与净超时互转各 34。长途净增 56，中短途净减 16。合并事故车增 30，净超时车减 70。

## 出界事件先后

{ordering()}

{context()}

## 只读复算

在本目录设 `export CUDA_VISIBLE_DEVICES=''`。依次用 `./run.sh` 执行 `history_replay.py`、`history_dplus.py`、`history_nodes.py`、`history_frames.py`、`history_boot.py`、`history_timeline.py`。逐帧归因及补评读取已完成的 A 轨道，不启动训练或环境仿真。
"""
    (ROOT/'timeline.md').write_text(text)


if __name__=='__main__':
    main()
