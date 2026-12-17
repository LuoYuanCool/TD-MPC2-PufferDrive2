"""Summarize distinct scene objects separately from repeated policy runs."""
from setup_m4 import *
from stats_m4 import save

def environment(gs,v,table,labels):
    label={**labels,'training_pool':'训练池'}
    cohorts=list(label)
    read=lambda f:pd.read_csv(OUT/(f+'.csv'),dtype={'scenario_id':str})
    inv=read('inventory').set_index(['cohort','role'])
    x=read('environment_summary')
    car=read('environment_cars')
    replay=read('replay_check')
    uid=['cohort','group','arm']
    assert len(x)==len(gs)*6 and not x.duplicated(uid).any()
    assert set(x.group)==set(replay.group)==set(gs)
    assert not car.duplicated(uid+KEY).any() and len(car)==2*len(v)
    for arm in ('O0','O1'):
        a=car[car.arm==arm].set_index(['cohort','group']+KEY).sort_index()
        b=v.set_index(['cohort','group']+KEY).sort_index()
        for k in ['ego_type','episode_length','incident','safe_success','success']:
            assert (a[k]==b[arm+'_'+k]).all()
        assert x.loc[x.arm==arm,'frames'].sum()==a.episode_length.sum()
    assert car.groupby(KEY).pre_event.nunique().max()==1
    init=car.drop_duplicates(KEY)
    assert len(init)==5336
    raw=inv.xs('raw',level=1).loc[list(COHORTS)].sum()
    rep=inv.xs('replay',level=1).loc[list(COHORTS)].sum()
    ctrl=inv.xs('controlled',level=1).loc[list(COHORTS)].sum()
    train=inv.loc['training_pool','replay']
    assert rep.missing_return_ticks==rep.returned_ticks and rep.permanent==rep.returning_tracks
    k=x.sum(numeric_only=True)
    missed=read('missing_actual')
    assert len(missed)==k.raw_missing_track_ticks and not missed.duplicated(uid+KEY+['tick']).any()
    cases=read('environment_examples')
    assert (cases.missing50>0).sum()==k.missing50_frames
    assert (cases.heading_flip==1).sum()==k.flips
    assert (cases.edge_miss==True).sum()==k.edge_miss
    unique=missed.drop_duplicates(KEY+['tick'])
    per_track=unique.groupby(KEY).agg(first_missing=('tick','min'),last_missing=('tick','max'),absences=('tick','size')).reset_index()
    assert per_track.first_missing.equals(unique.groupby(KEY).first_return.min().reset_index().first_return)
    save(per_track,'missing_distinct.csv')
    initial=init[init.pre_event>0]
    save(car[car.pre_event>0],'initial_cases.csv')
    save(cases[cases.all_hits>cases.native_hits],'edge_cases.csv')
    save(cases[cases.heading_flip==1],'motion_cases.csv')
    L=[];add=L.append
    add('# M4　六项环境核验\n')
    add(f'本轮使用 {"、".join(gs)} @300K。原始地图按对象去重，实际闭环按模型和观测版本各自统计，正式 Replay 只取已结束的 300K 断点。核验全程保持物理状态、交通参与名单及标签规则不变。\n')
    add('## 1　回放实体消失后是否回场\n')
    add(f'**确认永久缺席至该场景结束。** 三套清单共 {int(raw.tracks):,} 条原始对象轨迹，原生选中的回放实体 {int(rep.tracks):,} 个。其中 {int(rep.returning_tracks):,} 个（{100*rep.returning_tracks/rep.tracks:.2f}%）经历有效→无效→再有效，分布于 {int(rep.returning_scenes)} 个场景。首次恢复后所有有效时刻共 {int(rep.returned_ticks):,} 个，缺席 {int(rep.missing_return_ticks):,} 个。训练池另有 {int(train.returning_tracks):,} 个这样的对象。\n')
    add('独立扫描原始二进制地图的时刻 0–90，按原生初始化顺序和上限重建名单。表中“晚有效”指首帧无效且后来有效，未按此现象推定它们应当入场。回放分母限定为已入场且标为 expert 的非受控对象。真正静态、受控和未选对象另列在 [原始清单汇总](inventory.csv)。')
    table(L,'场景集 原始对象 晚有效 入场回放 曾中断 恢复对象 恢复段 恢复后有效时刻 其中缺席 缺席至结束对象',[
        [label[c],int(inv.loc[c,'raw'].tracks),int(inv.loc[c,'raw'].initial_invalid_later_valid),*map(int,[z.tracks,z.has_gap,z.returning_tracks,z.segments,z.returned_ticks,z.missing_return_ticks,z.permanent])]
        for c in cohorts for z in [inv.loc[c,'replay']]])
    add('原生 move_expert 在轨迹无效时把位置设为 INVALID_POSITION。下一步 c_step 在调用 move_expert 前跳过这个位置，断点后无法重新进入更新路径。全时域核验在独立实体副本上运行同一跳过条件和原生推进函数。它只用于核验，不向闭环输入提供前史或未来位置。\n')
    add(f'**实际复现。** 将各臂保存的全体动作逐步送入另一份私有原生记录器，首生 {int(k.frames):,} 帧的身份、事件、到达、时限、速度、里程及 DDR 终点奖励均与闭环匹配。每个决策前直接比较原始轨迹有效位和当前实体位置，包含已落在无效位置的对象。所有实际缺席均关联到原始名单的恢复时刻或之后。按场景、轨迹、时刻跨所有运行去重后，实际覆盖 {len(per_track):,} 个缺席对象的 {len(unique):,} 个有效时刻。原始全时域还包含场景提前结束后的轨迹和末帧。\n')
    add('下面用缺席者应在的同帧坐标与当前受控对象的中心距离计数。50 m 是邻车范围，15 m 是近距筛选。每个受控首生每步至多计一次。近距不代表必然碰撞，未估计恢复对象后的反事实驾驶结局。')
    z=x.set_index(uid)
    cells=lambda c,g,k:'→'.join(f'{int(z.loc[c,g,r][k]):,}' for r in ['O0','O1'])
    table(L,'场景集/模型 缺席对象O0→O1 缺席对象时刻 50m内首生数 50m内决策帧 15m内首生数 15m内决策帧',[
        [label[c]+' '+g,*[cells(c,g,q) for q in ('missing_tracks','raw_missing_track_ticks','missing50_cars','missing50_frames','missing15_cars','missing15_frames')]] for c in COHORTS for g in gs])
    add('原始逐对象记录按角色 0 未选、1 受控、2 静态、3 回放编码。'+' · '.join(f'[{label[c]}](inventory_{c}.csv)' for c in cohorts)+'。另见 [实际缺席逐时刻](missing_actual.csv) 和 [去重对象](missing_distinct.csv)。\n')
    # Missing tracks never entered the actual model input. Keep their
    # same-frame, raw-track geometry and their speed strata entirely separate.
    assert missed.groupby(KEY+['tick']).speed_band.nunique().max()==1
    assert (x.raw_missing_track_ticks==x[['absent_no_pair','absent_still','absent_low','absent_fast']].sum(axis=1)).all()
    assert (cases.near_no_pair+cases.near_still+cases.near_low+cases.near_fast==cases.missing50).all()
    assert (cases.geometric_overlap>0).sum()==k.overlap_frames
    cnt=np.bincount(unique.speed_band,minlength=4)
    pairing=unique[unique.speed_band.ne(0)]
    moving=unique[unique.speed_band.ge(2)]
    save(cases[cases.geometric_overlap>0],'missing_geometry.csv')
    add('### 连续速度统计的盲区\n')
    add(f'在实际运行到的 {len(unique):,} 个去重缺席时刻中，再从原始轨迹按相邻帧判定。前一帧无效或跳变超限的有 {cnt[0]:,} 个，连续且位移为零的有 {cnt[1]:,} 个，0–1 m/s 开区间有 {cnt[2]:,} 个，≥1 m/s 有 {cnt[3]:,} 个。后两类合计 {len(moving):,} 个，来自 {len(moving.drop_duplicates(KEY)):,} 个对象。可计算的 {len(pairing):,} 对中，{pairing.native_vector_error.count():,} 对有同帧轨迹速度，最大矢量误差 {pairing.native_vector_error.max():.5g} m/s。这些记录全部缺席，均未被 O1 写入。原始轨迹差分只供独立核验，不会跨无效帧输入模型。\n')
    e=car[car.arm=='O0'].merge(v[['cohort','group',*KEY,'O0_full_frames','O0_exposed','O0_edit_frames']],on=['cohort','group',*KEY],validate='one_to_one')
    u=e[e.absent_moving_frames>0]
    add(f'在 O0 首生中，50 m 内出现过上述缺席移动对象的有 {len(u):,} 个模型内配对、{u.absent_moving_frames.sum():,} 个自车决策帧。其中 {sum(u.O0_full_frames==0):,} 个配对在实际观测中从未暴露于任何非零速率回放对象。保持原 O0 暴露分组不变。\n')
    add('![实际缺席的对象时刻与运动速度分层](absence.png)\n')
    add('下表只统计 O0。前两列为缺席移动对象的原始轨迹时刻，每场每个实体每步计一次。后两列为其 50 m 内的受控首生与决策，和实际可改槽分开列出。')
    table(L,'场景集/模型 缺席低速 缺席≥1m/s 实际可改槽 缺席移动对象附近首生 附近决策帧',[
        [label[c]+' '+g,*[int(z.loc[c,g,'O0'][key]) for key in ('absent_low','absent_fast')],int(v[(v.cohort==c)&(v.group==g)].O0_edit_slots.sum()),int(z.loc[c,g,'O0'].near_moving_cars),int(z.loc[c,g,'O0'].near_moving_frames)]
        for c in COHORTS for g in gs])
    add(f'另在决策前按原生 15 m 筛选、行人豁免与车身矩形相交规则，使用缺席对象的同帧参考姿态副本与当前受控对象比较。两臂全部运行共有 {int(k.overlap_frames):,} 个自车帧几何重叠，涉及 {int(k.overlap_cars):,} 次首生，去重后为 {len(cases[cases.geometric_overlap>0].drop_duplicates(KEY))} 个受控对象。仅作空间核验，不能推断恢复对象后会发生多少事故。见 [几何重叠](missing_geometry.csv) 和 [只读分层记录器](absence.h)。\n')
    absent_plot(unique)
    add('## 2　道路边线网格漏检\n')
    add('在运动后、原生判定前，用相同的车身矩形和 XY 线段相交函数核对两组候选。一组使用原生 25 格、至多 750 项的列表，另一组逐段检查全图 ROAD_EDGE，仅排除包围盒严格分离的段。沿用原生行人豁免、碰撞优先级。分别统计漏段、整帧所有相交段都漏掉、以及没有碰撞遮蔽的新增出界候选帧。未重算轨迹、奖励或正式结局。\n')
    add(f'真实闭环共有 {int(k.applicable):,} 个适用首生帧。全图相交 {int(k.edge_all_frames):,} 帧，原生候选相交 {int(k.edge_native_frames):,} 帧。候选超过 750 项的有 {int(k.crowded_frames):,} 帧。漏段 {int(k.missed_segments)} 次，其中自车网格无效 {int(k.outside_grid)}、中点远离 {int(k.far_mid)}、容量截断 {int(k.cap)}、其他 {int(k.other)}。整帧漏检 {int(k.edge_miss)} 帧，扣除同帧碰撞后剩 {int(k.edge_net)} 帧，涉及 {int(k.edge_net_cars)} 次首生，其中按原评估无事故到达 {int(k.safe_with_missed_edge)} 次。[漏段样例](edge_cases.csv) 为空时仅保留表头。\n')
    add('**构造反例。** 直接调用原生建网和事故判定。8 m 短边线正常报出界。48 m 边线穿过车身，中点距自车 20 m、相隔四格，原生漏检。另将相交短线放到候选第 752 位，原生仅取 750 项也漏检。两例全图均检出，证明存在漏检条件，出现频率只能依据真实轨迹。[三个原生用例](edge_probe.csv)\n')
    add('## 3　初始事故与终点奖励\n')
    bad=car[car.mismatch]
    add(f'去重到 {len(init):,} 个受控首生，重置即有事故 {len(initial)} 个，碰撞 {sum(initial.pre_event==1)} 个、出界 {sum(initial.pre_event==2)} 个。各次运行中重置事故位、初始观测事故位与 DDR 的初始 unsafe 一致。评估和首生监督从执行第一步动作后计事故，DDR 从重置时就保留事故。到达时 DDR 的终点分量等于按初距计算的幅度乘以全程未触发 unsafe 的指示。初距在目标半径内时幅度原本就是零。\n')
    add(f'按模型和版本累计 {int(k.initial_safe)} 次重置事故后仍按评估无事故到达，其中 {len(bad)} 次初距对应正幅度却拿到零终点分，去重为 {len(bad.drop_duplicates(KEY))} 个原始对象。')
    if len(bad):
        eg=bad.iloc[0]
        add(f'例如 {label[eg.cohort]} {eg.group} {eg.arm} 的 {eg.scenario_id} / {eg.track_id}，初距 {eg.initial_distance:.3f} m，重置事件 {int(eg.pre_event)}，之后 {eg.episode_length} 步没有事故，到达时模拟器奖励 {eg.native_reward:g}，按初距的 DDR 终点幅度 {eg.clean_nominal:g}，实际终点分量 {eg.ddr_goal:g}。全程奖励还含其他分量。')
    add('这是初始状态的统计口径差异，未改动任何标签。[全部重置事故](initial_cases.csv)\n')
    add('## 4　谁在接受共享 Actor 控制\n')
    add(f'三套评估合计 {int(ctrl.tracks):,} 个受控首生，其中原生类型为行人 {int(ctrl.pedestrians):,}（{100*ctrl.pedestrians/ctrl.tracks:.2f}%），骑行者 {int(ctrl.cyclists):,}（{100*ctrl.cyclists/ctrl.tracks:.2f}%），合计 {100*(ctrl.pedestrians+ctrl.cyclists)/ctrl.tracks:.2f}%。骑行者单列，行人不归入车辆。地图分母按原生控制名单去重，评估逐车和实际槽身份对齐。主结果保持完整名单。')
    table(L,'场景集 受控首生 机动车类型 行人 骑行者 行人及骑行者占比',[
        [label[c],*map(int,[z.tracks,z.vehicles,z.pedestrians,z.cyclists]),f'{100*(z.pedestrians+z.cyclists)/z.tracks:.2f}%'] for c in cohorts for z in [inv.loc[c,'controlled']]])
    by_type=car.groupby(['cohort','group','arm','ego_type']).agg(vehicles=('track_id','size'),frames=('episode_length','sum'),
        safe=('safe_success','sum'),incidents=('incident','sum'),flip_frames=('flip_frames','sum')).reset_index()
    save(by_type,'controlled_type.csv')
    add('各模型、版本和类型的 [首生、决策帧和结局计数](controlled_type.csv) 分开给出。训练池和实际采集的对象权重不同，后者见第 6 节。\n')
    add('## 5　极端运动学与有符号速度\n')
    flips=cases[cases.heading_flip==1]
    add(f'在 {int(k.motion_frames):,} 个可核验的 CLASSIC 动作中，正常加减速跨零 {int(k.zero_cross):,} 帧。另有 {int(k.flips):,} 帧因航向变化而反号，按场景与实体去重为 {len(flips.drop_duplicates(KEY))} 个受控对象。{int(k.flip_followups):,} 个反号帧有同一首生的下一步。全部 {int(k.verified_followups):,} 对可衔接步中，新朝向带符号速率与下一步原生起始值最大误差 {x.max_v_error.max():.5g} m/s。\n')
    add('原生 CLASSIC 在推进时用旧朝向和侧偏角 β 生成世界速度，再更新朝向。速度模长不变时，若 cos(β−Δ航向) < 0，用新朝向投影的速度会反号。该核验使用停车清零前的运动快照，和正常制动过零分别计数。DDR 使用推进前朝向确定符号。')
    if len(flips):
        eg=flips.iloc[0]
        add(f'例如 {label[eg.cohort]} {eg.group} {eg.arm} 的 {eg.scenario_id} / {eg.track_id}，原生类型码 {int(eg.ego_type)}，长度 {eg.length:.3f} m。第 {eg.tick} 步纵向动作 {eg.a_long:.3f}，转向 {eg.a_steer:.3f}，推进速率 {eg.v_clipped:+.3f} m/s，航向变化 {eg.yaw_delta:.3f} rad，新朝向速率 {eg.v_new_heading:+.3f} m/s，下一步起始 {eg.next_v0:+.3f} m/s。')
    scan=read('motion_probe')
    add(f'\n另用原生单步函数扫描 −100 至 100 m/s、7 个长度、3 档纵向和 21 档转向。{len(scan):,} 个构造输入中 {int(scan.heading_flip.sum()):,} 个反号，逐点符合投影判据。构造输入没有按驾驶频率加权。[原生单步扫描](motion_probe.csv) · [实际反号](motion_cases.csv)\n')
    add('以下按清单与观测臂汇总，同一场景在不同模型下重复计数。')
    table(L,'清单/臂 首生帧 全图相交帧 漏段 整帧漏检 初始事故 正幅度未给 反号帧 反号后续帧',[
        [label[c]+' '+arm,*[f'{int(q[col]):,}' for col in ['frames','edge_all_frames','missed_segments','edge_miss','initial','mismatch','flips','flip_followups']]]
        for c in COHORTS for arm in ['O0','O1'] for q in [x[(x.arm==arm)&(x.cohort==c)].sum(numeric_only=True)]])
    add('## 6　正式 Replay 采集、监督与奖励对齐\n')
    y=replay.sum(numeric_only=True)
    add(f'正式训练日志累计 {int(y.episodes_total):,} 条提交首生。回查仍完整留存的 {int(y.complete_lives):,} 条、{int(y.complete_transitions):,} 个转移。按日志的地图、受控槽与轨迹 ID 对照原始名单，按 replay_episode 和世界步对齐断点。对全部留存完整轨迹核对动作、前后自车状态、事件、奖励、成本、时钟、clean 与终止。另按每个模型 256 条完整首生核对完整观测及真实任务函数和批次格式。\n')
    table(L,'模型 提交首生 行人 骑行者 合计占比 FIFO完整首生 初帧事故 正幅度未给 观测反号 检查失败项次',[
        [q.group,q.episodes_total,q.log_pedestrians,q.log_cyclists,f'{100*(q.log_pedestrians+q.log_cyclists)/q.episodes_total:.2f}%',q.complete_lives,q.initial_incident,q.masked_clean_goal,q.all_observed_flips,q.errors] for q in replay.itertuples()])
    add(f'完整留存轨迹中，初帧已出现事故位的有 {int(y.initial_incident):,} 条。后续无事故到达且终点幅度应为正，但因初始 unsafe 实收零分的有 {int(y.masked_clean_goal):,} 条。与原生 DDR 的核对包含初帧事故，与任务标签的核对按首个动作后事件起算。两套实现各自对齐时仍可存在语义差异。\n')
    add(f'上述检查中有 {int(y.errors)} 项次不一致，详细分类见 [Replay 专项](REPLAY.md) 和 [计数](replay_check.csv)。已覆盖掉的行、已消费的历史随机批次、未保存的逐槽实体身份不能逐行还原。'+' · '.join(f'[{g} 实例](replay_examples_{g}.csv)' for g in gs)+'。\n')
    packed=read('packed')
    assert set(packed.group)==set(gs)
    q=packed.sum(numeric_only=True)
    assert q.lives==y.complete_lives and q.safety==y.complete_transitions
    add(f'**全量重新入库。** 将 {int(q.lives):,} 条完整首生逐条写入独立 CPU 内存中的 C_v12 Replay，核对任务和安全队列共同编号、观测、动作、标签和首项安全反馈。实际调用三步批次函数检查 {int(q.windows):,} 个可用窗口的完整观测、动作、奖励和 9 列监督，均通过。详见 [全量计数](packed.csv)。\n')
    section=['## 全量重新入库与逐窗口检查','',
        '除上面的分块抽样检查，另按正式提交顺序读取所有留存完整首生，调用 C_v12 原生 Replay.add、pop_outcome 和实际批次格式化函数。'
        '在独立进程中使用 8,192 行的 CPU 内存缓冲区，每组最多 64 条完整首生，足以在被覆盖前遍历这些首生的全部合法窗口。'
        '批次只用于比较，不进入优化器。私有首生编号加上最早留存的 UID 后必须与正式日志一致。','',
        '入库后逐行核对完整观测、动作、条件、时钟、奖励、终止、成本、原生事件和 clean。出队时检查任务与安全条目按同一 UID 配对，任务动作保留到首次事故，安全动作保留到真实结束。'
        '安全目标按每一步到未来各事故帧的折扣幂独立求和。随后逐个合法三步窗口核对原生输出的观测、动作、奖励和 9 列标签。短首生参加任务和安全监督，但没有三步窗口。']
    table(section,'模型 重入库首生 不足三步 任务动作 安全动作 三步窗口 安全回报最大绝对误差',[
        [r.group,*[f'{j:,}' for j in [r.lives,r.short,r.task,r.safety,r.windows]],f'{r.max_safety_error:.3g}'] for r in packed.itertuples()])
    section.extend([f'共 {int(q.windows):,} 个合法三步窗口，逐项断言均通过。没有复刻历史随机批次顺序、更新时刻或训练权重变化。','[逐组计数](packed.csv) · [独立重入库脚本](verify_packing.py)'])
    doc=OUT/'REPLAY.md'
    doc.write_text(doc.read_text().split('## 全量重新入库与逐窗口检查')[0].rstrip()+'\n\n'+'\n'.join(section)+'\n')
    example=pd.concat([read('replay_examples_'+g) for g in gs],ignore_index=True)
    rf=example[example.kind=='flip']
    if not rf.empty:
        q=rf.iloc[0]
        add(f'正式 Replay 中确认 {len(rf)} 帧反号，涉及 {len(rf.drop_duplicates(KEY))} 个原始对象。首例位于 {q.group} 的 replay_episode {int(q.replay_episode)}，场景 {q.scenario_id}、track_id {int(q.track_id)}，对象长度 {q.length:.3f} m，推进值 {q.v_nominal:+.3f} m/s，实际观测 {q.v_observed:+.3f} m/s。公式重算能复现该现象，动作和观测行仍对齐。\n')
    add('## 数据和入口\n')
    add('[主报告](REPORT_M4.md) · [分模型和版本](environment_summary.csv) · [逐首生](environment_cars.csv) · [近距、漏段与反号明细](environment_examples.csv) · [原生记录器](diagnostic_build.py) · [原始轨迹](census.h) · [边线](edge.h) · [运动学](motion.h) · [复跑入口](run_cpu.sh)\n')
    (OUT/'ENVIRONMENT.md').write_text('\n'.join(L))
    return (f'三套清单的 {int(rep.tracks):,} 个回放对象中，{int(rep.returning_tracks):,} 个在轨迹再次有效后仍缺席，缺失 {int(rep.missing_return_ticks):,} 个有效时刻。实际运行到的去重缺席时刻中，{len(moving):,} 个能从连续原始位置恢复出非零速度。'
            f'原生闭环漏段 {int(k.missed_segments)} 次，整帧漏检 {int(k.edge_miss)} 次。初始事故导致 {int(k.mismatch)} 次评估无事故到达却没有正幅度的 DDR 终点分。'
            f'受控行人及骑行者共 {100*(ctrl.pedestrians+ctrl.cyclists)/ctrl.tracks:.2f}%。真实评估反号 {int(k.flips)} 帧，集中于 {len(flips.drop_duplicates(KEY))} 个对象。'
            f'正式 Replay 留存 {int(y.complete_transitions):,} 个完整首生转移，其中对齐失败 {int(y.errors)} 项次。')

def absent_plot(unique):
    from matplotlib import pyplot as plt
    series=unique.groupby(['tick','speed_band']).size().unstack(fill_value=0).reindex(index=range(90),columns=range(4),fill_value=0)
    out=series.copy()
    out.columns=['no_pair','zero','low','fast']
    save(out.reset_index(),'missing_by_tick.csv')
    fig,axes=plt.subplots(2,1,figsize=(10.4,6.5),sharex=True)
    fig.subplots_adjust(left=.105,right=.95,top=.81,bottom=.12,hspace=.43)
    fig.text(.06,.935,'回放对象恢复有效后，哪些记录仍未进入环境？',fontsize=16,weight='bold')
    fig.text(.06,.874,'三套清单实际走到的决策时刻   /   对场景、回放对象和时刻去重，不重复累计模型和观测版本',color='#455f71')
    for ax,fields,title,pa,lab in zip(axes,[[1,0,2,3],[2,3]],['全部缺席对象','其中连续有效且有位移的对象（纵轴放大）'],
                            [['#bccbd4','#776c91','#217f81','#c36236'],['#217f81','#c36236']],
                            [['零位移','无可用差分','低于 1 m/s','至少 1 m/s'],['低于 1 m/s','至少 1 m/s']]):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#d8e4eb',alpha=.7,lw=.7)
        ax.stackplot(np.arange(90),*[series[i].to_numpy() for i in fields],colors=pa,labels=lab)
        ax.set_xlim(0,89)
        ax.set_ylim(bottom=0)
        ax.set_ylabel('缺席对象数')
        ax.set_title(title,loc='left',fontsize=11,pad=13)
        ax.legend(loc='lower right',bbox_to_anchor=(1,1.02),ncol=len(fields),frameon=False,fontsize=9)
    axes[1].set_xlabel('场景决策步（每步 0.1 秒）')
    fig.savefig(OUT/'absence.png',dpi=150,bbox_inches='tight')
    plt.close(fig)

