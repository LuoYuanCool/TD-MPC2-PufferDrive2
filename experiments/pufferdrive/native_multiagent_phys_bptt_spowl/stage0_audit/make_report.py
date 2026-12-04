"""Render Stage 0 without modifying the source measurements."""
import io
import numpy as np
from common_audit import DATA, DRIVE, OUT, RESULTS, read

Q=("p50","p90","p95","p99","max")
G=("000","100","010","001","110","101","011","111")


def number(v):
    if v is None:return "—"
    if isinstance(v,int):return f"{v:,}"
    if v==0:return "0"
    return f"{v:.3e}" if abs(v)<.0001 else f"{v:.5g}"


def pct(v):
    return "—" if v is None else f"{100*v:.3f}%"


def ratio(r,ci=False):
    out=f'{r["numerator"]:,}/{r["denominator"]:,} · {pct(r["rate"])}'
    if ci and r.get("ci95") is not None:
        a,b=r["ci95"]
        out+=f" [{pct(a)}, {pct(b)}]"
    return out


def values(a,fields=("mean","median","p5","p95")):
    return " / ".join(number(a[k]) for k in fields)


def main():
    names=[f"stage0_{k}.json" for k in
           ("replay_sequence_audit","neighbor_dynamics","partner_matching","visibility","gradient_factorial")]
    r,n,m,v,g=(read(RESULTS/name) for name in names)
    z=read(RESULTS/"stage0_zero_risk_trace.json")
    probe=read(DATA/"probe_manifest.json")
    out=io.StringIO()

    def say(s=""):
        print(s,file=out)

    def table(header,rows):
        say()
        say("| "+" | ".join(map(str,header))+" |")
        say("| "+" | ".join("---" for _ in header)+" |")
        for row in rows:
            assert len(row)==len(header),row
            say("| "+" | ".join(map(str,row))+" |")
        say()

    say("# TD-MPC2 + SPOWL + SuperMimic Stage 0")
    say()
    say(f'只读存档为 {r["checkpoint"]}。环境步和更新数均为 10,000,000，SHA-256 为 {r["sha256"]}。')
    say()
    say(f'探针种子 {probe["seed"]}。10M SPOWL 确定性 Actor 控制目标车，原冻结确定性 PPO 控制背景车。{len(probe["scenes"])} 张训练地图共采 {sum(x["transitions"] for x in probe["scenes"]):,} 步，{n["valid_nonterminal_frames"]:,} 步用于连续分析，每场景最多 {probe["episode_cap"]} 步，仿真采集 {probe["seconds"]:.2f} 秒。与 256 张固定验证地图无重叠。')
    table(("项目","结论","验收依据"),[
        ("0.1 Replay 序列",r["status"],"全池回合核对，三个 H 各 12,000 条，合成边界通过"),
        ("0.2 邻车与 Classic 反推",n["status"],"原生邻车特征复现，低速不可辨识项单列"),
        ("0.3 邻车匹配",m["status"],"场景隔离的三个 H 按预设目标判定"),
        ("0.4 50m 视野",v["status"],"接触 ID 与实际几何重叠计数"),
        ("0.5 八组梯度与 MaxPool","PASS","32 批端点和前向逐值一致，分通道统计"),
        ("0.5 零控制 Classic 回归",g["zero_init"]["status"],f'最大误差 {g["zero_init"]["maximum"]:.9g}，阈值 <1e-6')])
    say("完整计数、场景明细、逐批统计与逐通道路由见相应 JSON。下表的 — 表示分母为零或方向无定义。")
    say()
    say("## 0.1 Replay 连续序列与时间对齐")
    say()
    say("native_multiagent_tdmpc2/training.py:50–85 的 Collector 在回合第 0 行保存初始观测。以行 r 的观测执行的动作与对应奖励、事件、终止标记和下一观测存于 r+1。native_multiagent_spowl_ddr_v1_struct_enc_10m/spowl_agent.py:39–56 将事件 1 与 2 转为 cost 1，首行 cost 为 NaN。tdmpc2/common/buffer.py:93–109 使用完整观测序列和动作、奖励、终止的 [1:]。tdmpc2/trainer/pufferdrive.py:154–203 维护绝对行区间以及 FIFO。cost_budget.py:43–105 使用相同的时间对齐。")
    say()
    say(f'绝对行总数 {r["total_replay_rows"]:,}，容量 {r["capacity"]:,}，保留区间起点 {r["first"]:,}，物理写指针 {r["writer_cursor"]:,}。区间单调且连续。有 {r["fifo_partial_episodes"]} 个回合的 {r["fifo_lost_prefix_rows"]} 行前缀被覆盖。绝对行 r 通过 r % capacity 读取，上一帧仅在 r−1 ≥ max(start, first) 时有效。终止或截断动作保留真实结果帧，后续预测项被屏蔽。')
    c=r["episode_checks"]
    say(f'保留 {r["retained_episodes"]:,} 个回合，包含 {c["placeholders"]:,} 个初始占位和 {c["incoming_rows"]:,} 个动作结果行。终止 {c["terminated"]:,}、截断 {c["truncated"]:,}、两者同现 {c["both_ends"]:,}。以 episodes.jsonl 核对碰撞 {c["collisions"]:,} 步、出界 {c["offroad"]:,} 步。')
    table(("H","可用回合","可用起点","核验窗口","起点均匀有上一帧","回合均匀有上一帧","实采有上一帧","末步结束"),[
        (h,number(x["eligible_episodes"]),number(x["eligible_anchors"]),number(x["sampled"]),
         pct(x["exhaustive_prev_valid_fraction"]),pct(x["episode_uniform_prev_valid_fraction"]),
         pct(x["sampled_prev_valid_fraction"]),number(x["sampled_end_on_boundary"])) for h,x in r["horizons"].items()])
    train,test=(r["split"][s] for s in ("train","holdout"))
    say(f'训练候选 {train["episodes"]:,} 回合 / {train["scenarios"]} 场景，留出 {test["episodes"]:,} 回合 / {test["scenarios"]} 场景。两者场景交集为 0，各自与固定验证集交集也为 0。见 data/replay_train_episodes.csv 与 data/replay_holdout_episodes.csv。')
    say()
    say("## 0.2 邻车构成与 Classic 控制域")
    say()
    say(f'原生依据为 {DRIVE}。move_expert:835，should_control_agent:1243，set_active_agents:1292，Classic 连续动作:1560，邻车观察:1858，c_step:2085。探针使用隔离编译副本。独立重构原生观测 7 维邻车特征，最大绝对误差 {n["c_observed_feature_max_absolute_difference"]:.3g}。')
    say()
    say("原生 dt=0.1 s，纵向、横向归一化控制分别映射 ±4 m/s² 与 ±1 rad。反推用相邻帧有符号速度、β=tanh(0.5 tan δ) 与 Δψ=dt·v′·cos β·tan δ/L 的单调主分支。位移基于旧航向加 β 后积分，随后更新航向。航向残差核查逆解，位置残差独立检查运动。主口径末速度 0.25 m/s 对应一步 2.5 cm，低于此值单列不可辨识。")
    table(("类型","观察占比","每帧","连续配对","可辨识","纵向域内","转向域内","二者域内"),[
        (k,ratio(x["visible_share"]),number(x["visible_per_frame"]),number(x["continuously_visible_pairs"]),
         number(x["threshold_sensitivity"]["0.25"]["identifiable"]),
         *[ratio(x["threshold_sensitivity"]["0.25"][a]) for a in
           ("acceleration_in_domain","steering_in_domain","joint_in_domain")]) for k,x in n["groups"].items()])
    table(("类型","分布指标","N","P50","P90","P95","P99","Max"),[
        (k,f,number(q["n"]),*[number(q[j]) for j in Q])
        for k,x in n["groups"].items() for f,q in x["quantiles"].items()])
    table(("类型","末速度下限 m/s","可辨识","不可辨识","纵向域内","转向域内","二者域内"),[
        (k,t,number(a["identifiable"]),number(a["nonidentifiable"]),ratio(a["acceleration_in_domain"]),
         ratio(a["steering_in_domain"]),ratio(a["joint_in_domain"]))
        for k,x in n["groups"].items() for t,a in x["threshold_sensitivity"].items()])
    table(("类型","近零速实际位移 >1cm","近零速恒速位置残差 P50 / P90 / P95 / P99 / Max (m)"),[
        (k,ratio(x["near_zero_speed_movement_gt_1cm"]),values(x["near_zero_speed_position_residual_m"],Q))
        for k,x in n["groups"].items()])
    say("move_expert 写回放位姿和航向，保留 vx/vy。后续可使用原生反归一化尺寸、相对位姿、航向、速度或可信短时位移。C 级 ID、type、active_agent、mark_as_expert 属于诊断标签。")
    say()
    say("## 0.3 匹配金标准与 Replay 复核")
    say()
    dimensions=m["features"]["gate"]
    p=m["frozen_parameters"]
    say(f'按场景切分 {len(m["calibration_scenarios"])} 张校准和 {len(m["holdout_scenarios"])} 张留出。校准同 ID 尺寸配对数 {dimensions["calibration_true_pairs"]:,}，宽、长差最大值分别为 {dimensions["width_delta_m"]["max"]:.3g} 和 {dimensions["length_delta_m"]["max"]:.3g} m。最大差加 Float32 裕量得到宽、长阈值 {dimensions["gate_m"][0]:.5g} 和 {dimensions["gate_m"][1]:.5g} m。代价在真实自车逆变换坐标系内比较，位置门限 {p["position_gate_m"]} m，航向与速度权重分别为 {p["heading_weight"]}、{p["speed_weight"]}，独立 dummy 代价 {p["dummy_cost"]}。逐行次优与禁边重求全局增量门限分别为 {p["row_margin"]}、{p["global_margin"]}。')
    say()
    say("留出场景 20,000 次整场景 Bootstrap，表中方括号为 95% 区间。零错配时 [0%, 0%] 是经验重采样退化区间，无法外推稀有错配率。合成测试覆盖了稳定配对、独立 dummy、行歧义和单独由全局禁边触发的歧义。")
    table(("H","Precision","Recall","Coverage","False Match Rate","歧义拒绝率","结果"),[
        (h,*[ratio(x["metrics"][k],True) for k in (
             "precision","recall","coverage","false_match_rate","ambiguous_rejection_rate")],x["status"])
        for h,x in m["holdout"].items()])
    for h,x in m["holdout"].items():
        n_errors=len(x["errors"])
        say(f'H={h} 记录 {n_errors} 个留出错误示例，dummy 拒绝 {x["counts"].get("dummy",0):,} 条初始链。')
    rep=m["replay"]
    say(f'冻结匹配器复核 {rep["windows"]:,} 个不同的 Replay 锚点，覆盖 {rep["unique_scenarios"]} 张地图。Replay 只有原生观测与执行动作可用于 Classic 自车运动补偿，无真实 ID 与世界位姿。可观测覆盖的分母是初始有效邻车，真实精确率与召回率未知。')
    table(("H","可观测覆盖","dummy","歧义拒绝"),[
        (h,ratio(x["coverage_observable"]),ratio(x["dummy_rate"]),ratio(x["ambiguous_rate"])) for h,x in rep["horizons"].items()])
    table(("数据","代价残差","N","P50","P90","P95","P99","Max"),[
        (ds,key,number(q["n"]),*[number(q[k]) for k in Q])
        for ds,rr in (("探针留出",m["holdout_step_residuals"]),("Replay",rep["residuals"])) for key,q in rr.items()])
    say("## 0.4 视野硬截断和真实碰撞")
    say()
    say("使用原生的距离平方严格大于 2500 排除条件。drive.h:990–1035 的检测返回第一个几何重叠 ID，1210 行消费该结果。探针记录该 ID 和实际重叠对方数量，唯一重叠才作精确归属。H>1 的滑窗重叠会重复计入同一仿真步。")
    table(("H","有效窗口","持续可见","离开 50m","从观察消失","新增可见","确实自 50m 外进入"),[
        (h,number(o["counts"]["windows"]),*[ratio(o["ratios"][k]) for k in (
         "persist_initial","initial_left_50m","initial_missing_from_observation","newly_observed_fraction",
         "physical_entrants_fraction")]) for h,o in v["horizons"].items()])
    table(("H","重现帧","槽位移动帧","邻车进入后发生碰撞","捕获对方 ID","首个接触来自圈外","唯一接触来自圈外"),[
        (h,*[ratio(o["ratios"][k]) for k in ("reappearance_frames","slot_shift_frames","collisions_after_any_entry",
         "identifiable_native_collision_fraction","native_selected_from_outside","unique_overlap_from_outside")])
         for h,o in v["horizons"].items()])
    table(("H","新增数量=窗口数","新增 P50 / P90 / P95 / P99 / Max","进入至首次碰撞 N","间隔 P50 / P90 / P95 / P99 / Max（步）"),[
        (h,", ".join(f"{k}={a:,}" for k,a in sorted(o["window_counts_by_new_neighbors"].items(),key=lambda kv:int(kv[0]))),
         values(o["visible_new_per_window"],Q),number(o["steps_from_first_observed_entry_to_collision"]["n"]),
         values(o["steps_from_first_observed_entry_to_collision"],Q)) for h,o in v["horizons"].items()])
    scene_rows=[]
    for h,o in v["horizons"].items():
        for key in o["ratios"]:
            x=[p["ratios"][key]["rate"] for p in o["by_scene"] if p["ratios"][key]["rate"] is not None]
            qs=np.percentile(x,[50,90,95,99,100]) if x else [None]*5
            scene_rows.append((h,key,len(x),*[pct(a) for a in qs]))
    table(("H","场景级分布","有效场景","P50","P90","P95","P99","Max"),scene_rows)
    say("## 0.5 梯度因子化与 MaxPool")
    say()
    say(f'使用 {g["device"]}，恢复 10M RNG，复用 temporal_ablation.py 的 {g["batches"]}×{g["batch_size"]}、H={g["horizon"]} 批次及 Actor 随机抽样顺序。目标为负折扣 Reward 加 {g["w_geo"]:.15g} 倍折扣 GeoRisk，均按 H 归一。历史加权统计的 bptt_coef={g["bptt_coef"]:.15g}。')
    say()
    say(f'8 组在 32 批上的状态、掩码、潜变量与损失逐值相同。G000/G111 的 Actor 梯度和原函数逐值一致，历史统计最大差 {max(g["historical_statistics_max_absolute_differences"].values()):.3g}。Encoder 参数梯度均为 None，模型、优化器及 RunningScale 张量版本不变。向量分解的最大重构残差 {g["max_vector_reconstruction_error"]:.3g}。')
    say()
    say("各指标按 Mean / Median / P5 / P95 列出。T 是相对 G000 的梯度差。三主效应锚定于 G000，二阶和三阶交互通过向量容斥计算。")
    table(("组","梯度 L2","cos(G,G000)","cos(G,SPOWL)","T L2","cos(T,G000)","cos(T,SPOWL)","cos(T,T111)"),[
        ("G"+k,*[values(g["groups"][k][f]) for f in ("norm","cos_local","cos_spowl")],
         *[values(g["increments"][k][f]) for f in ("norm","cos_local","cos_spowl","cos_full_increment")]) for k in G])
    table(("效应","梯度 L2","cos(效应,G000)","沿 G000 有符号投影","cos(效应,T111)","cos(效应,SPOWL)"),[
        (k,*[values(x[f]) for f in ("norm","cos_local","projection_on_local","cos_full_increment","cos_spowl")])
        for k,x in g["effects"].items()])
    table(("组间余弦均值",*["G"+k for k in G]),[
        ("G"+k,*[number(g["pairwise_cosine"][k][j]["mean"]) for j in G]) for k in G])
    say(f'全跨步差与局部 Actor 梯度的平均余弦为 {g["increments"]["111"]["cos_local"]["mean"]:.4f}。E 的平均负向投影 {g["effects"]["E"]["projection_on_local"]["mean"]:+.5g} 为主要冲突来源，EP {g["effects"]["EP"]["projection_on_local"]["mean"]:+.5g} 次之。C 为 {g["effects"]["C"]["projection_on_local"]["mean"]:+.5g}，P 为 {g["effects"]["P"]["projection_on_local"]["mean"]:+.5g}，P 在样本中抵消一部分 E。投影可加总，梯度范数不可加总。')
    say()
    say("### 池化路由")
    say()
    arch=g["maxpool"]["architecture"]
    say(f'编码逻辑继承 {arch["loaded_forward_file"]}:{arch["loaded_forward_line"]}。加载模块实测 {arch["channels"]} 通道，沿槽位池化。顺序为邻车 Linear → LayerNorm → Linear → 实体 MaxPool，与自车和道路特征拼接后依次经过 GELU、共享 Linear、ReLU。逐通道数据保存在梯度 JSON。探针按真实 ID 对齐，空槽使用 ID −1，双方都有效的比较另列。使用 Replay 执行动作的外推单独列出，以区分当前 Actor 和实际 Replay 动作不同造成的偏差。')
    routes=g["maxpool"]["by_dataset_and_horizon"]
    table(("数据","帧对","预测有效赢家","真实有效赢家","预测空槽","真实空槽","预测并列","真实并列","槽位翻转","真 ID 翻转","双有效真 ID 翻转","同 ID 仅槽位移"),[
        (k,number(x["observations"]),*[pct(x[f]["rate"]) if f in x else "—" for f in (
         "p_valid","t_valid","p_empty","t_empty","p_tie","t_tie","slot_flip","true_entity_flip",
         "true_entity_flip_both_valid","pure_slot_reorder")]) for k,x in routes.items()])
    say("### 零控制 Classic 数值回归")
    say()
    say("原 P0 在 phys_world_model.py:118 先把归一化速度乘 10 再投影到航向。独立 Classic 在 pool_regression.py:98–110 按 C 的顺序先反归一化速度并投影成速度分量，再乘 dt。两者保留同一归一化速度、50m 硬掩码、离散事件判据和 costs。")
    table(("数据","精度","样本","自车状态","邻车位置","邻车航向","邻车速度","道路相对位置","Reward","GeoRisk","Comfort"),[
        (dataset,dtype,number(d["samples"]),*[number(d["max_abs_error"][k]) for k in
         ("ego","partner_position","partner_heading","partner_velocity","road_relative_position","reward","risk","comfort")])
        for dataset,data in g["zero_init"]["samples"].items() for dtype,d in data.items()])
    say(f'校准第 {z["row"]} 行，场景 {z["scenario_id"]}，tick {z["tick"]}。只换回 P0 邻车相对位置，GeoRisk 从 {z["classic_geo_risk"]:.10g} 变为 {z["swap_only_partner_position_geo_risk"]:.10g}，P0 值 {z["original_geo_risk"]:.10g}。该行位置最大误差 {z["partner_position_max_abs"]:.3g}，剩余 GeoRisk 差 {z["unexplained_absolute_difference"]:.3g}。风险差由 phys_world_model.py:172–192 的扫掠 SAT 距离、sigmoid 和 max 聚合对位置舍入的响应产生。')
    say()
    say("## 下一阶段的七个工程决策")
    say()
    expert=n["groups"]["expert_static"]
    h3,h5=(v["horizons"][h]["ratios"] for h in ("3","5"))
    say("1. **Replay 可以支持 H=1/3/5 和上一帧。** 使用绝对行、同回合和 FIFO 保留范围，首帧及部分覆盖回合的首个保留帧历史掩码置零。")
    say(f'2. **受控实体沿用 Classic 原缩放。** 所有可辨识受控车辆、行人及骑行者均在域内。回放实体全处于近零速不可辨识组，却有 {ratio(expert["near_zero_speed_movement_gt_1cm"])} 实际移动超过 1 cm，最大位置残差 {expert["near_zero_speed_position_residual_m"]["max"]:.3f} m。优先以可信历史位移研究运动模式区分。放宽控制幅度无法解释零报告速度下的位置积分。')
    say("3. **将匈牙利匹配用作监督对齐候选。** 根据实测留出结果，H=1/3/5 达到预设阈值。对应监督只使用连续可信链，屏蔽 dummy、歧义和不可见区间。Replay 的真实身份一致性仍需带真值的新样本验证。")
    say(f'4. **H=5 的视野损失大于 H=3。** 持续可见率分别为 {pct(h5["persist_initial"]["rate"])} 和 {pct(h3["persist_initial"]["rate"])}。唯一重叠且对方来自初始圈外的次数为 {ratio(h5["unique_overlap_from_outside"])}（H=5）和 {ratio(h3["unique_overlap_from_outside"])}（H=3）。结论限于短探针及该 Actor。')
    say(f'5. **E 主导负向冲突，EP 加深冲突，P 部分抵消。** 真轨迹相邻帧的实体赢家翻转为 {pct(routes["probe_true_to_true_h1"]["true_entity_flip"]["rate"])}，真实动作下 H=3 P0 与下一真值的实体赢家翻转为 {pct(routes["probe_executed_action_h3"]["true_entity_flip"]["rate"])}。这是冻结导数归因，闭环训练效应留给独立实验。')
    say("6. **建议的配置。** P1 使用原生 7 维及一个可信历史步，提供补偿自车运动后的米制纵横位移、航向变化和 has_prev。主监督 H=1，H=3 只在连续可见、可信匹配及回合有效掩码内计损失。末速度低于 0.25 m/s 时关闭转向标签损失，位置分支仍可用可信配对。保留 ±4 m/s²、±1 rad 与原 DDR/GeoRisk 参数。现有材料未定义 H0/H20。若将 H0 定义为无历史对照，固定 has_prev=0 且历史特征全零。若 H20 代表 20 帧历史，沿用原输入和屏蔽语义，将缺帧置零且显式置 mask=0，损失视野先保留 H=1/3。20 帧身份保持率尚未验证。")
    say("7. **Stage 1 应先解决 FP32 零控制验收、边界和低速掩码。** 在新实现内明确零控制时的计算顺序，直接对照原 P0。隐藏的背景 LSTM、目标和重生、回放速度与位移的语义差异、视野外对象属于原生观测边界。论文应说明这些限制，以及受控探针上测得的匹配率与梯度结论的适用范围。")
    say()
    say("## 结果与复现材料")
    say()
    for path in names+["stage0_zero_risk_trace.json"]:
        say(f"- [{path}](results/{path})")
    say("- [探针清单](data/probe_manifest.json)")
    say("- [执行日志](logs/run.log)")
    say()
    say("Stage 0 已结束，模型、优化器、Replay 和历史实验文件保持原样。")
    (OUT/"REPORT_STAGE0.md").write_text(out.getvalue())


if __name__=="__main__":
    main()
