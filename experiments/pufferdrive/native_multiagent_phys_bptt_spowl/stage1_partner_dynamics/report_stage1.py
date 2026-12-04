"""Persist the three independent gate decisions and format the measured report."""
from stage1_paths import OUT,RESULTS,STAGE0,MODES,read,save


def get(name,default=None):
    p=RESULTS/f"{name}.json"
    return read(p) if p.exists() else default


def nice(x):
    if x is None:return "—"
    if isinstance(x,bool):return "通过" if x else "失败"
    if isinstance(x,int):return f"{x:,}"
    return f"{x:.6g}"


def pct(x):
    return f"{100*x:.2f}%" if x is not None else "—"


def count(f):
    if "fraction" in f:
        n,d,r=(f[k] for k in ("count","eligible","fraction"))
    else:
        n,d,r=(f[k] for k in ("numerator","denominator","rate"))
    return f"{n:,}/{d:,} · {pct(r)}"


def dist(v,keys=("mean","p50","p75","p90","p95")):
    return " / ".join(nice(v[k]) for k in keys)


def ci(x,scale=1.):
    if not x or x[0] is None:return "—"
    return f"{nice(x[0]*scale)} [{nice(x[1]*scale)}, {nice(x[2]*scale)}]"


def difference(a,b):
    return a-b if a is not None and b is not None else None


def main():
    a=get("gate1_1_audit",{"status":"BLOCKED"})
    b=get("gate1_2_training",{"status":"BLOCKED"})
    off=get("gate1_3_offline",{})
    graph=get("gate1_3_graph",{})
    native=get("gate1_3_native",{})
    faction=get("gate1_3_factorial",{})
    pick=off.get("selection",{})
    candidates=pick.get("candidates",[])
    graph_valid=len(graph)==len(MODES)
    complete=bool(pick and graph_valid and native and faction)
    accepted={model:[ch for ch,v in native["models"][model]["gate"]["decisions"].items() if v["eligible"]]
              for model in candidates if model in native.get("models",{}) and graph.get(model,{}).get("status")=="PASS"}
    models_passing={k:v for k,v in accepted.items() if v}
    verdict="PASS" if complete and models_passing else "FAIL" if complete else "BLOCKED"
    joint=any(set(v)=={"reward","cost"} for v in models_passing.values())
    change={}
    if faction.get("results"):
        previous=read(STAGE0/"results/stage0_gradient_factorial.json")
        for mode,new in faction["results"]["models"].items():
            change[mode]={"effect_delta_vs_P0":{e:{name:difference(v[name]["mean"],previous["effects"][e][name]["mean"])
                                      for name in ("norm","cos_local","projection_on_local")}
                                      for e,v in new["effects"].items()},
                          "cosine_delta_vs_P0":{g:{name:difference(v[name]["mean"],previous["groups"][g][name]["mean"])
                                      for name in ("cos_local","cos_spowl")} for g,v in new["groups"].items()}}
    stop=dict(status=verdict,complete=complete,step4_eligible=bool(complete and models_passing),
              candidates=candidates,channels_eligible=models_passing,step4_joint_reward_and_cost_eligible=joint,
              frozen_selection_before_fixed_anchors=True,rl_updates=0,terminal_bootstrap_in_model=False,
              findings_by_model=off.get("models",{}),selection=pick,captured_update=graph,native=native,
              temporal_factorial=faction,temporal_factorial_change=change)
    save(RESULTS/"gate1_3_evaluation.json",stop)
    if complete:
        save(OUT/"checkpoints/Pstar.json",dict(checkpoints={name:f"{name}.pt" for name in candidates},
             offline_selection="../configs/Pstar.json",native_passing_channels=models_passing,
             step4_eligible=bool(models_passing),joint_reward_and_cost_eligible=joint))

    lines=["# Stage 1 灰盒邻车动力学", "",
           f'Gate 1.1 **{a["status"]}** · Gate 1.2 **{b["status"]}** · Gate 1.3 **{verdict}**', ""]
    def para(s):
        lines.extend((s,""))
    def table(header,rows):
        lines.extend(["| "+" | ".join(map(str,header))+" |","| "+" | ".join("---" for _ in header)+" |"])
        for row in rows:
            assert len(row)==len(header),row
            lines.append("| "+" | ".join(map(str,row))+" |")
        lines.append("")

    para("全部产物与历史实验隔离。学习更新只作用于 Stage 1 新增邻车网。实车分支使用冻结 10M SPOWL 和原背景 PPO。")
    para("## Gate 1.1 物理与数据验收")
    if "source" in a:
        src=a["source"]
        para(f'完整存档 {src["checkpoint"]}，环境步与更新均为 10M，SHA-256 {src["sha256"]} 与 Stage 0 一致。原生 MAX_SPEED={src["speed_constant"]}，dt={src["dt"]} s。')
    if "isolation" in a:
        for key,title in (("original","原始场景重叠"),("after","修复后场景重叠")):
            z=a["isolation"][key]
            para("### "+title)
            table(("集合","场景数","回合数",*z["sizes"]),[
                (name,values["scenarios"],values["episodes"],*z["matrix"][name].values())
                for name,values in z["sizes"].items()])
        table(("集合","H","可用回合","可用锚点"),[
            (split,h,nice(q["episodes"]),nice(q["anchors"]))
            for split,hs in a["isolation"]["anchors"].items() for h,q in hs.items()])
        para("60 张校准图、36 张独立探针留出图从两个 Replay 清单中全部剔除，修复后的五集合两两无交集。固定 256 场景仅用于候选冻结后的原生 80 锚点确认。")
    zero=a.get("zero_classic")
    if zero:
        table(("零控制","精度","样本","自车","邻车位置","邻车单位航向","邻车速度","道路位置","Reward","GeoRisk","Comfort"),
              [(ds,dtype,nice(row["rows"]),*[nice(v) for v in row["error"].values()])
               for ds,m in zero["datasets"].items() for dtype,row in m.items()])
        para("零控制用归一化速度先乘 10 的 P0 位置表达式。速度通道使用 z + (v′−v)/100，保留零控制等价和加速度导数。两种精度上门槛均为 <1e-6。")
    if "control_and_history" in a:
        z=a["control_and_history"]
        table(("非零控制/历史","工况","最大误差","门槛","旋转历史最大误差","历史门槛"),
              [(k,x["cases"],nice(x["maximum"]),nice(x["threshold"]),nice(z["history_synthetic_max"][k]),nice(z["history_threshold"]))
               for k,x in z["nonzero"].items()])
        table(("分量","FP32","FP64"),[(k,nice(x),nice(z["nonzero"]["torch.float64"]["components"][k]))
                                       for k,x in z["nonzero"]["torch.float32"]["components"].items()])
        para("运动真值依照 drive.h:1560–1619。真前邻车先补偿自车运动再旋入当前邻车车体，后续步采用相同车体旋转的预测历史。")
    if "threshold" in a:
        t=a["threshold"]
        rows=[(k,"60 校准",v) for k,v in t["calibration_scan"].items()]
        rows.append((str(t["tau_move"]),"36 留出",t["once_frozen_probe_holdout"]))
        table(("τ (m)","数据","F1","回放移动检出","误判 Vehicle","误判 Pedestrian","误判 Cyclist","误判静止","分支激活"),
              [(tau,data,nice(v["f1"]),count(v["moving_replay_recall"]),
                *[count(v["false_activation"][k]) for k in ("vehicle","pedestrian","cyclist","static")],
                count(v["overall_activation"])) for tau,data,v in rows])
        para(f'先用校准 F1 冻结 τ={t["tau_move"]} m，再在 36 张图进行一次复核。')
    if "error" in a:para(a["error"])
    para("## Gate 1.2 训练与掩码")
    if "dataset" in b:
        d=b["dataset"]
        for key in ("train","replay_holdout","probe_holdout"):
            s=d[key]
            para(f'{key} 共 {s["sequences"]:,} 个窗口，{s["scenarios"]} 个场景。各 H 可用窗口为 {s["legal_horizon"]}。')
        x=d["bounds"]
        para(f'仅在训练集 {x["n"]:,} 个合格零速移动转移上冻结 r_max={x["r_max"]:.6g} m、ψ_max={x["psi_max"]:.6g} rad。取残差和停车所需残差两者的训练 P99 较大值，再乘 1.05。')
        table(("训练分布","N","P50","P90","P95","P99","Max"),[
            (key,nice(x[key]["n"]),*[nice(x[key][k]) for k in ("p50","p90","p95","p99","max")])
            for key in ("residual_position_inf_m","residual_position_l2_m","residual_yaw_abs_rad",
                        "stopping_required_position_inf","zero_heading_required_yaw")])
        para(f'训练样本停车所需位置修正可表达比例 {count(x["stop_expressible"])}。零航向增量可表达比例 {count(x["zero_yaw_expressible"])}。')
        gate=d["train"]["filtering"]
        table(("步","候选锚点实体","可信链","过滤不可信","速度过滤","位置过滤","航向跳变过滤","物理闸门后"),
              [(h,nice(r["anchor_tracks_at_live_step"]),nice(r["hungarian_chain"]),
                f'{nice(r["anchor_tracks_at_live_step"]-r["hungarian_chain"])} · {pct(1-r["hungarian_chain"]/r["anchor_tracks_at_live_step"])}',
                f'{nice(r["hungarian_chain"]-r["after_speed"])} · {pct(1-r["after_speed"]/r["hungarian_chain"])}',
                f'{nice(r["after_speed"]-r["after_position"])} · {pct(1-r["after_position"]/r["after_speed"])}',
                f'{nice(r["after_position"]-r["after_heading"])} · {pct(1-r["after_heading"]/r["after_position"])}',
                nice(r["after_heading"])) for h,r in gate.items()])
    track=get("gate1_2_dropout_track_verification")
    if track:
        table(("步","可信实体","原生槽位已变","已变且 Dropout 10%","已变且 Dropout 15%"),[
            (x["step"],nice(x["matched"]),nice(x["relocated"]),nice(x["dropped_relocated_10pct"]),
             nice(x["dropped_relocated_15pct"])) for x in track["counts"]])
    if "preflight" in b:
        pre=b["preflight"]
        table(("零初始化／掩码测试","实测"),[
            (x,nice(pre[x])) for x in ("classic_max_obs","classic_max_cost","mover_zero_residual_max_obs","unchanged_non_mover_max","id_permutation_consistency")])
        table(("全 P1 零残差 vs P0","N","伙伴观测 L2 P50 / P90 / P95 / P99 / Max"),[
            (k,nice(r["n"]),dist(r,("p50","p90","p95","p99","max"))) for k,r in pre["full_zero_heads_vs_P0"].items()])
        para("训练 RNG 为每条窗口生成一个种子。Dropout 由 Hungarian 轨迹键和窗口种子确定。预测沿锚点实体顺序推进，监督以匹配链查找真实下一槽位。实体重排测试通过。无历史近零速移动的不可辨识位置及航向损失沿链屏蔽。")
    if "models" in b:
        table(("模型","更新数","逐 epoch 同权重训练损失","训练秒数"),[
            (k,m["runs"][-1]["optimization_steps"]," / ".join(nice(r["loss"]) for r in m["runs"]),nice(m["elapsed_seconds"]))
            for k,m in b["models"].items() if "runs" in m])
        table(("模型","步","Classic 低速航向屏蔽","不可辨识过滤","有效位置/航向/速度目标","实体 Dropout","位置残差饱和","航向残差饱和"),[
            (k,h,count(r["classic_low_speed_filtered"]),count(r["unidentifiable_filtered"]),
             "/".join(nice(r[k]) for k in ("position_targets","heading_targets","speed_targets")),
             count(r["actual_dropout"]),count(r["position_saturation"]),count(r["yaw_saturation"]))
            for k,m in b["models"].items() if "runs" in m
            for h,r in m["runs"][-1]["mask_and_saturation_by_horizon"].items()])
        para("饱和定义为残差头任一位置分量或航向 tanh 输出绝对值 ≥0.95。训练逐 epoch 和逐步过滤细节保存在 Gate 1.2 JSON。")
    para("## Gate 1.3 冻结模型验收")
    if graph:
        table(("模型","CUDA Graph","与 eager 最大差","H1 Actor 梯度 L2","H3 Actor 梯度 L2","跨步经 Step A 回到上一动作 L2","梯度隔离"),
            [(m,g["status"],nice(g["largest_eager_difference"]),nice(g["real_actor_one_step_gradient_l2"]),
              nice(g["real_actor_three_step_gradient_l2"]),
              nice((g["learned_two_step_interaction_jacobian"] or {}).get("prior_action_norm")),
              nice(g["encoder_and_partner_parameters_gradient_none"])) for m,g in graph.items()])
    if off:
        mdl=off["models"]
        para("### 预测误差")
        para("Replay 使用固定的 6,400 个从所有可用留出场景覆盖抽样的锚点。探针覆盖 36 张图的全部有效非终止锚点。实体误差在持续可见配对上计算，帧级 partner/latent/Actor 比较完整原生观测与重构观测。预测漏失保留在误差分母。探针实体类只作为离线切片。网络历史在 Replay、探针和原生确认中均由前观测和已执行自车动作计算。")
        table(("模型","来源","H","历史组","有效实体","位置 m","速度 m/s","航向 rad","航向 unit L2","帧数","partner L2","latent L2","Actor L2 Mean/P50/P75/P90/P95"),[
            (name,source,h,k,nice(e["position_m"]["n"]),nice(e["position_m"]["mean"]),
             nice(e["speed_mps"]["mean"]),nice(e["heading_rad"]["mean"]),nice(e["heading_unit_l2"]["mean"]),
             nice(f["actor_l2"]["n"]),nice(f["partner_l2"]["mean"]),nice(f["latent_l2"]["mean"]),dist(f["actor_l2"]))
             for name,x in mdl.items() for source,d in x.items() for h,grp in d["by_entity"].items()
             for k,e in grp.items() for f in [d["by_frame"][h][k]]])
        table(("模型","H","预测与真实赢家 ID 一致","预测时间翻转","真实时间翻转","预测/真实并列"),[
            (model,h,count(x["pred_vs_true_id_agreement"]),count(x["pred_temporal_flip"]),
             count(x["true_temporal_flip"]),pct(x["pred_tie"]["fraction"])+" / "+pct(x["true_tie"]["fraction"]))
             for model,z in mdl.items() for h,x in z["probe"]["maxpool"].items()])
        historic=read(STAGE0/"results/stage0_gradient_factorial.json")["maxpool"]["by_dataset_and_horizon"]
        reference=", ".join(pct(historic[f"probe_executed_action_h{h}"]["true_entity_flip"]["rate"]) for h in (1,2,3))
        truth=pct(historic["probe_true_to_true_h1"]["true_entity_flip"]["rate"])
        para(f'Stage 0 的 96 张地图口径中，P0 的 H1–H3 实体赢家翻转为 {reference}，真轨迹相邻帧自身翻转为 {truth}。本表 P0 与各学习模型均在相同 36 张留出地图重算。')
        table(("模型","来源","H","位置残差饱和率","航向残差饱和率"),[
            (name,src,h,count(x["position"]),count(x["yaw"]))
             for name,m in mdl.items() for src,d in m.items() for h,x in d["residual_saturation"].items()])
        if pick:
            table(("模型",*pick["objectives"],"被其支配","在前沿","冻结并送真 C"),[
                (m,*map(nice,row),", ".join(pick["dominates"][m]) or "无",
                 nice(m in pick["frontier"]),nice(m in pick["candidates"]))
                 for m,row in pick["objective_vectors"].items()])
            para(f'候选为 {candidates or "无"}。依据为 {pick["reasons"]}。固定验证锚点在冻结后才加载。')
    if native:
        para("### 固定 80 锚点原生分支")
        para(f'原生分支按共同执行扰动半径、相同确定性 Actor 续跑和 20,000 次场景配对 Bootstrap。实际历史可用于 {native["history"]["matched_history_at_anchor"]}/80 个锚点。另测强制无初始历史退化条件。沿用原验收阈值与 H=3 口径。')
        table(("模型","H/通道","有效 /80","同向分母","同向率 % [95%CI]","与真实导数余弦","同向率相对 P0 (pp)","余弦相对 P0","DDR 正向减随机","Event Cost 正向减随机"),
            [(m,h,x["valid"],x["direction_pairs"],ci(x["directional_accuracy"],100),ci(x["native_cosine"]),
              ci(x["comparators"]["P0"]["direction_paired_delta"],100),ci(x["comparators"]["P0"]["cosine_paired_delta"]),
              ci(x["task"]["native_ddr"]["plus_vs_random"]),ci(x["task"]["native_cost"]["plus_vs_random"]))
             for m,data in native["models"].items() for h,x in data["horizons"].items()])
        table(("模型","通道","条件","结果"),[
            (m,ch,k,"PASS" if ok else "FAIL") for m,x in native["models"].items() for ch,d in x["gate"]["decisions"].items()
            for k,ok in d["requirements"].items()])
        para("六项原条件包括原生自车运动、内部有限差分一致、真目标同向、优于隐式短视野、无明确 Event Cost 损害、原生目标胜过随机。DDR(+) 或 Cost(−) 的比较要结合区间与 H3 门控。")
    if faction and faction.get("results"):
        f=faction["results"]
        base=read(STAGE0/"results/stage0_gradient_factorial.json")
        para("### 32 批梯度因子化复测")
        para(f'逐批复现原 SPOWL 梯度范数，最大差 {f["spowl_historical_norm_max_difference"]}。{f["history_available_anchor_frames"]:,} 个锚点有同回合前帧，匹配邻车历史 {f["history_available_neighbor_slots"]:,} 槽。H=3 的八组前向保持逐值一致。')
        all_grad={"P0":base}|f["models"]
        ks=("mean","median","p5","p95")
        table(("模型","效应","L2 Mean/Median/P5/P95","与 Local 余弦","在 Local 上的有符号投影"),[
            (name,k,dist(x["norm"],ks),dist(x["cos_local"],ks),dist(x["projection_on_local"],ks))
            for name,g in all_grad.items() for k,x in g["effects"].items()])
        table(("模型","梯度配置","范数","cos(G, G000)","cos(G, SPOWL)"),
            [(k,mode,dist(x["norm"],ks),dist(x["cos_local"],ks),dist(x["cos_spowl"],ks))
             for k,v in all_grad.items() for mode,x in v["groups"].items()])
    if change:
        table(("候选","效应","平均范数变化","平均局部余弦变化","平均局部投影变化"),[
            (model,e,*[nice(t[k]) for k in ("norm","cos_local","projection_on_local")])
            for model,v in change.items() for e,t in v["effect_delta_vs_P0"].items()])
    if verdict=="PASS":
        para(f'**Step 4 资格**。模型及通过通道为 {models_passing}。资格适用于通过的通道。双通道资格为 {nice(joint)}。本轮止于 Stage 1。')
    elif verdict=="FAIL":
        para("**Step 4 资格未通过。** 冻结候选在图隔离或原生 80 锚点条件中至少有一项缺失，具体失败通道及条件见上表。")
    else:
        para("**Step 4 当前 BLOCKED。** Gate 1.3 的全部确认文件尚未生成。")
    para("## 产物")
    for key in ("gate1_1_audit","gate1_2_training","gate1_3_evaluation","gate1_3_native_branches"):
        ext="csv" if key.endswith("branches") else "json"
        path=f"results/{key}.{ext}"
        if (OUT/path).exists():
            lines.append(f"- [{key}]({path})")
    lines.extend(("- [执行日志](logs/run.log)","- [模型权重](checkpoints/)","- [冻结配置](configs/)",""))
    (OUT/"REPORT_STAGE1.md").write_text("\n".join(lines))
    print(f"Gate 1.1 {a['status']}; Gate 1.2 {b['status']}; Gate 1.3 {verdict}; "
          f"eligible candidates and channels: {models_passing}",flush=True)


if __name__=="__main__":
    main()
