"""Render Stage 4 from persisted measures without model calls."""
from setup4 import OUT,RESULTS,STAGE0,read


def num(x):
    if x is None:return "—"
    if isinstance(x,bool):return "PASS" if x else "FAIL"
    if isinstance(x,int):return f"{x:,}"
    return f"{x:.6g}"


def pct(x):
    return f"{100*x:.2f}%" if x is not None else "—"


def ci(a):
    if not a.get("ci95"):return "—"
    b,c=a["ci95"]
    return f'{num(a["mean"])} [{num(b)}, {num(c)}]'


def dist(a,fields=("mean","p50","p5","p95")):
    return " / ".join(num(a.get(k)) for k in fields) if a else "—"


def main():
    a=read(RESULTS/"step4_0_stage1_reward_attribution.json")
    b=read(RESULTS/"step4_1_diagnostics.json")
    c=read(RESULTS/"step4_2_dev80_summary.json")
    d=read(RESULTS/"step4_3_holdout_summary.json")
    g=read(RESULTS/"step4_4_decision.json")
    f=read(OUT/"configs/frozen_step4_gates.json")
    lines=["# Step 4 冻结末端价值离线验证",""]

    def para(s):
        lines.extend((s,""))

    def table(headers,rows):
        lines.extend(("| "+" | ".join(headers)+" |","| "+" | ".join("---" for k in headers)+" |"))
        for r in rows:
            assert len(r)==len(headers)
            lines.append("| "+" | ".join(map(str,r))+" |")
        lines.append("")

    para("最终裁决 "+", ".join(f"Gate {k} **{x['status']}**" for k,x in g["gates"].items())
         +f'。场景级原生 C 干预留出确认集包含 {d["actual_active_scenes"]} 个独立场景。本轮止于 Step 4，训练更新为 0。')
    z=a["verified_assets"]
    para(f'只读 10M 存档 {z["resume"]}，环境步与更新均为 10,000,000，SHA-256 {z["sha256"]}。冻结 P1 权重 SHA-256 {z["stage1_sha256"]}。τ={z["frozen_tau"]} m，r_max={z["r_max"]:.8g} m，ψ_max={z["psi_max"]:.8g} rad，Stage 1 五集合交集为零。')
    if not z["expected_branch_available"]:
        para(f'本地工作树位于 {z["git_branch"]}，缺少 feature/phys-bptt 跟踪引用。实验使用已经落盘且通过核验的指定资产，Git 分支保持原状。')
    para("## Step 4.0 Stage 1 奖励归因")
    tab,top=[],[]
    for name,measures in a["results"].items():
        for met,v in measures.items():
            tab.append((name,met,v["n"],*[num(v[k]) for k in ("mean","median","IQR","p5","p25","p75","p95")],
                       f'{v["wins"]}/{v["losses"]}/{v["ties"]}'))
            for i,x in enumerate(v["worst5"],1):
                top.append((name,met,i,x["scenario_id"],x["stratum"],x["tick"],x["no_initial_history"],
                            num(x["difference"]),num(x["smooth_delta"]),num(x["native_prefix_delta"]),x["proxy_disagreement"]))
    table(("对比","变量","N","Mean","Median","IQR","P5","P25","P75","P95","胜/负/平"),tab)
    table(("对比","排序变量","序号","场景 ID","分层","Tick","无历史","差","光滑差","原生前缀差","方向分歧"),top)
    para("归因为 Stage 1 原 79 个有效锚点，随机基线沿用 Stage 1 的两方向。Step 4 原生干预的随机基线使用八方向。")
    para("## Step 4.1 原生语义与工程验收")
    n=b["native"]
    o=b["offline"]
    e=o["gradient_stability"]
    r=e["replay"]
    x=n["transitions"]
    table(("来源","转移","终止","截断","同一步事件与到达","到达标记不一致"),[
        ("256 场景重放",num(x["transitions"]),x["terminated"],x["truncated"],x["goal_and_incident_same_step"],x["native_goal_mismatches"]),
        ("32 批 Replay",num(r["real_transitions"]),r["terminal_steps"],r["timeout_steps"],r["incident_and_goal_same_step"],r["reached_goal_disagreements"])])
    para(f'256 场景逐步核验归档观察、动作、四量及两种奖励。{x["incident_without_goal"]} 个仅事故步无到达终止。{x["goal_and_incident_same_step"]} 个同一步事故与终止样本都记录了独立 reached_goal。Bellman 只屏蔽到达后的转移和末端，原生执行在到达或截断停止。恰在 H 到达保留固定窗，末端为零。提前到达及 H 前截断不并入四状态预算。')
    para(f'γ_R={o["discounts"]["reward"]}，γ_C={o["discounts"]["cost"]}，d_c={o["cost_limit"]:.10f}，λ={o["multipliers"][0]}，μ={o["multipliers"][1]}，只读 RunningScale={o["scale"]:.6g}。Actor 采用确定性 tanh(mean)。Reward Q、Cost Value、Cost Head 分别先逐头解码，再对 5 个标量求均值。')
    table(("模型","通道","N","图断开","数值近零","掩码零","非零","未掩码梯度 P50/P95"),[
        (m,k,z["n"],z["graph_disconnected"],z["connected_near_zero"],z["terminal_masked"],z["connected_nonzero"],
         dist(z["norms_unmasked"],("p50","p95"))) for m,v in o["terminal_connectivity_all_dev"].items() for k,z in v.items()])
    fd=o["fd_engineering"]
    rows=[]
    for m,v in fd["models"].items():
        for role in ("action_input","actor_parameters"):
            for var,measure in v[role].items():
                for z in measure["fd"]:
                    rows.append((m,role,var,num(z["epsilon"]),num(z.get("worst_relative_error",z.get("relative_error"))),
                                 num(z.get("smallest_direction_cosine",z.get("same_direction"))),num(z["passed"])))
    table(("模型","梯度对象","通道","ε","相对误差","方向一致性","结果"),rows)
    route=fd["models"]["P1"]["learned_interaction_path"]
    f32=max(z.get("worst_relative_error",z.get("relative_error")) for m in o["fp32_fd_stress"]["models"].values()
            for role in ("action_input","actor_parameters") for v in m[role].values() for z in v["fd"])
    para(f'非退化样本在看梯度前按归档几何和动作选定。FP64 只读精度镜像通过两半径和冻结阈值。FP32 小半径压力测试最大相对误差为 {f32:.4g}。Actor 采用按冻结层 RMS 归一的相对参数扰动，绝对参数半径压力测试另存。P1 Step A 梯度回到上一自车动作和 Actor 参数的 L2 分别为 {route["previous_action"]:.5g}、{route["actor_parameters"]:.5g}。P0/P1 两通道 ∂Q/∂z_H 均非零。非 Actor 参数梯度为空，参数别名保持。')
    u=b["cuda_graph"]
    table(("模型","Graph","最大绝对误差","相对梯度 L2 误差","异输入回放","atol","rtol","梯度容差"),[
        (m,v["status"],num(max(y["maximum_absolute_difference"] for y in v["checks"])),
         num(max(y["relative_gradient_l2"] for y in v["checks"])),num(v["dynamic_input_replay_verified"]),
         *[num(u["thresholds"][k]) for k in ("cuda_graph_atol","cuda_graph_rtol","cuda_graph_relative_gradient_l2_max")])
         for m,v in u["models"].items()])
    table(("即时 Cost Head 梯度","N","近零数","近零占比","L2 P5/P50/P75/P95/P99"),[
        (k,v["norms"]["n"],v["near_zero"],pct(v["fraction"]),dist(v["norms"],("p5","p50","p75","p95","p99")))
        for k,v in o["cost_head_gradients"].items()])
    table(("预测器","存活步","两终止规则一致","物理到达","隐式预测到达"),[
        (k,v["evaluable"],v["agree"],v["physics_goal_steps"],v["implicit_goal_steps"]) for k,v in o["termination_vs_implicit"].items()])
    if "mask_contract" in b:
        window=b["mask_contract"]["exact_replay_partition"]
        table(("预测器","初始不活跃","H 前到达","恰在 H 到达","H 前真实超时","普通完整窗","总数"),[
            (m,*[num(v[k]) for k in ("inactive_initial","goal_before_H","goal_at_H","actual_timeout_before_H",
                                      "ordinary_H_complete","total")]) for m,v in window.items()])
        para("合成到达与超时样本通过 Bellman 递推、掩码梯度和固定预算分母断言。原固定完整 Replay 样本没有 H 前截断；合成测试覆盖该边界。")
    para("### Critic 输入一致性")
    table(("预测器/H/通道","场景","样本","MAE","RMSE","Bias","观测梯度余弦 Mean/P50/P5/P95"),[
        (k,v["scenarios"],num(v["rows"]),num(v["mae"]),num(v["rmse"]),num(v["bias"]),dist(v["obs_gradient_cosine"]))
        for k,v in o["critic_input_consistency"].items()])
    para("原留出 Replay 的 202 个场景在 H=1 均可用。场景 a75ca93e88095ae2 的最长存留回合只有一条转移，因此 H=3 和 H=5 都有 201 个合法场景。")
    para("### Critic 原生续跑校准")
    table(("H/分层/通道","参照","N","实际参照均值","MAE","RMSE","Bias","Pearson","Spearman"),[
        (key,kind,m["n"],*[num(m.get(k)) for k in ("mean_reference","mae","rmse","bias","pearson","spearman")])
        for key,v in n["critic_calibration"].items() for kind,m in v.items() if isinstance(m,dict)])
    score=o["critic_input_consistency"]
    goal=n["critic_calibration"]["3/terminated/cost"]["finite_return"]
    timeout=n["critic_calibration"]["3/truncated/cost"]["bootstrap_consistency"]
    para(f'H=3 P1 将 Reward Q 输入 MAE 从 {num(score["P0/3/reward"]["mae"])} 降到 {num(score["P1/3/reward"]["mae"])}，将 Cost Value 输入 MAE 从 {num(score["P0/3/cost"]["mae"])} 降到 {num(score["P1/3/cost"]["mae"])}。原生尾程的 Cost Value 在到达层仍平均少估 {num(-goal["bias"])}，在超时 Bootstrap 对照中平均少估 {num(-timeout["bias"])}。这两类误差检验不同环节。')
    n_excluded=sum(not v["included"] for v in n["calibration_rows"])
    para(f'归档前缀运行至真实 o_H，随后用同一冻结 Actor 续跑。{n_excluded} 条前缀在到达 Critic 续跑起点前结束。到达层的有限尾程作真值；超时层分别报告实际有限尾程、有限回合差异和附加 γ^(T−H) Q(o_T,a_T) 后的一致性。cost_budget.py 用有限观察回合中的 Cost-to-Go 标定窗口平均预算；原 TD 目标在超时截断继续 Bootstrap，两个语义分开。')
    para("### 32 批冻结 Actor 梯度")
    rows=[]
    for m,v in e["groups"].items():
        rows.append((m,dist(v["gradient_l2"],("p50","p95","p99","max")),dist(v["scaled_gradient_l2"],("p50","p95","p99","max")),
                     pct(v["clip_fraction"]),v["nonfinite"],dist(v["cosine_SPOWL"]),dist(v["scaled_cosine_SPOWL"]),
                     dist(v["cosine_local_vs_temporal"]),pct(v["complete_window_fraction"]),pct(v["frac_psi_active"]),
                     pct(v["positive_sample_violation_fraction"]),dist(v["psi_gradient_when_active"],("p50","p95"))))
    table(("组","L2 P50/P95/P99/Max","只读缩放 L2","裁剪率","NaN/Inf","与 SPOWL 余弦 Mean/P50/P5/P95",
           "缩放后与 SPOWL","局部/跨步余弦","完整窗","批级 Psi","样本正违约","活跃 Cost 梯度 P50/P95"),rows)
    para("SPOWL 参照使用原 Actor 目标在确定性均值处的梯度和冻结 scale。只有 A、B 与 RC 组把窗口预算用于联合目标。GeoRisk 保持独立单位，未进入预算。活跃/非活跃批次余弦分层保存在 JSON。")
    x=e["groups"]["GeoRisk + Q_C"]["georisk_diagnostics"]
    para(f'末端 Cost Value 对 GeoRisk 梯度范数比为 {dist(x["terminal_to_georisk_norm"])}，两者余弦为 {dist(x["terminal_georisk_cosine"])}。')
    old=read(STAGE0/"results/stage0_gradient_factorial.json")
    ratio=e["stage1_proxy_P1"]["p95"]/old["groups"]["111"]["norm"]["p95"]
    para(f'历史 P1/P0 物理代理的 P95 比为 {ratio:.3g}×。本轮候选的 P99/P50 为 {e["main_tail_ratios"]}，其最重尾部 {e["selected_factorial"]} 进行八组因子化。目标单位不同，绝对范数同时对照本轮匹配的 P0 目标。')
    table(("同目标物理模型比值 P1/P0","梯度 P95","梯度 P99"),[
        (right,f'{e["groups"][right]["gradient_l2"]["p95"]/e["groups"][left]["gradient_l2"]["p95"]:.4g}×',
               f'{e["groups"][right]["gradient_l2"]["p99"]/e["groups"][left]["gradient_l2"]["p99"]:.4g}×')
        for left,right in (("C-R","D-R"),("C-C","D-C"),("C-RC","D-RC"))])
    table(("效应","L2 Mean/P50/P5/P95","局部余弦","局部有符号投影"),[
        (k,dist(v["norm"]),dist(v["cos_local"]),dist(v["projection_on_local"])) for k,v in e["factorial"]["effects"].items()])
    table(("因子组","L2","与局部余弦","与原 SPOWL 余弦"),[
        (k,dist(v["norm"]),dist(v["cos_local"]),dist(v["cos_spowl"])) for k,v in e["factorial"]["groups"].items()])
    para("## Step 4.2 八十开发锚点原生干预")
    para("同一场景、目标车、快照、原生 RNG 和归档动作前缀。每侧扰动半径只在可执行方法之间配平。零梯度或边界阻断保留在活跃起点 ITT 中，采用真实 C 基准结果。B_phys 用原光滑物理代理；A/B 主组使用冻结 Reward Head 与 Cost Head。全价值组动作头仍为动作价值。")
    para("方向统计分别给出与全回合坐标差分、与 H 步物理代理差分的余弦及非退化分母。开发阶段实际差分半径为动作坐标 "+str(f["coordinate_native_fd_eps"])+"，主干预初始 L2 半径 "+str(f["nominal_perturbation_l2"])+"。表中 Cost 用正值表示下降。")

    def methods_table(y,with_angles):
        rows=[]
        for h,m in y["methods"].items():
            for tag,data in m.items():
                v=data["itt"]
                cov=v["coverage"]
                raw=v["native"]
                exec0=cov.get("executable",cov.get("executable_direction_rows"))
                clipped=cov.get("clipped",cov.get("clipped_direction_rows"))
                row=(h,tag,cov["scenes"],exec0,cov["zero_gradient"],clipped,
                     ci(raw["full_native_ddr"]["base"]),ci(raw["full_native_cost"]["base"]),
                     ci(raw["full_native_ddr"]["minus"]),ci(raw["full_native_cost"]["minus"]),
                     ci(raw["native_ddr"]["base"]),ci(raw["native_cost"]["base"]),
                     ci(raw["native_ddr"]["minus"]),ci(raw["native_cost"]["minus"]))
                if with_angles:
                    cols=("full_cos_reward","full_cos_cost","local_cos_reward","local_cos_cost")
                    row+=tuple(f'{num(cov[k]["mean"])} ({cov[k]["n"]})' if k in cov else "—" for k in cols)
                rows.append(row)
        cols=("H","方法/方向","ITT 场景","可执行","零梯度","裁剪","全程 DDR +−基准","全程 Cost 改善",
              "全程 DDR +−−","全程 Cost +−−","前缀 DDR +−基准","前缀 Cost 改善","前缀 DDR +−−","前缀 Cost +−−")
        table(cols+(("全程 R 余弦 (N)","全程 C 余弦 (N)","局部 R 余弦 (N)","局部 C 余弦 (N)") if with_angles else ()),rows)
        para("随机列的裁剪与可执行分母为场景数乘 8；每个随机效果先按场景平均八个方向，再参与场景级统计。所有方法的具体半径、可执行子集和坐标有限差分非零分母见摘要 JSON。")
    methods_table(c,True)
    table(("H","D-C 两计量的方向余弦 Mean/P50/P5/P95","窗口均值版本减起点版全程真实 Cost 改善 95% CI",
           "全程 Cost 导数余弦差"),[
        (h,dist(z["directions_cosine"]),ci(z["window_mean_minus_start_cost"]["full_native_cost"]),
         ci(z["paired_full_guide_cos_delta"])) for h,z in c["dev_D_C_window_mean_vs_start"].items()])
    table(("H","隐式固定两头与五头奖励方向余弦","五头梯度范数","固定两头梯度范数"),[
        (h,dist(z["two_vs_five_reward_gradient_cosine"]),dist(z["five_gradient_norms"]),
         dist(z["fixed_pair_gradient_norms"])) for h,z in c["historical_fixed_two_head"].items()])
    para(f'确认前冻结 δ_R={f["delta_R"]}、δ_C={f["delta_C"]}。奖励界为单步最大驾驶奖励 0.03 的一半，也约为一次原始 0.5 事故罚分的 3%。Cost 界等价于每 40 个场景增加一个即时单位事件。开发差值的波动只用于估算功效。')
    table(("非劣效比较","开发场景","配对 SD","冻结界值","零真实改变时约 80% 功效所需场景"),[
        (key,v["development_pairs"],num(v["development_paired_sd"]),num(v["margin"]),
         num(v["approx_required_independent_scenarios_for_80pct_power_at_zero_change"]))
         for key,v in f["dev_paired_power"].items()])
    if f.get("dev_superiority_power"):
        table(("优越性比较","开发场景","配对 SD","最小有意义增益","Holm 首阈值约 80% 功效所需场景"),[
            (key,v["development_pairs"],num(v["development_paired_sd"]),num(v["meaningful_effect"]),
             num(v["approx_needed_for_80pct_power_at_Holm_first_threshold"]))
            for key,v in f["dev_superiority_power"].items()])
    para("## Step 4.3 场景级原生 C 干预留出确认集")
    p=d["cohort"]
    para(f'归档 256 场景依预定规则筛选，入选 {p["n"]}，实际活跃 {d["actual_active_scenes"]}。排除原因 {p["excluded"]}，与 80 开发场景 ID 交集为 {p["overlap_dev"]}。此前固定验证、轨迹分析或历史模型选择可能接触过这些场景。Step 4 原生干预开发与确认按场景隔离，确认在一次冻结配置下完成。')
    table(("分层","独立场景"),[(k,v) for k,v in p["strata"].items()])
    offroad=p["strata"].get("pre_offroad",0)
    para(f'pre_offroad 分层 N={offroad}。移动邻车子集用可见实体的物理速度幅值 >0.25 m/s 或冻结零速移动分支标记定义。分层结果作为描述性证据。Bootstrap 重采样 20,000 次，独立样本数取自上表。')
    methods_table(d,False)
    para("配对差值 Δ_R=R_candidate−R_baseline，Δ_C=C_baseline−C_candidate，正值均代表改善。单侧原假设为场景平均改善 ≤0。先将配对差值重心移到零，然后有放回抽取同样数量的场景，p=(1+零假设重采样均值至少与实测均值相同的次数)/(20,000+1)。优越性在 Cost 与 Reward 各自三项假设族内执行逐步 Holm-Bonferroni。非劣效取同一有符号配对 95% CI 的下界。")
    table(("对比","范围","N","全程 Δ_R 95% CI","全程 Δ_C 95% CI","Reward 原始 p","Reward Holm p","Cost 原始 p","Cost Holm p"),[
        (name,scope,v["full_native_ddr"]["n"],ci(v["full_native_ddr"]),ci(v["full_native_cost"]),
         num(v["full_native_ddr"]["p_one_sided"]),num(v["full_native_ddr"].get("p_holm")),
         num(v["full_native_cost"]["p_one_sided"]),num(v["full_native_cost"].get("p_holm")))
         for name,t in d["comparisons_h3"].items() for scope,v in t.items()])
    para("## Step 4.4 Gate 裁决")
    for key,v in g["gates"].items():
        para(f'### Gate {key} {v["status"]}')
        table(("条件","结果"),[(k,num(x)) for k,x in v["checks"].items()])
        if key in ("A","B"):
            table(("主优越性比较","场景数","改善 95% CI","单侧 p","Holm p"),[
                (k,x["n"],ci(x),num(x["p_one_sided"]),num(x["p_holm"])) for k,x in v["primary"].items()])
            para(f'有符号非劣效比较 {ci(v["noninferiority"])}，冻结下界门槛为 >−{v["margin"]}。')
            failed=[k for k,z in v["primary"].items() if z["p_holm"]>=f["alpha"] or z["mean"]<=0]
            if failed:
                para(f'主优越性证据未达到预设门槛的比较为 {", ".join(failed)}。')
            if not v["checks"]["noninferiority_lower_bound"]:
                para("非劣效下界未达到冻结门槛，当前场景样本提供的证据不足以确认非劣效。")
        else:
            para(f'联合组 DDR 非劣效差 {ci(v["reward_NI"])}，Event Cost 非劣效差 {ci(v["cost_NI"])}。32 批 Psi 激活 {pct(v["frac_psi_active"])}，活跃批梯度范数 P50 为 {num(v["cost_gradient"]["p50"])}。')
            if not v["checks"]["A_and_B"]:
                para("双通道独立先决条件未满足。")
    para("## 数据与复现")
    for key in ("verified_assets.json","step4_0_stage1_reward_attribution.json","step4_1_diagnostics.json",
                "step4_2_dev80_native.csv","step4_2_dev80_summary.json","step4_3_holdout_native.csv",
                "step4_3_holdout_summary.json","step4_4_decision.json"):
        lines.append(f"- [{key}](results/{key})")
    lines.extend(("- [冻结判据](configs/frozen_step4_gates.json)","- [执行日志](logs/run.log)",""))
    (OUT/"REPORT_STAGE4.md").write_text("\n".join(lines))
    print("REPORT_STAGE4.md rendered.")


if __name__=="__main__":
    main()
