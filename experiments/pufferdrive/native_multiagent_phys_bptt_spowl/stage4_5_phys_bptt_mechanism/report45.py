"""Build the Chinese main report and its explicitly scoped statistical tables."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from protocol import CACHE, DESIGN, FAIR, METHODS, OUT, RADII, RES, TARGETS, read
from statistics45 import CONTRASTS, STRATA, CLOSED_METRICS, OPEN_METRICS

ALIAS={"A_phys":"P0·BPTT","A_phys_detached":"P0·Detached","B_phys":"P1·BPTT","B_phys_detached":"P1·Detached","Random":"随机均值"}
SC={"all":"全部 ITT","moving":"活跃移动邻车","normal":"正常","pre_collision":"碰撞前","near_lead":"近前车","near_edge":"近道路边界",
    "pre_offroad":"出界前","other_outside_goal":"其他目标外","unclipped":"双侧未裁剪","unclipped_executable":"双侧未裁剪且可执行"}
CM={"B_minus_Random":"P1·BPTT − 随机","A_minus_Random":"P0·BPTT − 随机","Bd_minus_Random":"P1·Detached − 随机","Ad_minus_Random":"P0·Detached − 随机",
    "B_minus_A":"P1 − P0，BPTT","Bd_minus_Ad":"P1 − P0，Detached","B_minus_Bd":"BPTT − Detached，P1","A_minus_Ad":"BPTT − Detached，P0","interaction":"2×2 交互 I"}
MET={"ddr":"累计 DDR","discounted_ddr":"折扣 DDR","cost_to_go":"折扣 Cost","episode_cost":"Episode Cost","safe_success":"无事故到达","success":"总到达","collision":"碰撞","offroad":"出界",
     "full_native_ddr":"全尾程折扣 DDR","full_native_cost":"全尾程折扣 Cost","native_ddr":"3 步前缀 DDR","native_cost":"3 步前缀 Cost"}
def fmt(v,n=4):
    if v is None:return "—"
    if v and abs(v)<10**(-n):return f"{v:.2e}"
    if abs(v)>1e5:return f"{v:.3g}"
    return f"{v:.{n}f}"
def interval(r):
    if not r or r["n"]==0:return "—"
    return f'{fmt(r["mean"])} [{fmt(r["lo"])}, {fmt(r["hi"])}]'
def point(r):return fmt(r["mean"])
def quant(q,keys):
    return " / ".join(fmt(q[k]) for k in keys)
def pfull(r):
    primary=" / ".join(fmt(r.get(k)) for k in ("p_one","p_one_holm","p_two","p_two_holm"))
    paired=" / ".join(fmt(r.get(k)) for k in ("p_boot_one","p_boot_one_holm","p_boot_two","p_boot_two_holm"))
    return primary+"<br>"+paired
def direction(n):
    m,_,t=n.partition("/")
    if m=="original":return "原始 Actor"
    m=ALIAS.get(m,m.replace("random_","随机 "))
    return m+(" · "+t if t else "")
def get_index(rows,keys):
    out={tuple(r[k] for k in keys):r for r in rows}
    assert len(out)==len(rows)
    return out

class Paper:
    def __init__(self):self.lines=[]
    def para(self,s):self.lines.extend([s,""])
    def table(self,headers,rows):
        self.lines.append("| "+" | ".join(headers)+" |")
        self.lines.append("|"+"|".join(["---"]*len(headers))+"|")
        for r in rows:
            vals=[str(v).replace("|","∣") for v in r]
            assert len(vals)==len(headers),(headers,vals)
            self.lines.append("| "+" | ".join(vals)+" |")
        self.lines.append("")
    def expand(self,title):self.para("<details><summary>"+title+"</summary>")
    def end(self):self.para("</details>")

def build():
    a,b,g,pre,pool=[read(RES/f) for f in ("step4_5a_openloop_summary.json","step4_5b_summary.json","step4_5b_closedloop_grads.json","step4_5_0_preflight.json","step4_6_power_and_pool_audit.json")]
    aindex=get_index(a["contrasts"],("target","delta","estimator","scope","contrast","metric"))
    bindex=get_index(b["contrasts"],("target","step_family","step_target","contrast","metric"))
    ae=get_index(a["method_improvement"],("target","delta","estimator","scope","method","metric"))
    be=get_index(b["versus_original"],("direction","step_family","step_target","metric"))
    fair=get_index(b["fairness"],("direction","step_family","step_target"))
    absmap=get_index(b["absolute"],("direction","step_family","step_target"))
    ac=get_index(a["clipping"],("target","delta","method"))
    main_target="joint_phys"; ar=.05;br=.001
    def A(k,m,d=ar,scope="all"):return aindex[main_target,d,"one",scope,k,m]
    def B(k,m):return bindex[main_target,"kl",br,k,m]
    def B0(m):return be["B_phys/joint_phys","kl",br,m]
    def tag(f,t):return ("参数相对步长" if f=="param" else "Replay KL")+" "+str(t)
    def ci_with_p(r):return interval(r)+"，"+fmt(r["p_one_holm"])
    p=Paper();p.para("# Step 4.5 解析物理 BPTT 的 2×2 机制验证")
    p.para("## 结果与裁决")
    if (CACHE/"interpretation.txt").exists():p.para((CACHE/"interpretation.txt").read_text().strip())
    p.para("主分析使用 144 个目标外机制开发场景，每个场景有唯一的场景 ID 与目标车 ID。开环主半径为 0.05，闭环主约束为 Replay KL 0.001，主配方为 joint_phys。两阶段都以正值表示改善。")
    p.table(["对比","开环 DDR 差 [95% CI]","开环 Cost 改善 [95% CI]","闭环累计 DDR 差 [95% CI]","闭环 Cost 改善 [95% CI]"],[
        (CM[k],interval(A(k,"full_native_ddr")),interval(A(k,"full_native_cost")),interval(B(k,"ddr")),interval(B(k,"cost_to_go"))) for k in ("B_minus_Random","B_minus_A","B_minus_Bd","interaction")])
    p.para("开环从归档驾驶锚点干预三步，随后由冻结 Actor 驾驶至回合结束。闭环从第零步使用同一个临时 Actor 完成整回合。开环 DDR 按 0.95 折扣，闭环主要 DDR 为全回合累计值，闭环另存折扣 DDR。Episode Cost 累加发生原生碰撞或出界事件的步数，Cost-to-go 对同一事件序列按 0.997 折扣。无事故到达要求目标车到达且全程未发生这两类事件。")
    p.para("## 实验资产、验收与吞吐")
    eng=pre["engineering"];asset=pre["assets"];bench=pre["benchmark"];iso=b["source_checks"]
    p.table(["项目","实测"],[
        ("Structured SPOWL 检查点",f'{asset["environment_steps"]:,} 目标车步，{asset["updates"]:,} 次历史更新，Replay {asset["replay_size"]:,} 条'),
        ("10M SHA-256",asset["model_sha256"]),("P1 SHA-256",asset["partner_sha256"]),
        ("P1 冻结参数",f'τ_move {asset["residual_bounds"]["tau_move"]} m，r_max {asset["residual_bounds"]["r_max"]:.8f} m，ψ_max {asset["residual_bounds"]["psi_max"]:.8f} rad'),
        ("物理标定",f'车辆 SAT 温度 {asset["physical_params"]["sat_temperature_m"]} m，道路边界温度 {asset["physical_params"]["edge_temperature_m"]} m，车道温度 {asset["physical_params"]["lane_temperature_m"]} m，w_geo {asset["physical_params"]["w_geo"]}，原配置 δ {asset["physical_params"]["delta"]}'),
        ("32 批 Replay",f'32 × 256 个 H=3 窗口，覆盖 {g["replay_scenarios"]} 个不同场景，与 144 场景交集 {len(g["eval_overlap_ids"])}'),
        ("开环单块，16 场景",f'{bench["a"]["observed_seconds"]:.1f} 秒，按该块外推单 worker 全量 {bench["a"]["projected_single_worker_seconds_144"]/60:.1f} 分钟'),
        ("闭环单块，16 场景",f'{bench["b"]["observed_seconds"]:.1f} 秒，按该块外推单 worker 全量 {bench["b"]["projected_single_worker_seconds_144"]/60:.1f} 分钟'),
        ("真实快照恢复",f'开环 {a["restore_checks"]["parts"]}、闭环 {iso["count"]} 个原生场景子块逐一重复基准，双方校验均通过。开环空干预的批内结果差异数 {a["restore_checks"]["zero_mixed_batch_outcome_discrepancies"]}'),
        ("Actor 临时副本",f'64 套设置 × 144 场景，另有 144 个原始 Actor 回合。每次验回源模型及原生、Python、NumPy、Torch RNG，源 Actor SHA-256 为 {iso["unchanged_actor_hashes"][0]}'),
        ("有限差分",f'{len(eng["finite_differences"])} 项通过。ε 为 0.001 和 0.0001，最差相对误差 {fmt(max(v["max_relative_error"] for v in eng["finite_differences"]),6)}'),
        ("梯度隔离",f'Encoder、PartnerDynamicsNet 和 Critic 的参数梯度均为 None。P1 的下一步邻车预测对上一步动作、Actor 参数的梯度范数分别为 {fmt(eng["step_a_prior_action_and_actor_norms"][0],8)}、{fmt(eng["step_a_prior_action_and_actor_norms"][1],8)}')])
    p.para("四种物理方法均采用三步存活掩码、0.95 的物理折扣和按 H=3 归一化的目标。联合损失等于负平滑 DDR 加 w_geo 倍 GeoRisk。P0 为恒速邻车模型，P1 使用冻结的 P1_h1_drop15。Detached 在每步交界切断观测、上一动作和邻车历史。主干代码与检查点沿用研究开始时的版本。")
    runtimes={phase:[read(CACHE/f"native_{phase}_{i:02}.json")["total_compute_seconds"] for i in range(9)] for phase in ("a","b")}
    p.table(["正式原生分支","场景分块","每 16 场景秒数 最小/中位/最大","实际合计 worker 分钟"],[(phase.upper(),len(v)," / ".join(f"{n:.1f}" for n in (min(v),np.median(v),max(v))),f"{sum(v)/60:.1f}") for phase,v in runtimes.items()])
    p.para("分块合计是工作进程累计用时。两张卡与其他任务共享，分块也并行执行，累计值排除了两次会话间的停顿。")
    p.para("模型每步输出的平滑收益沿用行驶、风险、超速和平顺性项的 DDR 单位，GeoRisk 以 0 至 1 的无量纲几何风险表示。w_geo 将两者换到同一个联合损失尺度，两个通道均未以 Critic 或 RunningScale 重新归一化。真实 C 评估仍使用含实际终点和事故项的 DDR 回报。开环锚点使用可用的真实上一动作，闭环 Replay 损失遵循原策略物理损失的起始 Comfort 历史约定。实现见 [物理模型](../phys_world_model.py) 与 [原 Actor 物理损失](../phys_bptt_agent.py)。")
    p.expand("前向相等、逐步因果矩阵与 FP64 双半径验收")
    p.table(["路径与方法","前向最大差","联合目标逐步导数范数矩阵，按行","全梯度与截断 Actor 梯度差范数"],[
        (k,fmt(v["max_forward_absolute_difference"]), " / ".join(" ".join(fmt(i,5) for i in row) for row in v["jacobians"]["joint_phys"]),fmt(v["full_vs_detached_actor_grad_difference"])) for k,v in eng["graph"].items()])
    p.table(["方法","求导对象","目标","ε","最大相对误差","最小方向一致性","验收"],[
        (ALIAS[v["method"]],v["path"],v["target"],v["eps"],fmt(v["max_relative_error"],7),fmt(v["direction_agreement"],7),"通过") for v in eng["finite_differences"]])
    p.para("允许非零的路径在有物理响应的样本上检验。有限差分使用冻结 FP64 镜像。Detached 的数值差分固定各步的基准入状态，使数值检验与自动微分具有相同的截断语义。各目标及 Comfort 的完整 3×3 矩阵保存在前置验收 JSON。")
    p.end()
    p.para("## 联合物理目标的两个梯度分量")
    p.para("g_R 为负平滑收益的梯度，g_C 为带 w_geo 权重的风险梯度。范数比和方向余弦只在分母可定义时统计。")
    comp=[]
    for m in METHODS:
        for phase,k1,k2 in (("动作",a["joint_components"][m]["ratio"],a["joint_components"][m]["cosine"]),
                ("Actor",g["joint_components"][m]["weighted_cost_to_reward"],g["joint_components"][m]["reward_cost_cosine"])):
            comp.append((phase,ALIAS[m],k1["n"],quant(k1,("mean","p50","p95")),k2["n"],quant(k2,("mean","p50","p5","p95"))))
    p.table(["梯度","方法","范数比 n","‖g_C‖/‖g_R‖ 均值 / P50 / P95","余弦 n","余弦均值 / P50 / P5 / P95"],comp)
    p.para("## 4.5A 开环动作干预")
    p.para("扰动半径为三步二维动作向量在六维归一化动作空间中的 L2 距离。正负两侧先裁剪到动作边界，再在同一目标和场景内分别缩放至所有双侧可执行方法的共同实测半径。梯度范数 ≤10⁻¹⁰ 或双侧无法执行时使用同一场景的真实基准结果。每个场景的八个随机方向先取均值。")
    p.para("表内“单边”为正方向减原动作，“对称”为正方向减负方向，Cost 均换号。每个场景等权，所有主结论使用完整 144 场景。未裁剪子集按两侧实际裁剪前后的相等性形成。对比涉及多种方法时取交集，涉及随机对照时要求八个随机方向均满足条件。")
    p.table(["joint_phys · P1·BPTT","实测裁剪率","投影后正向范数/δ 均值","配平后正向范数/δ 均值","全体单边 ΔDDR","全体单边 ΔCost","未裁剪 n","未裁剪单边 ΔDDR","未裁剪单边 ΔCost"],
        [(delta,fmt(ac[main_target,delta,"B_phys"]["clip_either"]),fmt(ac[main_target,delta,"B_phys"]["raw_norm_plus_over_delta"]["mean"]),fmt(ac[main_target,delta,"B_phys"]["matched_norm_plus_over_delta"]["mean"]),
          interval(ae[main_target,delta,"one","all","B_phys","full_native_ddr"]),interval(ae[main_target,delta,"one","all","B_phys","full_native_cost"]),
          ae[main_target,delta,"one","unclipped","B_phys","full_native_ddr"]["n"],interval(ae[main_target,delta,"one","unclipped","B_phys","full_native_ddr"]),interval(ae[main_target,delta,"one","unclipped","B_phys","full_native_cost"])) for delta in RADII])
    p.expand("全部三目标、三半径与各方向的边界投影及半径配平")
    for transform,lab in (("raw_","动作范围投影后"),("matched_","实际等半径配平后")):
        p.para("**"+lab+"**")
        p.table(["目标","δ","方法","方向数","可执行率","零梯度","触边率 全部/可执行","正侧 / 负侧触边率","正侧余弦 均/P50/P5/P95","对称余弦 均/P50/P5/P95","正侧范数比 均/P50/P5","对称范数比 均/P50/P5"],
            [(v["target"],v["delta"],direction(v["method"]),v["directions"],fmt(v["executable_fraction"]),v["zero_count"],fmt(v["clip_either"])+" / "+fmt(v["clipped_among_executable"]),fmt(v["clip_plus"])+" / "+fmt(v["clip_minus"]),
              quant(v[transform+"cos_plus"],("mean","p50","p5","p95")),quant(v[transform+"cos_center"],("mean","p50","p5","p95")),
              quant(v[transform+"norm_plus_over_delta"],("mean","p50","p5")),quant(v[transform+"norm_center_over_2delta"],("mean","p50","p5"))) for v in a["clipping"]])
    p.end()
    p.expand("各方法相对自身真实基准的单边、对称与未裁剪结果，含前三步")
    p.table(["目标","δ","口径","集合","方法","n",*[MET[k]+" [95% CI]" for k in OPEN_METRICS]],[
        (t,d,("单边" if e=="one" else "对称"),SC[s],ALIAS[m],ae[t,d,e,s,m,OPEN_METRICS[0]]["n"],*[interval(ae[t,d,e,s,m,k]) for k in OPEN_METRICS])
        for t in TARGETS for d in RADII for e in ("one","central") for s in ("all","unclipped","unclipped_executable") for m in (*METHODS,"Random")])
    p.end()
    p.para("推断使用同一场景的配对差及 20,000 次有放回场景 Bootstrap 的百分位 95% 区间。零假设下，对比的方向符号在场景内可交换。n ≤15 枚举全部符号组合，较大样本使用 20,000 次符号随机化并对尾数作加一修正。单侧检验取改善方向，双侧检验取绝对值。每个集合、目标、半径或步长、口径及结局分别对预定九项对比做 Holm 校正。重复使用这些机制开发场景及探查其他设置会限制可推广性。小分层的区间离散，尤其其他目标外仅 2 个场景。")
    p.para("完整对比表的 p 栏第一行是预先规定的场景符号检验。第二行补充直接检验配对差均值的零中心 Bootstrap。该行从每个场景差值减去观测均值，对 20,000 个重采样均值计算右尾或绝对值尾部频率，并作加一修正及相同的家族 Holm 校正。小样本全同差值的 Bootstrap 零分布会退化，须结合精确符号检验和样本数解释。")
    p.table(["全体 ITT · joint_phys · δ 0.05","单边 ΔDDR [95% CI]，Holm 单侧 p","单边 ΔCost [95% CI]，Holm 单侧 p"],[
        (CM[k],ci_with_p(A(k,"full_native_ddr")),ci_with_p(A(k,"full_native_cost"))) for k in CONTRASTS])
    for scope in ("all","moving",*STRATA,"unclipped"):
        p.expand("开环全套九项配对对比 · "+SC[scope])
        p.para("p 列依次给出原始单侧、Holm 单侧、原始双侧及 Holm 双侧值。区间为未经多重校正的配对 95% 区间。")
        for metricpair in (OPEN_METRICS[:2],OPEN_METRICS[2:]):
            p.table(["目标","δ","口径","对比","n",MET[metricpair[0]]+" 差 [95% CI]","p 单/校单/双/校双",MET[metricpair[1]]+" 改善 [95% CI]","p 单/校单/双/校双"],[
                (t,d,"单边" if e=="one" else "对称",CM[k],aindex[t,d,e,scope,k,metricpair[0]]["n"],interval(aindex[t,d,e,scope,k,metricpair[0]]),pfull(aindex[t,d,e,scope,k,metricpair[0]]),
                 interval(aindex[t,d,e,scope,k,metricpair[1]]),pfull(aindex[t,d,e,scope,k,metricpair[1]]))
                for t in TARGETS for d in RADII for e in ("one","central") for k in CONTRASTS])
        p.end()
    p.para("## 4.5B 闭环 Actor 梯度和临时单步更新")
    p.table(["目标","方法","梯度范数 P50/P95/P99/最大","超过 20 比例","非有限批数","与原 SPOWL 梯度余弦均值","局部与跨时间差分余弦均值","P1/P0 梯度尾部 P95/P99"],
      [(t,ALIAS[m],quant(g["summaries"][m+"/"+t]["gradient_norm"],("p50","p95","p99","max")),
        fmt(g["summaries"][m+"/"+t]["would_clip"]["mean"]),sum(r["nonfinite"] for r in g["per_batch"][m+"/"+t]),fmt(g["summaries"][m+"/"+t]["cosine_spowl"]["mean"]),
        fmt(g["temporal"][m+"/"+t]["local_temporal_cosine"]["mean"]) if m+"/"+t in g["temporal"] else "—",
        fmt(g["P1_over_P0_gradient_tails"][m+"/"+t]["p95_ratio"])+" / "+fmt(g["P1_over_P0_gradient_tails"][m+"/"+t]["p99_ratio"]) if m+"/"+t in g["P1_over_P0_gradient_tails"] else "—") for t in TARGETS for m in METHODS])
    p.para("SPOWL 梯度由同批窗口与原损失只读重算。历史梯度范数的最大绝对差为 "+fmt(g["spowl_norm_max_abs_vs_historical"],7)+"。本轮保留计算所得值。梯度方向取 32 批平均后归一化。P1 与 P0 均经同一冻结 Encoder 回传 Actor 输入梯度。")
    p.para("所有策略从同一第零步快照执行确定性 tanh(mean)，目标车与冻结背景 PPO 一致。行为 KL 为 Replay 原始高斯到临时高斯的 KL，两维求和后取状态平均。在同一可逆 tanh 变换下该 KL 保持一致。随机 Actor 方向共四个，由三项目标共享。其每个候选分别评估，各方向先在场景内平均，再与四种物理方法配对。")
    base=absmap["original","none",0.]
    p.table(["共同 KL 0.001 · joint_phys","累计 DDR","折扣 Cost-to-go","Episode Cost","无事故到达 /144","到达 /144","碰撞 /144","出界 /144"],
        [(name,fmt(v["ddr"]),fmt(v["cost_to_go"]),fmt(v["episode_cost"]),*[f'{round(v[k]*144)}/144' for k in ("safe_success","success","collision","offroad")])
         for name,v in [("原始 Actor",base),*[(ALIAS[m],absmap[m+"/"+main_target,"kl",br]) for m in METHODS]]])
    p.expand("64 套实际临时更新与原始 Actor 的步长、KL、RMS 和动作饱和率")
    p.table(["方法与目标","步长类型","目标值","α","‖Δθ‖/‖θ‖","Replay KL","首帧 KL","Replay 动作 RMS","首帧动作 RMS","双维合计饱和率","纵向 / 转向饱和率","执行步数"],[
        (direction(v["direction"]),v["step_family"],v["step_target"],fmt(v["alpha"],7),fmt(v["relative_change"],8),fmt(v["replay_kl"],7),fmt(v["eval_first_kl"],7),fmt(v["replay_action_rms"],7),fmt(v["eval_first_action_rms"],7),fmt(v["saturation_overall"]),
         fmt(v["saturation_long"])+" / "+fmt(v["saturation_steer"]),v["target_steps"]) for v in b["fairness"]])
    p.end()
    p.expand("闭环原始绝对指标及对初始 Actor 的配对差值")
    p.table(["方法与目标","步长",*[MET[k] for k in CLOSED_METRICS]],[(direction(v["direction"]),tag(v["step_family"],v["step_target"]) if v["direction"]!="original" else "原始",*[fmt(v[k]) for k in CLOSED_METRICS]) for v in b["absolute"]])
    p.para("下表均为相对初始 Actor 的配对差。四个二元结局按百分点列出，碰撞、出界和 Cost 降低时改善量为正。")
    p.table(["方法与目标","步长",*[MET[k]+" 改善 [95% CI]" for k in CLOSED_METRICS]],[
        (direction(name),tag(f,s),*[interval(be[name,f,s,k]) for k in CLOSED_METRICS])
        for f,s in FAIR for name in [*(m+"/"+t for t in TARGETS for m in METHODS),*[f"random_{i}" for i in range(1,5)],*["Random/"+t for t in TARGETS]]])
    p.end()
    p.expand("闭环四种步长的完整 2×2 主效应、交互效应及随机对照")
    for pair in (("ddr","cost_to_go"),("episode_cost","safe_success"),("success","collision"),("offroad","discounted_ddr")):
        p.table(["目标","步长","对比",MET[pair[0]]+" 改善 [95% CI]","p 单/校单/双/校双",MET[pair[1]]+" 改善 [95% CI]","p 单/校单/双/校双"],[
            (t,tag(f,s),CM[c],interval(bindex[t,f,s,c,pair[0]]),pfull(bindex[t,f,s,c,pair[0]]),interval(bindex[t,f,s,c,pair[1]]),pfull(bindex[t,f,s,c,pair[1]]))
            for t in TARGETS for f,s in FAIR for c in CONTRASTS])
    p.end()
    p.para("## 后续独立确认的功效与候选地图")
    audit=pool["pool"]
    p.para(f'静态读取 validation 中 {audit["validation_maps"]:,} 张二进制地图。按任务列出的五组历史场景、WOMD 原始 TFRecord 分片与记录号、初始目标距离、初始状态及路线去重后，还剩 **{audit["explicitly_required_pool"]:,}** 张。进一步排除可识别的官方连续 PPO 和 SPI-CED 历史验证场景后，保守候选池为 **{audit["pool_used_for_planning"]:,}** 张。')
    p.table(["筛选口径","排除项","互斥计数"],[(x,k,v) for x,r in (("指定历史集合",audit["explicit_exclusions"]),("扩大已知历史排除",audit["conservative_exclusions"])) for k,v in r.items()])
    p.para(f'已与原有 256 场景逐一核对目标车 ID，最大初始距离差 {fmt(audit["largest_native_fixed_distance_error"],8)} m。TFRecord 原始记录身份已核对。处理后的 WOMD 文件缺少原始整趟行车日志 ID，因此同一次采集行程中的潜在关联仍无法排除。候选清单及静态几何签名已保存。排除范围涵盖落盘可识别的历史使用记录，未执行任何新场景干预。')
    p.para("功效按独立场景配对差的实测 SD、正态近似和 80% 功效估算。表内保守规划按单侧 α=0.05/9，同时保留单项 α=0.05 结果。最小有意义 DDR 变化使用 0.015、0.03、0.06，Cost 使用 0.025、0.05、0.10，安全到达率使用 2、5、10 个百分点。这些尺度按驾驶任务解释冻结。开发集 SD 只用于规划。经验 SD 为零时不作功效外推。")
    selected=[r for r in pool["power"] if r["target"]=="joint_phys" and ((r["phase"]=="4.5A" and r["delta"]==ar and r["estimator"]=="one") or
                (r["phase"]=="4.5B" and r["step_family"]=="kl" and r["step_target"]==br))]
    def power_table(rr):
        p.table(["阶段","目标","半径或步长","口径","对比","结局","有意义差值","配对 SD","n 单项","n 家族保守","200 / 256 足够","候选池够用"],
            [(r["phase"],r["target"],str(r["delta"]) if "delta" in r else tag(r["step_family"],r["step_target"]),r.get("estimator","整回合"),CM[r["contrast"]],MET[r["metric"]],r["meaningful_effect"],fmt(r["sd"]),
              r["n_nominal"] if r["n_nominal"] is not None else "—",r["n_family_protected"] if r["n_family_protected"] is not None else "—",
              " / ".join("—" if v is None else "是" if v else "否" for v in (r["within_200"],r["within_256"])),"—" if r["fits_empirical_pool"] is None else "是" if r["fits_empirical_pool"] else "否") for r in rr])
    p.expand("主配方的完整功效表，含 200 和 256 场景可行性")
    power_table(selected);p.end()
    p.expand("全部物理目标、扰动口径与虚拟更新步长的功效表")
    power_table(pool["power"]);p.end()
    p.para("## 数据文件")
    p.para("逐锚点正负干预与几何量见 [开环 CSV](results/step4_5a_openloop_native.csv)。每个临时 Actor 的逐场景结果见 [闭环 CSV](results/step4_5b_virtual_update.csv)。")
    p.para("工程验收、动作统计、Actor 梯度、闭环统计及候选池的原始数值分别见 [前置验收](results/step4_5_0_preflight.json)、[开环汇总](results/step4_5a_openloop_summary.json)、[32 批梯度](results/step4_5b_closedloop_grads.json)、[闭环汇总](results/step4_5b_summary.json) 和 [独立确认规划](results/step4_6_power_and_pool_audit.json)。")
    tmp=OUT/"REPORT_STAGE4_5.tmp";tmp.write_text("\n".join(p.lines));tmp.replace(OUT/"REPORT_STAGE4_5.md")
    print("Chinese report written",len(p.lines),"lines",flush=True)
if __name__=="__main__":build()

