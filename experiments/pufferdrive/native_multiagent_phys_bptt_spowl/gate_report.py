"""Scene-paired gate decisions with no implicit zeroing of unevaluable directions."""
from collections import defaultdict
import csv
import math

import numpy as np

from experiment_io import HORIZONS, OUT, dump, read, write_csv
from gradient_gate import CHANNELS, METHODS

NBOOT=20_000
EPS=1e-7


def triple(point, distribution):
    valid=distribution[np.isfinite(distribution)]
    return [float(point),*[float(x) for x in np.quantile(valid,[.025,.975])]] if np.isfinite(point) and len(valid) else [None]*3


def mean(v, eligible, draw):
    mask=eligible&np.isfinite(v)
    if not mask.any():
        return [None]*3
    w=draw@mask.astype(np.float64)
    values=np.where(mask,v,0.)
    center=values.sum()/mask.sum()
    boot=np.divide(draw@values,w,where=w>0,out=np.full(len(w),np.nan))
    return triple(center,boot)


def raw_table():
    with (OUT/"results/paired_gradients.csv").open(newline="") as f:
        data=list(csv.DictReader(f))
    lookup=defaultdict(dict)
    for row in data:
        h,m,c=int(row["horizon"]),row["method"],row["channel"]
        i=int(row["state_id"])
        if i in lookup[h,c,m]:
            raise ValueError("Duplicate validation anchor")
        lookup[h,c,m][i]=row
    assert len(lookup)==3*2*5 and all(len(x)==80 for x in lookup.values())
    return lookup


def vec(rows,name):
    return np.asarray([float(r[name]) if r[name] not in ("","True","False") else
                       {"":np.nan,"True":1.,"False":0.}[r[name]] for r in rows])


def calculate(lookup):
    rng=np.random.default_rng(20261202)
    picks=rng.integers(0,80,size=(NBOOT,80))
    packed=(picks+80*np.arange(NBOOT)[:,None]).flatten()
    draws=np.bincount(packed,minlength=NBOOT*80).reshape(NBOOT,80).astype(np.float64)
    summaries=[]
    comparisons={}
    for h in HORIZONS:
        for c in CHANNELS:
            charts={}
            for m in METHODS:
                rows=[lookup[h,c,m][i] for i in range(80)]
                my=lambda k:vec(rows,k)
                valid, clipped = my("valid").astype(bool),my("clipped").astype(bool)
                assert all(str(i)==r["state_id"] for i,r in enumerate(rows))
                same, real = my("model_fd"),my("same_native_fd")
                model_ties, real_ties=abs(same)<=EPS,abs(real)<=EPS
                ok=valid&~model_ties&~real_ties
                correct=np.sign(same)==np.sign(real)
                cost_tie=np.abs(my("plus_native_cost")-my("minus_native_cost"))<1e-9
                full_cost_tie=np.abs(my("plus_full_native_cost")-my("minus_full_native_cost"))<1e-9
                chart=dict(valid=valid,clipped=clipped,ok=ok,correct=correct,real=real,model=same,
                           native_cos=my("true_cosine"),model_ties=model_ties,real_ties=real_ties,
                           cost_tie=cost_tie,full_cost_tie=full_cost_tie,
                           linear=my("model_linear"),positive_radius=my("realized_plus_norm"),
                           negative_radius=my("realized_minus_norm"))
                for key in ("native_ddr","native_cost","collision","offroad","full_native_ddr",
                            "full_native_cost","full_collision","full_offroad"):
                    chart[key]=my(f"plus_{key}")-my(f"base_{key}")
                    chart["central_"+key]=my(f"plus_{key}")-my(f"minus_{key}")
                charts[m]=chart
            p=charts["physical"]
            assert all(np.array_equal(p["valid"],x["valid"]) for x in charts.values())
            eligible=p["valid"]
            output={}
            for reference in ("implicit_full","implicit_short"):
                q=charts[reference]
                both=p["ok"]&q["ok"]
                output[reference] = dict(direction_paired_delta=mean(p["correct"].astype(float)-q["correct"],both,draws),
                    direction_pairs=int(both.sum()), cosine_paired_delta=mean(p["native_cos"]-q["native_cos"],eligible,draws))
            joint={}
            for key in ("native_ddr","native_cost","collision","offroad","full_native_ddr","full_native_cost",
                        "full_collision","full_offroad"):
                random=.5*(charts["random_1"][key]+charts["random_2"][key])
                joint[key]=dict(plus_vs_base=mean(p[key],eligible,draws),plus_vs_random=mean(p[key]-random,eligible,draws))
            fit=eligible&(abs(p["linear"])>EPS)&(abs(p["model"])>EPS)
            internal=mean((np.sign(p["linear"])==np.sign(p["model"])).astype(float),fit,draws)
            primary=mean(p["correct"].astype(float),p["ok"],draws)
            comparisons[f"{h}-{c}"]=dict(comparators=output,task=joint,valid=int(eligible.sum()),
                directional_accuracy=primary,internal_sign_agreement=internal,
                internal_comparable=int(fit.sum()), native_cosine=mean(p["native_cos"],eligible,draws))
            for m,chart in charts.items():
                for name,mask in (("complete",np.ones(80,bool)),("interior",eligible&~chart["clipped"]),
                    ("boundary",eligible&chart["clipped"]),("cost_tie",eligible&chart["cost_tie"]),
                    ("invalid",~eligible)):
                    rec=dict(horizon=h,channel=c,method=m,group=name,count=int(mask.sum()),
                             valid=int((mask&eligible).sum()),informative=int((mask&chart["ok"]).sum()),
                             real_smooth_ties=int((mask&eligible&chart["real_ties"]).sum()),
                             modeled_ties=int((mask&eligible&chart["model_ties"]).sum()),
                             prefix_cost_ties=int((mask&eligible&chart["cost_tie"]).sum()),
                             full_cost_ties=int((mask&eligible&chart["full_cost_tie"]).sum()))
                    metrics=dict(accuracy=mean(chart["correct"].astype(float),mask&chart["ok"],draws),
                                 cosine=mean(chart["native_cos"],mask&eligible,draws),
                                 smoothed_real_delta=mean(chart["real"],mask&eligible,draws),
                                 actual_plus_norm=mean(chart["positive_radius"],mask&eligible,draws),
                                 actual_minus_norm=mean(chart["negative_radius"],mask&eligible,draws))
                    for k in ("native_ddr","native_cost","collision","offroad","full_native_ddr","full_native_cost",
                              "full_collision","full_offroad"):
                        metrics[k+"_plus_vs_base"]=mean(chart[k],mask&eligible,draws)
                        metrics[k+"_plus_vs_minus"]=mean(chart["central_"+k],mask&eligible,draws)
                        random=.5*(charts["random_1"][k]+charts["random_2"][k])
                        metrics[k+"_plus_vs_random"]=mean(chart[k]-random,mask&eligible,draws)
                    for k,vals in metrics.items():
                        rec.update(dict(zip((k,k+"_lo",k+"_hi"),vals)))
                    summaries.append(rec)
    return summaries,comparisons


def make_gate(calib,tests,comp):
    decision={}
    for channel in CHANNELS:
        row=comp[f"3-{channel}"]
        v=row["task"]
        lower=lambda x: -math.inf if x[1] is None else x[1]
        upper=lambda x: math.inf if x[2] is None else x[2]
        requirements=dict(
            native_kinematics=all(v["acceptable"]==calib["transitions"] for v in calib["kinematic"].values()),
            internal_fd=tests["passed"] and (row["internal_sign_agreement"][0] or 0.)>=.85,
            same_objective_direction_ci=lower(row["directional_accuracy"])>.5,
            superior_to_implicit_short=lower(row["comparators"]["implicit_short"]["direction_paired_delta"])>0.,
            no_clear_native_cost_degradation=(
                lower(v["native_cost"]["plus_vs_random"])<=0.
                and lower(v["full_native_cost"]["plus_vs_random"])<=0.
                and lower(v["native_cost"]["plus_vs_base"])<=0.
                and lower(v["full_native_cost"]["plus_vs_base"])<=0.),
            native_objective_beats_random=(lower(v["native_ddr"]["plus_vs_random"])>0. if channel=="reward"
                                           else upper(v["native_cost"]["plus_vs_random"])<0.))
        decision[channel]=dict(eligible=all(requirements.values()),requirements=requirements)
    channels=[k for k,v in decision.items() if v["eligible"]]
    return dict(passed=bool(channels),enabled_channel="both" if len(channels)==2 else channels[0] if channels else "none",
                decisions=decision,actor_reconstruction=dict(
                    status="diagnostic_only",previous_limit=calib["actor_l2_p95_max"],
                    measured_p95=calib["reconstruction"]["actor_l2"]["p95"]))


def ci(x,scale=1.,digits=3):
    return (f"{x[0]*scale:.{digits}f} [{x[1]*scale:.{digits}f}, {x[2]*scale:.{digits}f}]"
            if x[0] is not None else "—")


def table(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","|"+"|".join("---" for _ in head)+"|",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def report(calib,tests,summaries,comp,decision,checks):
    clean=sum(x["identical_control_branches"] for x in checks)
    lines=["# Phys-BPTT + Structured SPOWL 验收报告",
           ("Gate 1 通过，允许进入隔离烟测和同起点续训。"
            if decision["passed"] else
            "**Gate 1 未通过。B0 / B1 200K 续训和最终闭环评估按任务书的门槛停止。**"),
           "## 独立校准与原生重构",
           f"训练集 32 个独立锚点确定光滑参数和执行尺度，按场景字符串排除固定验证集。冻结值为 "
           f"`{calib['parameters']}`。选定后直接用于此前的 80 个诊断锚点。",
           f"实车重构统计使用 {calib['transitions']:,} 个同原生网格、同顺序邻车 ID、无事件和重置的正常步。"
           "运动量用 float32 世界状态的两帧测量，位置容差由坐标 ULP 决定。",
           table(["原生测量","平均绝对误差","最大绝对误差","按平均量纲相对误差","容差内"],
                 [[k,f'{v["mae"]:.3g}',f'{v["max"]:.3g}',f'{v["normalized_mae"]:.3g}',
                   f'{v["acceptable"]}/{calib["transitions"]}'] for k,v in calib["kinematic"].items()]),
           table(["重构量 L2","均值","中位数","P95","最大"],
                 [[k,*[f'{v[f]:.5g}' for f in ("mean","median","p95","max")]]
                  for k,v in calib["reconstruction"].items()]),
           f"冻结 Actor 的动作误差 P95={calib['reconstruction']['actor_l2']['p95']:.3f}。"
           f"按更新后的验收口径，原先的 P95 ≤ {calib['actor_l2_p95_max']:.2f} 作为诊断参考。"
           "Gate 2 启用通过 H=3 光滑目标和原始任务检验的通道。"
           "物理自车部分采用原生公式。邻车恒速、可见车道曲率与车道 ID 滞后均只能从观测近似。"
           "邻车 50m 外退出后对应槽位清零，模型无法从历史空槽生成新入视角的实体。",
           f"冻结图的合成有限差分最大绝对误差为 {tests['synthetic_fd_max_abs_error']:.3g}。"
           "在相同随机状态与 batch 上，B0 逐位复现原更新的梯度和参数。物理损失单独反传时 Encoder 梯度为空。",
           "## 驾驶方向与真实 C 分支",
           f"每条真实分支均恢复原生状态、背景 PPO 隐状态、DDR 缓存与随机状态。"
           f"{clean} 次重复基线逐步一致。验收使用 H=3，H=1 和 H=5 同报。"
           "可执行正负扰动按每侧分别匹配范数。方向范数不足或共同扰动不足名义半径 10% 时保留为无效。"
           "实测原始 DDR 与 Event Cost 各自按原折扣统计，并额外保留共同确定性 Actor 续跑的完整余程。",
           "相同目标比较在预测与原生采样的重生前观测上应用同一个光滑奖励和几何风险函数。"
           "隐式完整和隐式短视野梯度用于指导相同的真实光滑目标。余弦的参照是原生逐坐标有限差分。"
           "几何风险由有向包围盒间隙、平滑的短时扫掠及车角到路沿的距离组成，使用独立权重。",
           table(["H","通道","有效 /80","物理同向 95% CI (%)","物理与原生余弦","同向增量较隐式 H 步（百分点）",
                  "原始 DDR 正向减随机","原始 Event Cost 正向减随机","碰撞率差（百分点）","出界率差（百分点）"],
                 [[h,c,x["valid"],ci(x["directional_accuracy"],100,1),ci(x["native_cosine"]),
                   ci(x["comparators"]["implicit_short"]["direction_paired_delta"],100,1),
                   ci(x["task"]["native_ddr"]["plus_vs_random"],digits=5),
                   ci(x["task"]["native_cost"]["plus_vs_random"],digits=5),
                   ci(x["task"]["collision"]["plus_vs_random"],100,1),
                   ci(x["task"]["offroad"]["plus_vs_random"],100,1)]
                  for h in HORIZONS for c in CHANNELS for x in [comp[f"{h}-{c}"]]]),
           "所有区间来自 20,000 次场景配对 Bootstrap。Cost 差值小于零表示风险成本下降。",
           table(["H","通道","同向增量较含末端隐式（百分点）","全程原始 DDR 正向减随机","全程 Event Cost 正向减随机",
                  "全程碰撞率差（百分点）","全程出界率差（百分点）"],
                 [[h,c,ci(x["comparators"]["implicit_full"]["direction_paired_delta"],100,1),
                   ci(x["task"]["full_native_ddr"]["plus_vs_random"],digits=5),
                   ci(x["task"]["full_native_cost"]["plus_vs_random"],digits=5),
                   ci(x["task"]["full_collision"]["plus_vs_random"],100,1),
                   ci(x["task"]["full_offroad"]["plus_vs_random"],100,1)]
                  for h in HORIZONS for c in CHANNELS for x in [comp[f"{h}-{c}"]]]),
           table(["H","通道","物理分组","计数","有效","同向分母","前缀 Cost 平局","全程 Cost 平局","同向率 (%)"],
                 [[r["horizon"],r["channel"],r["group"],r["count"],r["valid"],r["informative"],
                   r["prefix_cost_ties"],r["full_cost_ties"],ci([r["accuracy"],r["accuracy_lo"],r["accuracy_hi"]],100,1)]
                  for r in summaries if r["method"]=="physical"]),
           "## H=3 验收判定",
           table(["条件","Reward","Cost"],
                 [[k,*["通过" if decision["decisions"][c]["requirements"][k] else "未通过" for c in CHANNELS]]
                  for k in decision["decisions"]["reward"]["requirements"]],
                 ),
           "物理训练损失保持独立，原 SPOWL 的增广拉格朗日、Reward Q、Cost Value 和推理器继续使用原实现。"
           "启用物理训练的判定使用原生自车动力学、配对方向优势和原始任务收益。",
           "[校准数据](results/stage0_summary.json) · [确认结果](results/gate1_summary.json) · "
           "[全部配对分支](results/paired_gradients.csv) · [五种方向各分组](results/gradient_groups.csv) · "
           "[等价性与隔离测试](results/unit_tests.json)",
          ]
    decomp=OUT/"results/reconstruction_decomposition.json"
    if decomp.exists():
        obs_swaps=read(decomp)
        lines.extend(["## 重构误差来源",
            "在同一批校准样本中单独替换各观测块，直接比较冻结 Actor 的动作误差。",
            table(["输入","动作 L2 均值","动作 L2 P95","最大误差"],
                  [[k,f'{v["mean"]:.6g}',f'{v["p95"]:.6g}',f'{v["max"]:.6g}'] for k,v in obs_swaps.items()]),
            "该诊断只用已有原生下一帧信息定位误差来源。训练与验收仍使用独立的恒速邻车外推。"])
    neighbor=calib.get("neighbor_reconstruction_diagnostics")
    if neighbor:
        parts=neighbor["action_l2_quantiles"]
        labels={"all_train_calibration":"全部校准转移","ordinary_original":"原正常步","stable":"邻车槽位与状态稳定",
                "slot_or_state_change":"槽位或状态变化","ordinary_no_jump":"原正常步且邻车状态稳定",
                "ordinary_with_jump":"原正常步中有邻车状态变化"}
        lines.extend(["## 邻车重构分位数",
                      table(["训练集样本组","N","P50","P75","P90","P95","均值"],
                            [[labels[k],v["n"],*[f'{v[x]:.5f}' if v[x] is not None else "—"
                                for x in ("p50","p75","p90","p95","mean")]] for k,v in parts.items()]),
                      "原生与物理模块的邻车感知半径均为 50 m。稳定组要求有效槽掩码和尺寸稳定，"
                      "每个配对邻车扣除自车变换与恒速运动后的偏差不大于 1 m，且无目标车生命周期边界。"
                      "全组按观测槽配对，原正常步另有 C 层邻车 ID 核对。冻结的物理参数沿用原值。"])
    smoke=OUT/"smoke/logs/complete.json"
    frozen=OUT/"configs/bptt_training.json"
    if smoke.exists() and frozen.exists():
        result=read(smoke)
        training=read(frozen)
        count=2048
        with (OUT/"smoke/logs/training.jsonl").open() as stream:
            import json
            rows=[json.loads(line) for line in stream]
        previous=result["start"]
        sums={}
        for row in rows:
            weight=row["updates"]-previous
            for k,v in row["update_means"].items():
                sums[k]=sums.get(k,0.)+v*weight
            previous=row["updates"]
        assert previous-result["start"]==count
        lines.extend(["## 烟测与训练参数",
                      f"双通道烟测完成 {result['steps']:,} 步和 {result['updates']:,} 次更新，耗时 {result['seconds']:.1f} 秒。"
                      f"数值故障 {result['numeric_failures']}，优化器 CUDA Graph 回放 {result['cuda_graph_replayed']}。"
                      f"用独立 Replay batch 拟定并在烟测通过后冻结系数 `{training['bptt_coef']:.8g}`。"
                      f"隔离检查中 Encoder 梯度为空为 {training['encoder_grad_is_none']}。",
                      table(["烟测统计","每次更新均值"],[[k,f"{v/count:.6g}"] for k,v in sums.items()])])
    status=OUT/"results/paired_200k_summary.json"
    if not decision["passed"]:
        dump(status,dict(executed=False,reason="Gate 1 did not pass",
                         b0_steps=0,b1_steps=0,evaluations_run=0))
        lines.extend(["## 续训结论",
          "200K 对照未触发，当前没有 B1 的闭环收益数据。"
          "本轮证据优先定位邻车外推与 Actor 输出的一致性。当前数据不足以进入 Phys-Detached 和多 Seed 10M。"])
    elif status.exists() and read(status).get("executed"):
        final=read(status)
        lines.extend(["## 200K 同起点续训",
                      final["conclusion"],
                      table(final["table_columns"],final["table_rows"]),
                      table(["训练组","耗时（秒）","SPOWL 梯度 L2","物理梯度 L2","梯度余弦","组合梯度 L2","ψ 激活比例"],
                            [[name,f'{final["training"][name]["seconds"]:.1f}',*[f"{v:.5g}" for v in vals.values()]]
                             for name,vals in final["gradients"].items()]),
                      "表中 10M Structured SPOWL 由本轮同一评估器重新评估。Actor-only 逐场景复现原归档；"
                      "采样规划模式的复评与原归档存在差异。配对结果统一使用本轮复评。",
                      "[完整三模式逐场景配对](results/paired_200k_summary.json)"])
    (OUT/"REPORT.md").write_text("\n\n".join(lines)+"\n")


def main():
    calib=read(OUT/"results/stage0_summary.json")
    tests=read(OUT/"results/unit_tests.json")
    checks=read(OUT/"results/snapshot_checks.json")
    groups,comp=calculate(raw_table())
    write_csv(OUT/"results/gradient_groups.csv",groups)
    gate=make_gate(calib,tests,comp)
    dump(OUT/"results/gate1_summary.json",dict(**gate,scenario_bootstrap=NBOOT,primary_horizon=3,
         snapshot_checks=checks,horizons=comp))
    report(calib,tests,groups,comp,gate,checks)
    print(gate,flush=True)


if __name__=="__main__":
    main()
