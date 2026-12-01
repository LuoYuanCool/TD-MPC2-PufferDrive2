"""Use saved evaluator rows for the B2 ablation and paired confidence intervals."""
import numpy as np

from experiment_io import OUT, dump, read
from continuation_diagnostics import RUNS, MODES, eval_path

LABELS=dict(zip(RUNS,("SPOWL 10M","B0","B1","B2"),strict=True))
FIELDS=(("到达","success",100),("无事故到达","safe_success",100),
        ("碰撞","collision_rate",100),("出界","offroad_rate",100),
        ("超时","timeout_rate",100),("路线完成度","route_completion",100),
        ("车速 m/s","average_speed",1),("原生回报","episode_reward",1),
        ("DDR 回报","ddr_episode_return",1),("Episode Cost","episode_cost",1),
        ("初始折扣 Cost-to-go","initial_discounted_cost",1))
BUDGET=(("采样加权折扣 Cost-to-go","mean",1),("预算违规率","violation_rate",100))
PAIRS=((2,3),(3,1),(2,1),(1,0),(2,0),(3,0))
BOOTSTRAP=20_000
SEED=20261202
PRIMARY="safe_success"


def identity(row):
    return row["scenario_id"], row["target_track_id"]


def data():
    results={}
    for run in RUNS:
        results[run]={}
        for mode in MODES:
            p=eval_path(run,mode)
            info=read(p)
            assert info["evaluation_seed"]==20261119 and info["mode"]==mode
            assert info["metrics"]["scenarios"]==256 and info["outside"]["scenarios"]==224
            records={identity(r):r for r in info["scenarios"]}
            assert len(records)==256 and not info["numeric_failures"]
            cost=p.with_name(p.stem+"-cost-by-scene.json")
            costs={identity(r):r for r in read(cost)} if cost.exists() else None
            if costs is not None:
                assert costs.keys()==records.keys()
                for where,kind in ((info["discounted_cost"],list(records)),
                                   (info["outside_discounted_cost"],[k for k,r in records.items() if r["start_goal_distance"]>=2.])):
                    for _, field, _ in BUDGET:
                        local=[costs[k][field] for k in kind if costs[k][field] is not None]
                        assert np.isclose(np.mean(local),where[field],rtol=0,atol=1e-10)
            results[run][mode]=dict(info=info,records=records,window_costs=costs,path=str(p))
    return results


def counts(n,random):
    samples=random.integers(0,n,size=(BOOTSTRAP,n))+n*np.arange(BOOTSTRAP)[:,None]
    return np.bincount(samples.ravel(),minlength=BOOTSTRAP*n).reshape(BOOTSTRAP,n).astype(np.float64)


def estimate(delta, draws):
    ci=(draws@delta)/len(delta)
    return [float(delta.mean()),*[float(x) for x in np.quantile(ci,[.025,.975])]]


def optional_budget(a,b,left,right,keys,draws,field,scale):
    x,y=(r["info"]["discounted_cost" if len(keys)==256 else "outside_discounted_cost"][field] for r in (a,b))
    observed=(x-y)*scale
    if a["window_costs"] is None or b["window_costs"] is None:
        return dict(difference=observed,ci95=None,reason=f"Missing paired state-window contribution in {left} or {right}.")
    def series(run):
        seq=[run["window_costs"][k][field] for k in keys]
        mask=np.asarray([v is not None for v in seq],dtype=np.float64)
        values=np.asarray([v if v is not None else 0. for v in seq],dtype=np.float64)
        total=draws@mask
        return np.divide(draws@values,total,out=np.full(len(total),np.nan),where=total>0)
    boot=(series(a)-series(b))*scale
    return dict(difference=observed,ci95=np.quantile(boot[np.isfinite(boot)],[.025,.975]).tolist())


def pairing(all_data):
    base=all_data[RUNS[0]][MODES[0]]
    scenes=base["records"]
    keys=list(scenes)
    subset=[k for k,r in scenes.items() if r["start_goal_distance"]>=2]
    assert len(keys)==256 and len(subset)==224
    rng=np.random.default_rng(SEED)
    draws={len(choice):counts(len(choice),rng) for choice in (keys,subset)}
    for modes in all_data.values():
        for run in modes.values():
            current=run["records"]
            assert scenes.keys()==current.keys() and run["info"]["cost_limit"]==base["info"]["cost_limit"]
            for k,r in current.items():
                assert all(r[f]==scenes[k][f] for f in ("map_id","target_entity_index","start_goal_distance"))
    stats={}
    for mode in MODES:
        stats[mode]={}
        for ai,bi in PAIRS:
            a,b=(all_data[RUNS[i]][mode] for i in (ai,bi))
            label=f"{LABELS[RUNS[ai]]} - {LABELS[RUNS[bi]]}"
            comparison={}
            for choice in (keys,subset):
                n=len(choice)
                metrics={}
                for _,f,scale in FIELDS:
                    result=estimate(scale*np.array([float(a["records"][k][f])-float(b["records"][k][f]) for k in choice]),draws[n])
                    metrics[f]=dict(difference=result[0],ci95=result[1:],unit="pp" if scale==100 else "native")
                for _,f,scale in BUDGET:
                    name={"mean":"window_discounted_cost_to_go","violation_rate":"window_budget_violation_rate"}[f]
                    metrics[name]=dict(**optional_budget(a,b,LABELS[RUNS[ai]],LABELS[RUNS[bi]],choice,draws[n],f,scale),
                                       unit="pp" if scale==100 else "native")
                comparison[n]=metrics
            stats[mode][label]=comparison
    return stats


def table(header,rows):
    return "\n".join(["| "+" | ".join(header)+" |","|"+"|".join("---" for _ in header)+"|",
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def show(stat):
    v,ci=stat["difference"],stat["ci95"]
    if ci is None:
        return f"{v:+.3f}（CI 缺逐场景输入）"
    return f"{v:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def verdict(contrasts):
    actor=contrasts["actor_only"]
    temporal=actor["B1 - B2"][224][PRIMARY]
    local=actor["B2 - B0"][224][PRIMARY]
    def assessment(stat, better, worse, uncertain):
        lo,hi=stat["ci95"]
        return better if lo>0 else worse if hi<0 else uncertain

    t=assessment(temporal,"跨时间梯度比局部梯度提高了目标外无事故到达率。",
                 "保留跨时间梯度降低了目标外无事故到达率。","跨时间增量的区间覆盖零，当前未分辨两条路径的效果差异。")
    local_t=assessment(local,"局部物理梯度比纯 SPOWL 提高了目标外无事故到达率。",
                       "局部物理梯度比纯 SPOWL 降低了目标外无事故到达率。",
                       "局部梯度相对纯 SPOWL 的差值区间覆盖零。")
    values={lab:actor[f"{lab} - SPOWL 10M"][224][PRIMARY] for lab in ("B0","B1","B2")}
    degraded=[lab for lab,stat in values.items() if stat["ci95"][1]<0.]
    status=("续训后主要指标明确低于 10M 起点的组为 "+"、".join(degraded)+"。" if degraded
            else "三组续训与 10M 起点的主要指标区间均需结合评估表解读。")
    selected="B1" if temporal["ci95"][0]>0. else "B2" if temporal["ci95"][1]<0. else None
    next_stage=("单 Seed 的 200K 结果支持优先跨 Seed 验证 "+selected+" 的增量，之后再判断是否扩展到 10M。"
                if selected and not degraded else "建议先在相同预算下补足独立 Seed 并核实续训退化，再决定是否扩展到 10M。")
    return dict(temporal_effect=t,local_effect=local_t,continuation_regression=status,
                next_stage=next_stage,versus_start=values)


def report(all_data,comparisons,gradient,diagnostic,decision):
    lines=["# Phys-Detached 200K 消融",
           "主要指标为固定 224 个目标外场景的 Actor-only 无事故到达率。",
           "B0、B1 与 B2 均从同一 10M 权重、Replay、优化器、场景与随机状态续训。"
           "B2 在每个物理步结束后停止步间梯度，保留当步 Reward、GeoRisk 和 Comfort 动作梯度。",
           decision["temporal_effect"]+decision["local_effect"]+decision["continuation_regression"]+decision["next_stage"],
           "## 只读梯度验收",
           f"H=3，系数 {gradient['bptt_coef']:.9f}，w_geo={gradient['w_geo']:.12f}。"
           "同一 10M 模型的快速配对 batch 中，物理前向、潜状态和掩码逐值一致。随后统计 32 批梯度。"
           f"快速配对的 Actor 梯度差范数 {gradient['tests']['actor_gradient_diff_norm']:.6g}，Encoder 梯度为空。"
           "逐项矩阵验证了完整展开的因果下三角与 B2 的严格对角结构。"
           "全部统计来自冻结状态，梯度诊断与续训进程独立。",
           table(["32 批统计","指标","Mean","Median","P5","P95"],
              [[category,name,*[f'{x[k]:.6g}' for k in ("mean","median","p5","p95")]]
                   for category,items in gradient["summary"].items() for name,x in items.items()]),
           "## 验证集完整指标",
           "各模式均使用评估种子 20261119 和同场景、同目标车初始条件。10M、B0、B1 的指标读取上轮同路径评估。",
           ]
    head=["模型","模式","N",*[f"{label} {'%' if scale==100 else ''}".strip() for label,_,scale in FIELDS],
          "采样加权折扣 Cost-to-go","预算违规 %"]
    all_rows=[]
    for r in RUNS:
        for mode,entry in all_data[r].items():
            full=entry["info"]
            for n,scope,bd in ((256,"metrics","discounted_cost"),(224,"outside","outside_discounted_cost")):
                m=full[scope]
                b=full[bd]
                all_rows.append([LABELS[r],mode,n,*[f"{m[k]*scale:.4f}" for _,k,scale in FIELDS],
                                  f'{b["mean"]:.4f}',f'{b["violation_rate"]*100:.3f}'])
    lines.append(table(head,all_rows))
    lines.extend(["## 20,000 次场景配对 Bootstrap",
                  "比例差单位为百分点。区间按场景和目标车配对，仅对应单训练 Seed。"
                  "旧评估仅存采样加权 Cost-to-go 和预算违规率的全组汇总。这两项给出汇总差值，配对区间留空。"
                  "初始折扣 Cost-to-go 各场景均有存档，作为独立指标给出配对区间。"])
    for mode in MODES:
        lines.append(f"### {mode}")
        for n in (256,224):
            lines.extend([f"**{n} 场景**",
                table(["对比","到达","无事故到达","碰撞","出界","超时","路线完成度","车速","原生回报","DDR 回报",
                       "Episode Cost","初始折扣 Cost","采样加权 Cost","预算违规率"],
                    [[pair,*[show(by_n[n][k]) for _,k,_ in FIELDS],
                      show(by_n[n]["window_discounted_cost_to_go"]),show(by_n[n]["window_budget_violation_rate"])]
                     for pair,by_n in comparisons[mode].items()])])
    lines.extend(["## 续训诊断",
       "恢复源含 1M Replay、两个 Adam、RunningScale、16 路环境与背景 PPO 状态、Collector、MPPI 历史均值和各随机状态。"
       "仅以训练日志中的样本与已结束回合估计续训趋势。",
       table(["模型","续训步数","秒","数值故障","系数","CUDA Graph"],
             [[LABELS[run],meta["complete"]["steps"],f'{meta["complete"]["seconds"]:.1f}',meta["complete"]["numeric_failures"],
               f'{meta["complete"]["coefficient"]:.8f}',meta["complete"]["cuda_graph_replayed"]]
              for run,meta in diagnostic["training"].items()]),
       table(["模型","续训阶段","车速 m/s","λ 末值","μ 末值","预测策略 Cost 末值","约束差 末值","ψ 激活比例","总损失均值"],
             [[LABELS[run],segment["relative_end"],f'{segment["ended_episode_speed_mps"]:.3f}',
                *[f'{segment["end_of_interval_samples"][k]["last"]:.5g}' for k in
                   ("lagrange_multiplier","penalty_multiplier","policy_predicted_cost","constraint_violation")],
                f'{segment["averaged_per_optimizer_update"]["frac_psi_active"]:.3f}',
                f'{segment["end_of_interval_samples"]["total_loss"]["mean"]:.5g}']
              for run,meta in diagnostic["training"].items() for segment in meta["trends"]]),
       "[完整配对数据](results/paired_b012_summary.json) · [32 批梯度](results/temporal_gradient_ablation.json) · "
       "[恢复与训练诊断](results/continuation_diagnostics.json)"])
    return "\n\n".join(lines)+"\n"


def main():
    all_data=data()
    contrasts=pairing(all_data)
    gradient=read(OUT/"results/temporal_gradient_ablation.json")
    diagnostic=read(OUT/"results/continuation_diagnostics.json")
    assert RUNS[3] in diagnostic["training"] and len(diagnostic["evaluations"][RUNS[3]])==3
    decision=verdict(contrasts)
    sets={r:{mode:{k:v for k,v in entry["info"].items() if k!="scenarios"}|dict(source=entry["path"])
             for mode,entry in modes.items()} for r,modes in all_data.items()}
    dump(OUT/"results/paired_b012_summary.json",dict(
        executed=True,training_seed=1,eval_seed=20261119,replicates=BOOTSTRAP,bootstrap_seed=SEED,
        pair_keys=["scenario_id","target_track_id"],
        primary=dict(mode="actor_only",n=224,metric=PRIMARY),
        metrics=sets,comparisons=contrasts,conclusion=decision))
    report_path=OUT/"REPORT_B2_ABLATION.md"
    text=report(all_data,contrasts,gradient,diagnostic,decision)
    tmp=report_path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(report_path)
    print("Finished all three B2 evaluations and the paired ablation report.",flush=True)


if __name__=="__main__":
    main()
