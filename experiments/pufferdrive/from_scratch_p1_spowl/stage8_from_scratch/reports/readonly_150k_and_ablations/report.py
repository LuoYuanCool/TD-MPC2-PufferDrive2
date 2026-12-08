"""Paired closed-loop and observer-only diagnostics on the frozen cohort."""
from collections import defaultdict
from itertools import product

import numpy as np

from shared import OUT, ROOT, STEPS, BASE, SAFE, DIRS, EVAL_SEED, PROTOCOL, atomic, cohort, read, write_json
from evaluate_stage8 import METRICS
from critic_v2 import correlation


def indexed(rows):
    keys = [(r["scenario_id"], r["target_track_id"]) for r in rows]
    assert len(rows) == len(set(keys)) == 256
    return dict(zip(keys, rows, strict=True))


def paired(operands, coefficients, population):
    parts = [indexed(s["scenarios"]) for s in operands]
    keys = [(m["scenario_id"], m["target_track_id"]) for m in cohort()
            if population=="all" or m["start_goal_distance"]>=2]
    assert all(part.keys() == parts[0].keys() for part in parts)
    assert len({k[0] for k in keys})==len(keys)
    n = len(keys)
    assert n == (256 if population=="all" else 224)
    for key in keys:
        metadata = [(s[key]["map_id"], s[key]["start_goal_distance"], s[key]["starts_inside_goal_radius"])
                    for s in parts]
        assert all(m[0]==metadata[0][0] and abs(m[1]-metadata[0][1])<1e-4 and m[2]==metadata[0][2]
                   for m in metadata)
    x = np.array([[[part[key][metric] for metric in METRICS] for key in keys] for part in parts], dtype=float)
    delta = np.einsum("i,ijk->jk", coefficients, x)
    scaling = [100 if k in (*METRICS[:5], "route_completion") else 1 for k in METRICS]
    delta *= scaling
    # Resample scenario IDs as units after pairing with their target track IDs.
    samples = np.random.default_rng(EVAL_SEED).multinomial(n,np.full(n,1/n),size=20000)
    limits = np.percentile(samples@delta/n,[2.5,97.5],axis=0)
    return {key: dict(difference=float(v), ci95=[float(a),float(b)], n=n,
                      unit="pp" if unit==100 else "original")
            for key,v,a,b,unit in zip(METRICS,delta.mean(0),*limits,scaling,strict=True)}


def load(arm,step,mode):
    fresh = OUT/"evaluations"/str(step)/f"{arm}_{mode}"/"summary.json"
    path = fresh if fresh.exists() else ROOT/DIRS[arm]/"evaluations"/f"{step:08d}"/mode/"summary.json"
    info = read(path)
    assert info.get("seed", info.get("evaluation_seed")) == EVAL_SEED and not info.get("smoke") and info.get("step",step) == step
    return info


def signals(arm,step,mode):
    directory = OUT/"evaluations"/str(step)/f"{arm}_{mode}"/"blocks"
    return [r for f in sorted(directory.glob("*.trace.json")) for r in read(f)]


def gate_summary(runs, outcomes):
    assert len(runs)==len(outcomes)==256
    raw = [r for run in runs for r in run]
    n = len(raw)
    groups = defaultdict(list)
    for run in runs:
        for tick,row in enumerate(run):
            groups["accepted" if row["accepted"] else "rejected"].append((run,tick))
            if row["decision"] in (0,1,2,3):
                groups[("executed_plan","executed_actor","executed_mincost","executed_neutral")[int(row["decision"])]].append((run,tick))
    conditionals = {}
    for name, states in groups.items():
        totals = {}
        for tag, lo, hi in (("current",0,1),("next",1,2),("within_next5",1,6)):
            eligible = [(run,i) for run,i in states if i+lo<len(run)]
            vals = {event: sum(any(t["event"]==code for t in run[i+lo:i+hi]) for run,i in eligible)
                    for code,event in ((1,"collision"),(2,"offroad"))}
            totals[tag] = dict(eligible=len(eligible), counts=vals,
                               rates={k:v/len(eligible) if eligible else None for k,v in vals.items()})
        conditionals[name] = totals
    fractions = [np.mean([r["decision"]==1 for r in run]) for run in runs]
    rejection = {k:sum(test(r) for r in raw) for k,test in (
        ("cost_only",lambda r:r["cost_reject"] and not r["q_reject"]),
        ("q_only",lambda r:r["q_reject"] and not r["cost_reject"]),
        ("both",lambda r:r["cost_reject"] and r["q_reject"]),
        ("numeric",lambda r:bool(r["numeric_fallback"])),
    )}
    return dict(steps=n, acceptance=sum(r["accepted"] for r in raw)/n,
        actor_fallback=float(np.mean([r["decision"]==1 for r in raw])),
        last_iteration_priors_zero=sum(r["prior_fallback"] for r in raw)/n,
        all_iteration_stats=dict(zip(("no_improvement_rate","improvements","valid_prior","invalid"),
                                     np.concatenate([r["iterations"] for r in raw]).mean(0).tolist())),
        rejection_counts=rejection, rejection_rates={k:v/n for k,v in rejection.items()}, risks=conditionals,
        distributions={k:np.percentile([r[k] for r in raw if r[k] is not None],[0,5,50,95,100]).tolist()
                       for k in ("finite","improvements","qplan","cplan","qlow","qhigh","clow","chigh")},
        fallback_correlation={k:correlation(np.asarray(fractions),np.asarray([r[k] for r in outcomes],float))
                              for k in ("offroad_rate","episode_cost")})


def disagreements(step, results, traces):
    reward, safe = (results[m]["scenarios"] for m in BASE[1:])
    output = []
    for i,(r,s) in enumerate(zip(reward,safe,strict=True)):
        assert (r["scenario_id"],r["target_track_id"])==(s["scenario_id"],s["target_track_id"])
        if not r["safe_success"] or s["safe_success"]:
            continue
        t1,t2 = (traces[m][i] for m in BASE[1:])
        assert len(t1)==r["episode_length"] and len(t2)==s["episode_length"]
        diverge = next((t for t,(x,y) in enumerate(zip(t1,t2))
                       if np.linalg.norm(np.subtract(x["action"],y["action"]))>1e-6),None)
        entry = dict(scenario_id=s["scenario_id"],target_track_id=s["target_track_id"],outside=not s["starts_inside_goal_radius"],
                     offroad=s["offroad_rate"], collision=s["collision_rate"], timeout=s["timeout_rate"],
                     first_divergence_step_zero_based=diverge, actor_fallback_count=sum(t["decision"]==1 for t in t2),
                     rejects={k:sum(bool(t[k]) for t in t2) for k in ("q_reject","cost_reject","numeric_fallback")},
                     rescued={mode:results[mode]["scenarios"][i]["safe_success"] for mode in SAFE})
        look = {} if diverge is None else t2[diverge]
        if look:
            remaining = sum(PROTOCOL["discount_cost"]**j*(t["event"] in (1,2)) for j,t in enumerate(t2[diverge:]))
            entry["at_first_divergence"] = dict(qplan=look["qplan"], qlow=look["qlow"], cplan=look["cplan"],
                chigh=look["chigh"], decision=look["decision"], observed_safe_behavior_cost=remaining,
                cplan_minus_observed=None if look["cplan"] is None else look["cplan"]-remaining,
                chigh_minus_observed=None if look["chigh"] is None else look["chigh"]-remaining,
                q_reject=look["q_reject"], cost_reject=look["cost_reject"],
                safe_executed=look["action"], reward_executed=t1[diverge]["action"],
                safe_proposal=look.get("proposal"), actor_action=look.get("actor_action"))
        output.append(entry)
    write_json(OUT/f"disagreements_{step}.json",output)
    return output


def signature(d):
    return tuple((r["scenario_id"],r["target_track_id"]) for r in d["scenarios"])


def main():
    runs = {(a,s,m):load(a,s,m) for a,s,m in product("BC",STEPS,BASE)}
    comparison = {}
    gates, splits, cells = {}, {}, {}

    def compare(label, operands, coeff=(1,-1)):
        comparison[label] = {pop:paired(operands,coeff,pop) for pop in ("all","outside")}

    for m in BASE:
        compare(f"150K C − B · {m}",[runs[a,150000,m] for a in "CB"])
        for a in "BC":
            # Both endpoint comparisons use the archived 100K original execution result.
            old = read(ROOT/DIRS[a]/"evaluations/00100000"/m/"summary.json")
            compare(f"{a} 150K − 100K · {m}",[runs[a,150000,m],old])
    for a,s in product("BC",STEPS):
        for left,right in zip(BASE[1:],BASE[:-1],strict=True):
            compare(f"{a} {s} · {left} − {right}",[runs[a,s,m] for m in (left,right)])
    for s in STEPS:
        study = {m:runs["C",s,m] for m in BASE}
        for m in SAFE:
            study[m] = runs["C",s,m] = load("C",s,m)
            for base in BASE[1:]:
                compare(f"C {s} · {m} − {base}",[study[m],study[base]])
        traces = {m:signals("C",s,m) for m in BASE[1:]}
        splits[s] = disagreements(s,study,traces)
        for m in (BASE[2],*SAFE):
            gates[f"C {s} · {m}"] = gate_summary(signals("C",s,m),study[m]["scenarios"])
        grid = []
        for p,v in product("BC","BC"):
            m=f"cross_{p}{v}"
            d = runs[v,s,BASE[1]] if p==v=="B" else load(v,s,m)
            assert signature(d)==signature(study[BASE[1]])
            grid.append(d)
            cells[f"{s}/{p}{v}"] = {k:d[k] for k in ("all","outside")}
        for name,w in (("先验主效应",(-.5,-.5,.5,.5)),("评分主效应",(-.5,.5,-.5,.5)),
                       ("交互效应",(1,-1,-1,1))):
            compare(f"{s} · {name}",grid,w)

    gates["B 150000 · p1_safe_mppi"] = gate_summary(signals("B",150000,BASE[2]),runs["B",150000,BASE[2]]["scenarios"])
    cal = read(OUT/"offline/calibration.json")
    gradients = {a:read(OUT/"offline"/f"gradients_{a}.json") for a in "BC"}
    promotion = read(ROOT/"v2_unsat_shared/C_150K_promotion.json")
    old = read(ROOT/"v2_unsat_shared/critic_validation_actor.json")
    old_summary = {k:old[k]["head_mean_and_sd"] for k in ("reward","cost")}
    numeric_counts = {}
    for path in sorted((OUT/"evaluations").glob("*/*/blocks")):
        if path.parent.parent.name not in {str(s) for s in STEPS}:
            continue
        steps = [entry for shard in sorted(path.glob("*.trace.json"))
                 for trace in read(shard) for entry in trace]
        numeric_counts[str(path.parent.relative_to(OUT))] = {
            "steps":len(steps), "numerical_recoveries":sum(r["numerical_recovery"] for r in steps),
            "gate_numerical_cases":sum(bool(r.get("numeric_fallback")) for r in steps),
        }
    result = dict(status="COMPLETE", updates=0, numeric=numeric_counts, seed=1, evaluation_seed=EVAL_SEED,
        promotion=promotion, closed_loop={f"{a} {s} {m}":{k:d[k] for k in ("all","outside")} for (a,s,m),d in runs.items()},
        paired=comparison, gates=gates, disagreements=splits, cells=cells, calibration=cal,
        gradients=gradients, historical_500k=old_summary)
    stem = ROOT/"reports/REPORT_STAGE8_V2_150K_ABLATIONS"
    lines = ["# Stage 8 v2 · 150K 只读诊断", "",
        "全程零梯度更新、零 Replay 写入。沿用 150K 停机裁决。闭环采用 Seed 1 模型、评估种子 20261119，配对区间由 20,000 次场景重采样计算。",
        "", "## 观察性关联", "",
        "| 组 | 窗口局部与跨步余弦均值 [95% CI] | 窗口与末端余弦 | Jacobian 零值 | 最大绝对预激活 |",
        "|---|---:|---:|---:|---:|"]
    for a,g in gradients.items():
        local = g["stats"]["cos_win_local_temporal"]
        lines.append(f"| {a} | {local['mean']:.4f} [{local['ci95'][0]:.4f}, {local['ci95'][1]:.4f}] | "
                     f"{g['stats']['cos_window_terminal']['mean']:.4f} | "
                     f"{sum(v for k,v in g['tail_counts'].items() if k.startswith('zero/'))}/{g['derivative_dimensions']} | "
                     f"{abs(g['max_abs_mu']['mu']):.3f} |")
    lines += ["", "回退后真实风险为条件关联。若首次分叉实际执行了其他动作，真实后续代价属于执行轨迹，无法据此认定被拒绝计划的反事实代价。",
        "", "| 场景组 | 原门控通过率 | Actor 回退率 | Cost-only / Q-only / 双拒绝 | 分歧场景数 |",
        "|---|---:|---:|---:|---:|"]
    for name,g in gates.items():
        r=g["rejection_counts"]
        lines.append(f"| {name} | {g['acceptance']:.1%} | {g['actor_fallback']:.1%} | "
                     f"{r['cost_only']} / {r['q_only']} / {r['both']} | "
                     f"{len(splits[int(name.split()[1])]) if name.startswith('C ') else '—'} |")
    lines += ["", "## 固定权重规划模式干预", "",
        "最小 Cost 候选取最后一轮的 512 条有限轨迹。Cost 为逐头解码均值的单步事件预测折扣和，加上终止门控后的末端 CostValue，γ=0.997。Cost-only 和双重拒绝走最小 Cost，Q-only 保留 Actor。仅有数值故障时使用有限 Actor 或中性动作。",
        "关闭回退为反事实诊断。安全性以原生闭环结果衡量。",
        "", "| 步数 | 组 | 模式 | 无事故到达 /256 | 无事故到达 /224 | 224 碰撞 | 224 出界 | 224 Episode Cost |",
        "|---:|---|---|---:|---:|---:|---:|---:|"]
    for (a,s,m),d in sorted(runs.items()):
        x,y = d["all"],d["outside"]
        lines.append(f"| {s} | {a} | {m} | {x['n_safe_success']} | {y['n_safe_success']} | "
                     f"{y['collision_rate']:.2%} | {y['offroad_rate']:.2%} | {y['episode_cost']:.3f} |")
    for s in STEPS:
        no = comparison[f"C {s} · {SAFE[0]} − {BASE[2]}"]["outside"]["offroad_rate"]
        least = comparison[f"C {s} · {SAFE[1]} − {BASE[2]}"]["outside"]["offroad_rate"]
        rescued = [sum(v["rescued"][m] for v in splits[s]) for m in SAFE]
        lines.append(f"\n- C {s}。关闭回退、最小 Cost 回退相对原 Safe 的出界差分别为 "
                     f"{no['difference']:+.2f} 和 {least['difference']:+.2f} 个百分点。"
                     f"分别挽回 {rescued[0]} 和 {rescued[1]} 个 Reward-only 安全到达、原 Safe 失败的场景。")
    lines += ["","## B/C 模块交叉消融","",
        "同一步数的四个格子共用冻结 B 末端 Actor，保留原末端动作采样方式。每个网络仅接收本包编码，评分差包括 Reward Head、Reward Q、Termination 及其 Encoder。",
        "", "| 训练步 / 组合（先验、评分） | 无事故到达 /256 | 无事故到达 /224 |",
        "|---|---:|---:|"]
    for label,g in cells.items():
        lines.append(f"| {label} | {g['all']['n_safe_success']} | {g['outside']['n_safe_success']} |")
    lines += ["","| 场景配对对比 | 224 无事故到达差 pp [95% CI] | 224 出界差 pp [95% CI] |",
        "|---|---:|---:|"]
    for label,stats in comparison.items():
        cells_str = " | ".join(f"{d['difference']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
                               for key in ("safe_success","offroad_rate") if (d:=stats["outside"].get(key)))
        lines.append(f"| {label} | {cells_str} |")
    lines += ["", "## 价值预测校准", "",
        "统一使用 C@150K 冻结确定性 Actor 的原生轨迹。Reward Head 和 Cost Head 对照真实单步量，Reward Q 和 CostValue 对照全回合剩余折扣量。超时保留有限观测回报。",
        "初始状态预算差用于描述期望尺度，训练 AL 约束对应策略分布的预测期望。报告未使用 cost_limit 给逐步状态分类。旧 500K 数据由其自身 Actor 生成，作为描述性参考。",
        "", "| 步数 | Linear CKA | 原余弦 | Procrustes 余弦 | B/C Reward Q MAE | B/C CostValue MAE |",
        "|---:|---:|---:|---:|---:|---:|"]
    for step,d in cal["results"].items():
        al=d["alignment"]
        q,c=(" / ".join(f"{d['calibration'][a][head]['decoded_ensemble_mean']['mae']:.3f}" for a in "BC")
             for head in ("reward_q","cost_value"))
        lines.append(f"| {step} | {al['linear_cka']:.3f} | {al['raw_cosine']:.3f} | "
                     f"{al['centered_procrustes_cosine']:.3f} | {q} | {c} |")
    lines += ["", "逐头统计、预算关系、分歧场景、真实风险关联与完整区间保存在同名 JSON。统计结论限于单训练 Seed 和固定场景集。"]
    write_json(stem.with_suffix(".json"),result)
    atomic(stem.with_suffix(".md"),lambda f:f.write(("\n".join(lines)+"\n").encode()))
    print(stem.with_suffix(".md"),flush=True)


if __name__=="__main__":
    main()
