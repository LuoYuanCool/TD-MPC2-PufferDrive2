"""Analyze only paired scenario branches and render the gradient fidelity report."""
import csv
from itertools import combinations
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from collect import HORIZONS, OUT, RAW, ROOT, write_csv
from differentiate import DELTAS, DIRECTIONS, STRATA, quant

REPLICATES = 20_000
SEED = 20261129
EPS = {"reward": 1e-6, "cost": 1e-9}


def csv_read(name):
    with (OUT/name).open(newline="") as file:
        return list(csv.DictReader(file))


def number(x):
    if x in ("True","False"):
        return float(x=="True")
    return float(x)


def index(row):
    return int(row["state_id"]), int(row["horizon"]), float(row["delta"]), row["direction"]


def paired_rows():
    real = {}
    for row in csv_read("real_branches.csv"):
        key = (*index(row), row["side"])
        if key in real:
            raise ValueError(f"Duplicate native branch {key}")
        real[key] = row
    out = []
    for pred in csv_read("predicted_directions.csv"):
        key = index(pred)
        p, m = (real.pop((*key,sign)) for sign in ("plus","minus"))
        assert p["scenario_id"] == m["scenario_id"] == pred["scenario_id"]
        row = dict(pred)
        for name in p:
            if name in ("state_id","scenario_id","horizon","delta","direction","side") or name.startswith("base_"):
                continue
            a,b,ref = number(p[name]),number(m[name]),number(p[f"base_{name}"])
            assert ref == number(m[f"base_{name}"])
            row[f"real_plus_{name}"] = a
            row[f"real_minus_{name}"] = b
            row[f"real_base_{name}"] = ref
            row[f"real_delta_{name}"] = a-b
            row[f"real_improvement_{name}"] = a-ref
            row[f"real_reverse_{name}"] = b-ref
        out.append(row)
    assert not real
    write_csv("directional_fidelity.csv",out)
    return out


def arr(rows, key):
    return np.array([number(x[key]) for x in rows])


def signed(x, eps):
    return np.sign(np.where(abs(x)>eps,x,0.))


def interval(point, replicas):
    replicas = replicas[np.isfinite(replicas)]
    if not np.isfinite(point):
        return None, None, None
    limits = np.percentile(replicas,[2.5,97.5]) if len(replicas) else (None,None)
    return float(point), *(float(x) if x is not None else None for x in limits)


def avg(x, draw):
    return interval(x.mean(),x[draw].mean(1))


def rate(numerator, denominator, draw):
    nn = numerator[draw].sum(1)
    nm = denominator[draw].sum(1)
    result = np.divide(nn,nm,out=np.full_like(nn,np.nan,dtype=float),where=nm>0)
    return interval(numerator.sum()/denominator.sum() if denominator.any() else np.nan,result)


def rank_rows(x):
    order = np.argsort(x,axis=1,kind="stable")
    sorted_value = np.take_along_axis(x,order,axis=1)
    borders = sorted_value[:, 1:] != sorted_value[:, :-1]
    ranks = np.arange(x.shape[1])
    start = np.maximum.accumulate(np.where(np.c_[np.ones(len(x),bool),borders],ranks,0),axis=1)
    end = np.minimum.accumulate(np.where(np.c_[borders,np.ones(len(x),bool)],ranks,len(ranks)-1)[:,::-1],axis=1)[:,::-1]
    result = np.empty_like(x,dtype=float)
    np.put_along_axis(result,order,(start+end)/2,axis=1)
    return result


def corr_rows(x,y):
    dx = x-x.mean(1,keepdims=True)
    dy = y-y.mean(1,keepdims=True)
    denom = np.sqrt((dx*dx).sum(1)*(dy*dy).sum(1))
    return np.divide((dx*dy).sum(1),denom,out=np.full(len(dx),np.nan),where=denom>0)


def correlation(x,y,draw,rank=False):
    point_x, point_y = x[None],y[None]
    drawn_x, drawn_y = x[draw],y[draw]
    if rank:
        point_x,point_y = rank_rows(point_x),rank_rows(point_y)
        drawn_x,drawn_y = rank_rows(drawn_x),rank_rows(drawn_y)
    return interval(corr_rows(point_x,point_y)[0],corr_rows(drawn_x,drawn_y))


def fields(name, triple):
    return {name:triple[0],f"{name}_ci_low":triple[1],f"{name}_ci_high":triple[2]}


def stratified_stats(rows, kind, draw, scope, compare_random=None, correlate=True):
    metric = kind if scope=="episode" else f"prefix_{kind}"
    eps = EPS[kind]
    model, actual = [arr(rows,f"{place}_delta_{metric}") for place in ("model","real")]
    orient = 1 if kind=="reward" else -1
    base_diff = orient * arr(rows,f"real_improvement_{metric}")
    reverse_diff = orient * arr(rows,f"real_reverse_{metric}")
    p, a = signed(model,eps), signed(actual,eps)
    both = (p!=0)&(a!=0)
    sat = (arr(rows,"clipped_plus_fraction")>0)|(arr(rows,"clipped_minus_fraction")>0)
    counts = dict(n=len(rows),real_changed=int((a!=0).sum()),model_changed=int((p!=0).sum()),
                  informative=int(both.sum()),plus_helped=int((base_diff>eps).sum()),
                  plus_hurt=int((base_diff< -eps).sum()),minus_helped=int((reverse_diff>eps).sum()),
                  minus_hurt=int((reverse_diff< -eps).sum()),clipped_pairs=int(sat.sum()),
                  mean_effective_step_ratio=float(arr(rows,"effective_step_ratio").mean()),
                  model_gate_changed=int(arr(rows,"model_gate_changed").sum()))
    values = {"direction_accuracy":rate((p==a)&both,both,draw),
              "model_vs_real_mae":avg(abs(model-actual),draw),
              "direction_gain":avg(orient*actual,draw),
              "plus_gain_vs_base":avg(base_diff,draw),
              "minus_gain_vs_base":avg(reverse_diff,draw),
              "plus_improve_rate":avg((base_diff>eps).astype(float),draw),
              "minus_improve_rate":avg((reverse_diff>eps).astype(float),draw),
              "direction_win_among_changed":rate(orient*a>0,a!=0,draw)}
    if correlate:
        values.update(pearson=correlation(model,actual,draw),spearman=correlation(model,actual,draw,rank=True))
    else:
        values.update(pearson=(None,None,None),spearman=(None,None,None))
    if compare_random is not None:
        random_1, random_2 = compare_random
        random_central = .5*(arr(random_1,f"real_delta_{metric}")+arr(random_2,f"real_delta_{metric}"))
        random_base = .5*(arr(random_1,f"real_improvement_{metric}")+arr(random_2,f"real_improvement_{metric}"))
        values.update(gain_vs_random=avg(orient*(actual-random_central),draw),
                      plus_gain_vs_random=avg(base_diff-orient*random_base,draw),
                      random_direction_gain=avg(orient*random_central,draw),
                      random_plus_gain=avg(orient*random_base,draw))
    else:
        values.update({k:(None,None,None) for k in (
            "gain_vs_random","plus_gain_vs_random","random_direction_gain","random_plus_gain")})
    if kind=="cost":
        for label in ("incident","collision_steps","offroad_steps"):
            field = label if scope=="episode" else "prefix_"+label
            plus,minus,base = (arr(rows,f"real_{side}_{field}") for side in ("plus","minus","base"))
            results = {f"plus_{label}_rate_or_count":avg(plus,draw),
                       f"minus_{label}_rate_or_count":avg(minus,draw),
                       f"base_{label}_rate_or_count":avg(base,draw),
                       f"{label}_reduction":avg(minus-plus,draw),
                       f"{label}_reduction_vs_base":avg(base-plus,draw)}
            if compare_random is not None:
                random = .5*(arr(random_1,f"real_plus_{field}")+arr(random_2,f"real_plus_{field}"))
                results[f"{label}_reduction_vs_random"] = avg(random-plus,draw)
            else:
                results[f"{label}_reduction_vs_random"] = (None,None,None)
            values.update(results)
    return counts | {k:v for name,triple in values.items() for k,v in fields(name,triple).items()}


def ordering(parts,kind,scope,draw):
    metric = kind if scope=="episode" else f"prefix_{kind}"
    branches = [(k,side) for k in DIRECTIONS for side in ("plus","minus")]
    predicted = np.stack([arr(parts[k], f"model_{side}_{metric}") for k,side in branches],1)
    actual = np.stack([arr(parts[k], f"real_{side}_{metric}") for k,side in branches],1)
    pairwise = np.asarray(list(combinations(range(len(branches)),2)))
    p = signed(predicted[:,pairwise[:,0]]-predicted[:,pairwise[:,1]],EPS[kind])
    a = signed(actual[:,pairwise[:,0]]-actual[:,pairwise[:,1]],EPS[kind])
    relevant = (a!=0)&(p!=0)
    informativeness = relevant.sum(1)
    return fields("conditional_pair_agreement",rate(((p==a)&relevant).sum(1),informativeness,draw)) | dict(
        branch_pairs=int(p.size),true_nonties=int((a!=0).sum()),valid_pairs=int(informativeness.sum()),
        scenes_with_true_variation=int((a!=0).any(1).sum()))


def comparisons(rows):
    rng = np.random.default_rng(SEED)
    sids = {r["scenario_id"]:int(r["state_id"]) for r in rows}
    assert len(sids)==len(set(sids.values()))
    by = {index(r):r for r in rows}
    assert len(by)==len(rows)
    labels = {index(r)[0]:r["stratum"] for r in rows}
    strata = {"all":sorted(labels),"hazard":sorted(i for i,s in labels.items() if s.startswith("pre_"))}
    strata |= {s:sorted(i for i,label in labels.items() if label==s) for s in STRATA}
    result = {"reward":[],"cost":[]}
    order_stats = []
    for cohort,ids in strata.items():
        scenes = len(ids)
        draw = rng.integers(0,scenes,size=(REPLICATES,scenes))
        for h in HORIZONS:
            for d in DELTAS:
                parts = {k:[by[(i,h,d,k)] for i in ids] for k in DIRECTIONS}
                for kind in result:
                    for scope in ("episode","prefix"):
                        key = dict(cohort=cohort,horizon=h,delta=d,scope=scope,metric=kind)
                        if cohort in ("all","hazard"):
                            order_stats.append(key | ordering(parts,kind,scope,draw))
                        for k,p in parts.items():
                            ctrl = [parts[f"random_{j}"] for j in (1,2)] if k==kind else None
                            result[kind].append(key | dict(direction=k) | stratified_stats(
                                p,kind,draw,scope,ctrl,correlate=(cohort in ("all","hazard") and k==kind)))
                        if cohort!="all":
                            continue
                        p = parts[kind]
                        eligible = (arr(p,"clipped_plus_fraction")==0)&(arr(p,"clipped_minus_fraction")==0)
                        if eligible.sum()>=2:
                            index_ok = np.flatnonzero(eligible)
                            small = rng.integers(0,len(index_ok),size=(REPLICATES,len(index_ok)))
                            sub = [[parts[k][i] for i in index_ok] for k in (kind,"random_1","random_2")]
                            result[kind].append((key | dict(cohort="unclipped",direction=kind)) |
                                stratified_stats(sub[0],kind,small,scope,sub[1:]))
    write_csv("reward_gradient.csv", result["reward"])
    write_csv("cost_gradient.csv", result["cost"])
    write_csv("candidate_rank.csv", order_stats)
    return result, order_stats


def pick(result, kind, h, d, scope="episode", cohort="all"):
    return next(x for x in result[kind] if x["horizon"]==h and x["delta"]==d
                and x["cohort"]==cohort and x["scope"]==scope and x["direction"]==kind)


def gradient_stats():
    rows = csv_read("gradient_metrics.csv")
    output = []
    for h in HORIZONS:
        for name in ("reward","cost","prefix_reward","prefix_cost"):
            for step in ("sequence",*range(h)):
                items = [r for r in rows if (int(r["horizon"]),r["objective"],int(r["action_step"])) ==
                         (h,name,0 if step=="sequence" else step)]
                values = arr(items,"sequence_l2" if step=="sequence" else "l2")
                extremes = np.argsort(values)[-3:][::-1]
                output.append(dict(horizon=h,objective=name,step=step,**quant(values),
                    largest_states=" ".join(str(items[i]["state_id"]) for i in extremes),
                    imagined_termination_rate=float(arr(items,"imagined_termination").mean()),
                    action_boundary_fraction=float(arr(items,"base_boundary_fraction").mean())))
    write_csv("gradient_summary.csv",output)
    cross = []
    alignment = csv_read("gradient_alignment.csv")
    for kind in ("reward","cost","prefix_reward","prefix_cost"):
        for a,b in ((1,3),(1,5),(3,5)):
            chosen = [r for r in alignment if r["objective"]==kind and
                      (int(r["horizon_a"]),int(r["horizon_b"]))==(a,b) and r["first_action_cosine"]!=""]
            values = arr(chosen,"first_action_cosine")
            cross.append(dict(objective=kind,horizon_a=a,horizon_b=b,n=len(values),
                              median=float(np.median(values)),negative_fraction=float((values<0).mean())))
    return rows, output, cross


def save_figures(rows, comparisons, model_stats):
    colors = dict(reward="#006D77",cost="#A23E48")
    fig,axes = plt.subplots(1,2,figsize=(9.4,3.8),layout="constrained")
    for ax,name in zip(axes,("reward","cost")):
        vals=[arr([r for r in rows if r["objective"]==name and int(r["horizon"])==h and
                   int(r["action_step"])==0],"sequence_l2") for h in HORIZONS]
        ax.boxplot([np.maximum(v,1e-12) for v in vals],tick_labels=[str(h) for h in HORIZONS],
                   patch_artist=True,boxprops=dict(facecolor=colors[name],alpha=.45))
        ax.set(yscale="log",xlabel="Horizon",ylabel="Action-sequence gradient L2",title=name.title())
        ax.grid(axis="y",alpha=.3)
    fig.savefig(OUT/"gradient_distribution.png",dpi=170)
    plt.close(fig)

    directions = csv_read("directional_fidelity.csv")
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,kind in zip(axes,("reward","cost")):
        for n in (1,3,5):
            sample=[r for r in directions if int(r["horizon"])==n
                    and float(r["delta"])==.05 and r["direction"]==kind]
            x = arr(sample,f"model_delta_{kind}")
            y = arr(sample,f"real_delta_{kind}")
            ax.scatter(x,y,alpha=.47,s=13,label=f"H={n}")
        ax.axhline(0,c="0.6",lw=1)
        ax.axvline(0,c="0.6",lw=1)
        ax.set(xlabel="World-model difference",ylabel="Native branch difference",title=kind.title())
        ax.legend(frameon=False)
    fig.savefig(OUT/"gradient_fidelity.png",dpi=170)
    plt.close(fig)

    fig,axes = plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for ax,kind in zip(axes,("reward","cost")):
        for d, color in zip(DELTAS,("#006D77","#A23E48")):
            items=[pick(comparisons,kind,h,d) for h in HORIZONS]
            mid=np.asarray([x["direction_accuracy"] for x in items],dtype=float)
            lo=np.asarray([x["direction_accuracy_ci_low"] for x in items],dtype=float)
            hi=np.asarray([x["direction_accuracy_ci_high"] for x in items],dtype=float)
            ax.errorbar(HORIZONS,mid,yerr=np.maximum(0,np.array([mid-lo,hi-mid])),
                        marker="o",label=f"delta={d}",color=color,capsize=3)
        ax.axhline(.5,c="0.6",lw=1,ls=":")
        ax.set(xlabel="Horizon",ylabel="Agreement (non-tied pairs)",title=kind.title(),ylim=(0,1.05),xticks=HORIZONS)
        ax.legend(frameon=False)
    pred = model_stats["predictions"]
    for key,label in (("latent_nrmse","Dynamics"),("persistence_nrmse","Persistence")):
        axes[2].plot(HORIZONS,[pred[str(h)][key] for h in HORIZONS],marker="o",label=label)
    axes[2].set(xlabel="Horizon",ylabel="Latent NRMSE",title="Forward prediction",xticks=HORIZONS)
    axes[2].legend(frameon=False)
    fig.savefig(OUT/"horizon_comparison.png",dpi=170)
    plt.close(fig)


def fmt(x, n=3):
    return "—" if x is None or not math.isfinite(x) else f"{x:.{n}f}"


def ci(row,key,scale=1, digits=3):
    values = [row[x] for x in (key,f"{key}_ci_low",f"{key}_ci_high")]
    if any(x is None for x in values):
        return "—"
    x,low,high = [scale*v for v in values]
    return f"{x:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def table(header, rows):
    return "\n".join(["| "+" | ".join(header)+" |","|"+"|".join("---" for _ in header)+"|",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def robust(rows,kind,h,scope):
    for d in DELTAS:
        x = pick(rows,kind,h,d,scope)
        if (x["informative"]<20 or (x["direction_accuracy_ci_low"] or 0)<=.5
                or (x["plus_gain_vs_random_ci_low"] or 0)<=0
                or (x["plus_gain_vs_base_ci_low"] or 0)<=0):
            return False
    return True


def replay_comparison():
    path = ROOT/"evaluations/full_spowl/step-10000000.json"
    archived = {r["map_id"]:r for r in json.loads(path.read_text())["scenarios"]}
    counts = dict(length=0,success=0,collision=0,offroad=0,outcome=0,length_or_outcome=0)
    for file in RAW.glob("validation-*.npz"):
        with np.load(file) as d:
            for i, mid in enumerate(d["map_id"]):
                r = archived[mid]
                values = dict(length=d["length"][i]!=r["episode_length"],
                              success=d["term"][i].any()!=r["success"],
                              collision=(d["event"][i]==1).any()!=r["collision_rate"],
                              offroad=(d["event"][i]==2).any()!=r["offroad_rate"])
                outcome = any(values[k] for k in ("success","collision","offroad"))
                values.update(outcome=outcome,length_or_outcome=outcome or values["length"])
                for k,v in values.items():
                    counts[k]+=int(v)
    return counts


def numeric_fidelity(rows):
    table = []
    for h in HORIZONS:
        for d in DELTAS:
            for k in ("reward","cost"):
                batch = [r for r in rows if int(r["horizon"])==h and float(r["delta"])==d and r["direction"]==k]
                lin = signed(arr(batch,f"linear_delta_{k}"),EPS[k])
                fd = signed(arr(batch,f"model_delta_{k}"),EPS[k])
                non_tied = (lin!=0)&(fd!=0)
                clip = (arr(batch,"clipped_plus_fraction")>0)|(arr(batch,"clipped_minus_fraction")>0)
                table.append(dict(horizon=h,delta=d,objective=k,n=len(batch),compared=int(non_tied.sum()),
                                  matched=int(((lin==fd)&non_tied).sum()),clipped=int(clip.sum()),
                                  effective_step_ratio=float(arr(batch,"effective_step_ratio").mean()),
                                  changed_model_gate=int(arr(batch,"model_gate_changed").sum())))
    return table


def render(summary, stats, ordering, magnitudes, cross, checks, actor, native, internal):
    snapshot_count=sum(x["identical_snapshot_restores"] for x in checks)
    nominal_count=sum(x["duplicate_baselines"] for x in checks)
    obs_error=max(x["prefix_obs_max"] for x in checks)
    reward_error=max(x["prefix_ddr_max"] for x in checks)
    reward_h=[h for h in HORIZONS if robust(stats,"reward",h,"episode")]
    local_h=[h for h in HORIZONS if robust(stats,"reward",h,"prefix")]
    cost_h=[h for h in HORIZONS if robust(stats,"cost",h,"episode")]
    if reward_h:
        advice=f"Reward 梯度支持在 H={max(reward_h)} 内进入有限范围的 BPTT 验证。"
    elif local_h:
        advice=f"Reward 梯度仅支持 H={max(local_h)} 的局部动作评分。当前完整余程证据不足以进入 Actor BPTT。"
    else:
        advice="当前 Reward 动作梯度的真实指导价值不足以进入 Actor BPTT。H=1、3、5 均未达到采用标准。"
    advice+= "安全成本梯度通过了以下完整余程视野的对照 " + str(cost_h)+"。" if cost_h else "Cost 继续使用现有安全约束和规划复核。"
    jac = summary["jacobians"]
    top = [("Dynamics ∂z′/∂z","dynamics_z"),("Dynamics ∂z′/∂a","dynamics_action"),
           ("Reward Head ∂r/∂a","reward_head"),("Cost Head ∂c/∂a","cost_head"),
           ("Reward Q ∂Q/∂a","reward_q_ensemble_mean"),("Online Cost Value ∂C/∂a","online_cost_value"),
           ("Target Cost Value ∂C′/∂a","target_cost_value")]
    prediction = summary["predictions"]
    text = [
        "# Structured SPOWL-V1 动作梯度可信度",
        advice,
        f"Reward 的完整余程同向率在三个视野均接近随机方向的判定基准。两种扰动下，"
        "正向比两个随机对照平均更好的配对区间均覆盖零。"
        "Cost 的真实事件反馈更稀疏，完整余程和仅前 H 步的比较都需保留平局。"
        if not reward_h and not local_h and not cost_h else "正式结果与配对区间见下表。",
        "## 实验协议",
        f"只读加载 10M 最终 checkpoint，固定验证种子 20261119。关闭 CUDA Graph 的 eager 规划回放使用原有 256 个场景。"
        f"与归档相比 {native['length_or_outcome']}/256 场景至少一项有差异。"
        f"回合长度不同 {native['length']} 场，任一到达、碰撞或出界标记不同 {native['outcome']} 场。"
        "诊断从本轮实际回放状态出发，场景身份与历史一致，分支比较在同一次回放内部完成。",
        f"选 {summary['anchors']} 个不同场景，各取一个目标外起步的状态。正常、近前车、近道路边界、碰撞前、出界前各 16 个。"
        "邻车和道路边界分组基于原生观测几何估计。每个状态在三个 H、两个扰动幅度下比较 Reward 上行、Cost 下行和两个随机方向，均有正反分支。"
        "沿用原生 DDR-v1 与单位事件 Cost。归一化动作按环境范围裁剪，并记录有效扰动和未裁剪子集。",
        f"所有 {snapshot_count:,} 次快照恢复通过原生车辆状态、缓冲区、背景 LSTM、DDR 历史、观测、步数与随机状态比对。"
        f"{nominal_count} 次重复基线逐步数组一致。重放前缀的最大观测和 DDR 误差分别为 {obs_error:.3g} 和 {reward_error:.3g}。",
        "模型使用冻结的 Reward Q 两头平均，每状态固定一对头，Cost Head 和 Online Cost Value 各平均五头。"
        "终端策略取确定性 tanh 均值，真实分支执行被测 H 步序列后，同样用确定性 Actor 延续到原生到达或时限。"
        "同一转移的奖励和成本先计入，成功门控用于后续步骤。"
        "实车到固定验证时限即停止累计，模型终端价值仍按原式计算。"
        "报告也列出仅前 H 步、两侧都去掉终端价值的结果。分支在实际终止或截断后停止执行。"
        "奖励折扣为 0.95，安全成本折扣为 0.997。"

        "所有区间以场景为单位做 20,000 次配对 Bootstrap。条件方向一致率忽略模型或实测持平的对，Cost 平局保留计数。"
        "本样本刻意覆盖高危状态，汇总比例反映这批选定场景。",
        "## 计算图和冻结参数梯度",
        "原更新由 Encoder 和 Dynamics 构造潜状态序列，调用 `update_pi(zs.detach(), task)`。"
        "Actor 由各给定潜状态产生动作，梯度经 Q、Cost Value 和熵项返回 Actor。"
        "本次展开在每一步让 Actor 依赖上一步 Dynamics 输出。冻结参数仍保留输入导数，只有离散到达门控显式停止梯度。",
        "```text\n原 Actor 更新  真实观测 → Encoder → Dynamics → zs → detach → Actor → Q / Cost Value → Actor 梯度\n"
        "本次诊断      z0 → Actor → a0 → Dynamics → z1 → Actor → a1 → … → 累计 Reward、Cost 和终端价值\n"
        "              ↑______________________________________________________________ 多步反传\n```",
        "Dynamics 沿用拼接输入、原网络与 SimNorm 的分组 softmax。Reward、Q 和成本头均经 softmax 的 bin 期望，再经 symexp 恢复。"
        "求导在归一化动作空间进行。原规划入口由 no_grad 包裹，本诊断仅复用模型组件构建可微图。"
        "动作边界裁剪用于生成试验分支。所有梯度通过 autograd.grad 读取，模型参数无梯度残留。",
        f"即时成本头有 {jac['cost_head']['zeros']}/80 个状态梯度范数低于 1e-10。其余路径的逐状态范数均高于该阈值。",
        table(["路径","中位 L2","P95 L2","最大 L2","整条非有限 /80","零导数元素占比"],
              [[label,fmt(jac[key]["median"],5),fmt(jac[key]["p95"],5),fmt(jac[key]["maximum"],5),
                jac[key]["nonfinite"],f'{100*jac[key]["zero_element_fraction"]:.2f}%'] for label,key in top]),
        "## 开环前向预测",
        "按整个固定集潜变量各维标准差归一化，尺度下限 0.001。潜状态误差取第 H 步终点，Reward 和 Cost MAE 取前 H 步平均。"
        "Termination 为预测转移后的原生到达，召回与误报按 0.5 阈值统计。",
        table(["H","真实窗口","Latent NRMSE","持久预测 NRMSE","误差比","余弦","Reward MAE","Cost MAE","到达准确率","到达 PR-AUC","到达召回","误报率"],
              [[h,prediction[str(h)]["n"],*[fmt(prediction[str(h)][k],4) for k in ("latent_nrmse","persistence_nrmse","latent_ratio",
                "latent_cosine","reward_mae","cost_mae","termination_accuracy","termination_pr_auc","termination_recall","termination_fpr")]] for h in HORIZONS]),
        "## 真实动作方向",
        "完整余程回报包含前 H 步和公共 Actor 续跑。右侧差值为正向相对同一基准的改善，再减去两个随机正向的平均改善。"
        "Cost 方向的正值表示成本降低。下表区间使用固定场景配对，各组完整数据和前 H 步结果见 CSV。",
    ]
    for kind,label in (("reward","Reward"),("cost","Cost")):
        rows = [pick(stats,kind,h,d) for h in HORIZONS for d in DELTAS]
        text += [f"### {label}",
            table(["H","δ","实测有变化 /80","模型与实测同向 %","Pearson","Spearman","正向改善 /80",
                "反向改善 /80","方向正减反的改善","正向相对随机改善"],
                [[x["horizon"],x["delta"],x["real_changed"],ci(x,"direction_accuracy",100,1),ci(x,"pearson",digits=2),
                  ci(x,"spearman",digits=2),x["plus_helped"],x["minus_helped"],ci(x,"direction_gain"),
                  ci(x,"plus_gain_vs_random")] for x in rows])]
    text += [
        "### 局部动作与安全事件",
        table(["H","δ","前 H 步 Reward 同向 %","前 H 步 Reward 正向相对随机改善","前 H 步 Cost 非平局",
               "全程 Cost 事故率（正向 / 反向 / 原动作）","Cost 正向平均碰撞 / 出界步数","8 个候选 Cost 排序一致 %"],
              [[h,d,ci(pick(stats,"reward",h,d,"prefix"),"direction_accuracy",100,1),
                ci(pick(stats,"reward",h,d,"prefix"),"plus_gain_vs_random"),
                pick(stats,"cost",h,d,"prefix")["real_changed"],
                " / ".join(fmt(x[f"{k}_incident_rate_or_count"]*100,1)+"%" for k in ("plus","minus","base")),
                f'{x["plus_collision_steps_rate_or_count"]:.2f} / {x["plus_offroad_steps_rate_or_count"]:.2f}',
                ci(next(r for r in ordering if (r["cohort"],r["horizon"],r["delta"],r["scope"],r["metric"])==
                   ("all",h,d,"episode","cost")),"conditional_pair_agreement",100,1)]
               for h in HORIZONS for d in DELTAS for x in [pick(stats,"cost",h,d)]]),
        "### 模型内部有限差分与动作边界",
        "比较自动求导在实际裁剪后扰动方向上的一阶投影与模型有限差分的符号。模型内部吻合度与实车吻合度分别统计。"
        "H=5 在本样本上多数完整序列至少有一维被裁剪。未裁剪子集单独保存在 Reward 和 Cost CSV。",
        table(["H","δ","目标","模型内部同向 / 有效","涉及裁剪 /80","实际步长 / 名义步长","正负门控不同"],
              [[v["horizon"],v["delta"],v["objective"],f'{v["matched"]}/{v["compared"]}',v["clipped"],
                fmt(v["effective_step_ratio"]),v["changed_model_gate"]] for v in internal]),
        "## 梯度随视野的变化",
        table(["H","目标","整段 L2（中位 / P95 / 最大）","零","非有限","基础动作边界维度","模型到达截断","最大范数状态 ID"],
              [[r["horizon"],r["objective"]," / ".join(fmt(r[k],4) for k in ("median","p95","maximum")),
                r["zeros"],r["nonfinite"],fmt(r["action_boundary_fraction"]*100,1)+"%",
                fmt(r["imagined_termination_rate"]*100,1)+"%",r["largest_states"]]
               for r in magnitudes if r["step"]=="sequence" and r["objective"] in ("reward","cost")]),
        table(["目标","视野对","首动作梯度余弦中位数","反向比例"],
              [[r["objective"],f'{r["horizon_a"]}↔{r["horizon_b"]}',fmt(r["median"]),
                fmt(100*r["negative_fraction"],1)+"%"] for r in cross if r["objective"] in ("reward","cost")]),
        "## Actor 连续展开干跑",
        f"Checkpoint λ={summary['lagrange_multiplier']:.6g}，μ={summary['penalty_multiplier']:.6g}，"
        f"Cost Limit={summary['exact_config_cost_limit']:.10f}。组合目标为 −J_R 加原增广拉格朗日项。"
        "仅计算梯度，未启用优化器更新。各层的零梯度列包括确定性均值推理下未被使用的方差输出。",
        table(["H","Actor Reward 梯度 L2","Actor Cost 梯度 L2","组合梯度 L2","预测平均 Cost","λ+μg","约束激活"],
              [[r["horizon"],*[fmt(float(next(x["total_norm"] for x in actor if int(x["horizon"])==r["horizon"] and
                x["objective"]==kind)),5) for kind in ("reward","cost","constrained_loss")],fmt(r["predicted_cost"],5),
                fmt(r["eta"],5),r["active"]] for r in summary["actor_gate"]]),
        "## 判定标准",
        "完整余程的 BPTT 证据要求两个扰动幅度分别满足至少 20 对有效比较、真实同向率区间下界超过 50%、"
        "正向相对原动作及随机对照的真实改善区间下界均为正。局部前 H 步获得支持时，仅用于相同局部视野的评价。"
        "前向指标、autograd 有限性、方向对照和策略结论分别判定。",
        "[逐对分支数据](directional_fidelity.csv) · [Reward](reward_gradient.csv) · [Cost](cost_gradient.csv) · "
        "[Actor 各层](actor_gradient.csv) · [前向误差](prediction_error.csv) · [梯度分布](gradient_distribution.png) · "
        "[方向对比](gradient_fidelity.png) · [视野对比](horizon_comparison.png)",
    ]
    (OUT/"REPORT.md").write_text("\n\n".join(text)+"\n")
    return dict(reward_supported_horizons=reward_h,prefix_reward_supported_horizons=local_h,
                cost_supported_horizons=cost_h,recommendation=advice)


def main():
    rows = paired_rows()
    data, order_stats = comparisons(rows)
    gradient_rows, magnitude, alignment = gradient_stats()
    model_stats = json.loads((OUT/"model_summary.json").read_text())
    checks = json.loads((OUT/"snapshot_checks.json").read_text())
    historical = replay_comparison()
    internal = numeric_fidelity(rows)
    decisions = render(model_stats,data,order_stats,magnitude,alignment,checks,csv_read("actor_gradient.csv"),
                       historical,internal)
    save_figures(gradient_rows,data,model_stats)
    result = dict(model=model_stats,bootstrap=dict(seed=SEED,replicates=REPLICATES),
                  histories=checks,archive_comparison=historical,gradient_norms=magnitude,first_action_alignment=alignment,
                  model_finite_difference=internal,decision=decisions,
                  main={k:[pick(data,k,h,d) for h in HORIZONS for d in DELTAS] for k in data})
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    print(decisions["recommendation"],flush=True)


if __name__ == "__main__":
    main()
