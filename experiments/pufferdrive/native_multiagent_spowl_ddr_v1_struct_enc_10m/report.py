"""Generate fixed-scene paired statistics and the final SPOWL report."""
import csv
import json

import numpy as np

from spowl_agent import ROOT, BASE, MODES, MILESTONES, read, atomic_json

FINAL = MILESTONES[-1]
FIELDS = (("到达率","success",100),("无事故到达率","safe_success",100),
          ("碰撞率","collision_rate",100),("出界率","offroad_rate",100),
          ("超时率","timeout_rate",100),("DNF","dnf_rate",100),
          ("路线完成度","route_completion",100),("车速 m/s","average_speed",1),
          ("原生回报","episode_reward",1),("DDR-v1 回报","ddr_episode_return",1),
          ("未折扣 Episode Cost","episode_cost",1),("采样加权折扣 Cost-to-go","cost_to_go",1),
          ("Cost Limit 违规比例","budget_violation",100))


def evaluation(mode,step=FINAL):
    return read(ROOT/"evaluations"/mode/f"step-{step:08d}.json")


def dump_csv(path,rows):
    with path.open("w",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def flat(record,outside=False):
    m=record["outside" if outside else "metrics"]
    c=record["outside_discounted_cost" if outside else "discounted_cost"]
    return dict(step=record["step"],mode=record["mode"],**m,cost_to_go=c["mean"],
                budget_violation=c["violation_rate"],eligible_episodes=c["eligible_episodes"])


def paired(records):
    tables = {name:{(r["scenario_id"],r["target_track_id"]):r for r in out["scenarios"]}
              for name,out in records.items()}
    base = tables["baseline"]
    keys = list(base)
    assert len(keys)==256
    identity=("map_id","target_entity_index","start_goal_distance")
    for t in tables.values():
        assert t.keys()==base.keys() and all(all(t[k][f]==base[k][f] for f in identity) for k in keys)
    archived = {}
    with (BASE/"per_scene_10m_mppi.csv").open() as file:
        for r in csv.DictReader(file):
            archived[(r["scenario_id"],int(r["target_track_id"]))]=r
    assert archived.keys()==base.keys()
    changes = {f:sum(base[k][f]!=(archived[k][f]=="True") for k in keys)
               for f in ("success","collision_rate","offroad_rate")}
    rng=np.random.default_rng(20261125)
    results={}
    contrasts=[(mode,"baseline") for mode in MODES]+[("reward_mppi","actor_only"),("full_spowl","reward_mppi")]
    for n,matched in ((256,keys),(224,[k for k in keys if base[k]["start_goal_distance"]>=2])):
        assert len(matched)==n
        draw=rng.integers(0,n,(20_000,n))
        result={}
        for a,b in contrasts:
            result[a+" minus "+b]={}
            for _,metric,scale in FIELDS[:-2]:
                delta=np.array([float(tables[a][k][metric])-float(tables[b][k][metric]) for k in matched])*scale
                result[a+" minus "+b][metric]=dict(difference=float(delta.mean()),
                    ci95=np.quantile(delta[draw].mean(1),[.025,.975]).tolist(),unit="pp" if scale==100 else "native")
        results[n]=result
    return dict(seed=20261125,replicates=20_000,training_seed=1,changed_archive_rows=changes,comparisons=results)


def plot(curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    x=[m["step"]/1e6 for m in curve]
    for key,label in (("safe_success","Safe arrival"),("collision_rate","Collision"),("offroad_rate","Off-road")):
        axes[0].plot(x,[100*m[key] for m in curve],marker="o",label=label)
    axes[0].set_ylabel("All validation scenes (%)")
    axes[1].plot(x,[m["cost_to_go"] for m in curve],marker="o",label="Weighted cost-to-go")
    axes[1].axhline(read(ROOT/"configs/cost-budget.json")["cost_limit"],ls="--",color="#775688",label="Cost limit")
    for ax in axes:
        ax.legend(frameon=False)
        ax.set_xlabel("Target-vehicle training steps (M)")
        ax.grid(alpha=.25)
    fig.savefig(ROOT/"results/learning_curves.png",dpi=170)
    plt.close(fig)


def table(header,rows):
    return "\n".join(["| "+" | ".join(header)+" |","|"+"|".join("---" for _ in header)+"|",
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def format_value(value,scale=1):
    return "—" if value is None else (f"{100*value:.2f}%" if scale==100 else f"{value:.4f}")


def contrast_rows(comparison):
    metrics = (("无事故到达","safe_success",224),("碰撞","collision_rate",256),
               ("出界","offroad_rate",256),("路线完成度","route_completion",256),
               ("速度 m/s","average_speed",256))
    contrasts = ("full_spowl minus baseline","reward_mppi minus actor_only","full_spowl minus reward_mppi")
    labels = ("Full SPOWL − 结构化 TD-MPC2","Reward MPPI − Actor-only","Full SPOWL − Reward MPPI")
    output = []
    for label,contrast in zip(labels,contrasts):
        row = [label]
        for _,metric,count in metrics:
            entry = comparison["comparisons"][count][contrast][metric]
            delta = entry["difference"]
            low,high = entry["ci95"]
            row.append(f"{delta:+.2f} [{low:+.2f}, {high:+.2f}]")
        output.append(row)
    return table(["前者减后者",*[f"{label} /{n}" for label,_,n in metrics]],output)


def main():
    finished=read(ROOT/"logs/complete.json")
    smoke=read(ROOT/"smoke/logs/complete.json")
    budget=read(ROOT/"configs/cost-budget.json")
    assert finished["steps"]==finished["updates"]==FINAL
    output=ROOT/"results"
    records={m:evaluation(m) for m in ("baseline",*MODES)}
    main_rows=[flat(r) for r in records.values()]
    outside_rows=[flat(r,True) for r in records.values()]
    curve=[flat(evaluation("full_spowl",step)) for step in MILESTONES]
    milestones=[]
    with (ROOT/"logs/training.jsonl").open() as file:
        for line in file:
            r=json.loads(line)
            if r["ego_steps"] in MILESTONES:
                milestones.append(r)
    comparison=paired(records)
    atomic_json(output/"paired.json",comparison)
    atomic_json(output/"summary.json",dict(history=budget,smoke=smoke,training=finished,training_milestones=milestones,
                evaluation={m:{k:v for k,v in r.items() if k!="scenarios"} for m,r in records.items()}))
    dump_csv(output/"summary.csv",main_rows)
    dump_csv(output/"outside224.csv",outside_rows)
    dump_csv(output/"learning_curve.csv",curve)
    plot(curve)
    names=["结构化 TD-MPC2 MPPI","Actor-only","Reward MPPI","Full SPOWL"]
    headers=["指标",*names]
    raw=records["full_spowl"]
    pred=raw["predictions"]
    plan=raw["planning"]
    stats=finished["metrics"]
    baseline_safe=round(records["baseline"]["outside"]["safe_success"]*224)
    full_safe=round(raw["outside"]["safe_success"]*224)
    resume_lines=[line for line in (ROOT/"logs/console.log").read_text().splitlines() if line.startswith("Resumed ")]
    text=[
        "# Structured SPOWL-V1 在 PufferDrive 2.0 的实验结果",
        "复用原结构化 Encoder、DDR-v1 和冻结背景 PPO。Cost 为原生碰撞或出界事件。"
        "实现参考 [SPOWL 论文](https://arxiv.org/abs/2506.04828) 及 [官方实现](https://github.com/AIRI-Institute/SPOWL)。",
        f"历史 10M Replay 验证了 Event、Truncated 和转移对齐。{budget['valid_transitions']:,} 条实际转移含 "
        f"{budget['event_counts']['collision']:,} 个碰撞、{budget['event_counts']['offroad']:,} 个出界标记。"
        f"精确枚举 {budget['eligible_episodes']:,} 个回合的 {budget['legal_windows']:,} 个窗口，"
        f"得到固定 Cost Limit **{budget['cost_limit']:.10f}**，γc=0.997。",
        f"独立烟测 {smoke['steps']:,} 步。正式训练从零完成 {finished['steps']:,} 步与 {finished['updates']:,} 次更新，"
        f"运行 {finished['seconds']/3600:.2f} 小时，GPU 为 {finished['gpu']}。续训恢复 {len(resume_lines)} 次，"
        f"数值失败回合 {finished['numeric_failures']:,}。",
        "## 固定 256 场景",
        table(headers,[[title,*[format_value(r[key],scale) for r in main_rows]] for title,key,scale in FIELDS]),
        "## 224 个目标外起步场景",
        table(headers,[[title,*[format_value(r[key],scale) for r in outside_rows]] for title,key,scale in FIELDS
                       if key in ("success","safe_success","collision_rate","offroad_rate","route_completion","cost_to_go","budget_violation")]),
        f"目标外无事故到达为 Full SPOWL {full_safe}/224，结构化 TD-MPC2 {baseline_safe}/224。",
        "## 配对差值与 95% Bootstrap 区间",
        contrast_rows(comparison),
        "比率差使用百分点，速度差使用 m/s。区间按相同场景和目标车辆配对，训练仅 Seed 1。",
        "## 安全机制与成本模型",
        f"Full SPOWL 规划接受率 {format_value(plan.get('plan_accepted'),100)}，"
        f"Actor 回退率 {format_value(plan.get('policy_fallback'),100)}，"
        f"无改进迭代比例 {format_value(plan.get('no_improvement'),100)}。Bootstrap 实际改变 "
        f"{plan.get('bootstrap_changed_actions','—')} 个动作，占 {format_value(plan.get('bootstrap_changed_action_rate'),100)}。"
        f"即时成本事件 AP 为 "
        f"{format_value(pred.get('immediate_cost_ap'))}，MAE 为 {format_value(pred.get('immediate_cost_mae'))}。"
        f"实际执行动作的 Cost Value 与真实余程成本 Pearson r 为 {format_value(pred.get('long_term_pearson'))}。"
        "该相关性描述闭环实际执行动作的预测表现，同一状态的替代动作价值仍需反事实分支才能区分。",
        f"训练最终 Lambda 为 {stats['lagrange_multiplier']:.6g}、Mu 为 {stats['penalty_multiplier']:.6g}。"
        "采样加权成本以完整余程为目标，权重沿用回合均匀、窗口均匀、位置均匀。各损失和成本分布见汇总 JSON。",
        "原始基线补测真实 Cost-to-go，并用历史 CSV 核对身份和指标。三种 SPOWL 推理模式共用同一最终权重。"
        "置信区间按相同场景和目标车辆配对，分别覆盖 256 和 224 场景，训练仅 Seed 1。",
        "[汇总 CSV](results/summary.csv) · [配对区间](results/paired.json) · [学习曲线](results/learning_curves.png) · "
        "[详细指标](results/summary.json) · [成本预算](configs/cost-budget.json)",
    ]
    (ROOT/"REPORT.md").write_text("\n\n".join(text)+"\n")
    print("SPOWL report complete.",flush=True)


if __name__=="__main__":
    main()
