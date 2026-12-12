"""CPU-only C_v6 telemetry. Run after both routes have written logs/complete.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ROUTES = ("Global", "Deadline")
MILESTONES = (50_000, 100_000, 150_000, 200_000)
COUNTS = ("gradient_updates", "total_world_steps", "training_world_steps",
          "agent_transitions", "training_agent_transitions", "replay_committed_transitions",
          "replay_total_rows", "train_seconds")
LOSSES = ("consistency_loss", "reward_loss", "value_loss", "termination_loss",
          "cost_loss", "cost_value_loss", "total_loss", "pi_loss")
SEMANTICS = {
    "series": "At update 16, then one batch every 2,000 updates. Not averages over intervening updates.",
    "c_emp": "empirical.c_emp at actual refreshes only, from complete recent first lives. C_v6 excludes successors of true task ends. C_v4 used H+1 positions including terminal ones.",
    "c_emp_100k": "Fixed baseline from the 100K refresh. After 100K this is metrics.empirical_cost.",
    "d_k": "Budget from the 100K calibration onwards. Calibration occurs after update 100K. d_k_logged retains literal pre-activation zeros.",
    "cost_batch": "Actor CostValue across mixed Replay. Distinct policy, states and weights from c_emp. Differences are descriptive.",
    "g_R": "Actor base loss gradient including entropy, before Lagrangian normalization.",
    "g_C_weighted": "lambda_eff times cost-gradient norm before the common normalization.",
    "cos_gR_gC": "Negative means locally opposing loss gradients. When lambda_eff is zero, the cost gradient does not contribute.",
    "updates_per_second": "Formal updates / trainer seconds, including warmup and checkpoint I/O, excluding evaluation.",
    "C_v4": "Reference truncated at its 200K training log entry, excluding any later evaluation/checkpoint time.",
}


def read_series(path, route):
    rows = []
    calibrated = None
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            k = record["gradient_updates"]
            if k > MILESTONES[-1]:
                break
            emp, m = record["empirical"], record["metrics"]
            fresh = k == 16 or k in MILESTONES
            if fresh and int(emp["next_absolute_row"]) != int(record["replay_total_rows"]):
                raise ValueError(f"Stale experience cost at {route} update {k}")
            if k == 100_000:
                calibrated = emp["c_emp"]
            if k > 100_000 and not np.isclose(m["empirical_cost"], calibrated):
                raise ValueError(f"Calibration changed at {route} update {k}")
            row = dict(route=route, step=k, timestamp=record["timestamp"],
                       **{c: record[c] for c in COUNTS}, **m, **record["grad_diag"])
            row.update(d_k_logged=m["d_k"], d_k=(calibrated if k <= 100_000 else m["d_k"]),
                       c_emp=emp["c_emp"] if fresh else None, c_emp_100k=calibrated,
                       c_emp_refresh=fresh, unique_maps=record["map_sampling"]["unique_maps"])
            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.step.is_monotonic_increasing or df.step.duplicated().any() or not set(MILESTONES) <= set(df.step):
        raise ValueError(f"Missing or duplicate telemetry milestones in {path}")
    df["cost_batch_minus_c_emp"] = df.cost_batch - df.c_emp
    df["ema_minus_budget"] = df.ema_cost - df.d_k
    return df


def distribution(x):
    return dict(mean=float(x.mean()), min=float(x.min()), median=float(x.median()),
                max=float(x.max()), p95=float(x.quantile(.95)))


def window(df, after):
    part = df[df.step > after]
    active = part.lambda_eff > 0
    opposes = part.cos_gR_gC < 0
    larger = part.grad_ratio_rho_g > 1
    fields = ("reward_q_mean", "reward_q_p05", "reward_q_p95", "pi_scale",
              "cost_batch", "ema_cost", "d_k", "I", "lambda_pid", "lambda_eff",
              "g_R", "g_C_raw", "g_C_weighted", "grad_ratio_rho_g", "cos_gR_gC") + LOSSES
    return dict(after=after, n=len(part), gradient_ratio_gt1=float(larger.mean()),
                negative_cosine=float(opposes.mean()), nonzero_safety_weight=float(active.mean()),
                opposing_and_larger=float((opposes & larger).mean()),
                ema_over_budget=float((part.ema_minus_budget > 0).mean()),
                **{k: distribution(part[k]) for k in fields})


def summarize(df, final):
    if int(final["gradient_updates"]) != MILESTONES[-1]:
        raise ValueError("Expected completed 200K route")
    counts = {key: final[key] for key in COUNTS}
    counts.update(warmup_world_steps=counts["total_world_steps"]-counts["training_world_steps"],
                  updates_per_second=counts["gradient_updates"]/counts["train_seconds"])
    milestones = df[df.step.isin(MILESTONES)]
    records = json.loads(milestones.to_json(orient="records", double_precision=14))
    return dict(counts=counts, milestones={str(record["step"]):record for record in records},
                active_100k_200k=window(df, 100_000), late_150k_200k=window(df, 150_000),
                early_0k_100k={name:distribution(df.loc[df.step <= 100_000, name]) for name in LOSSES},
                **{name:distribution(df[name]) for name in ("reward_q_mean","pi_scale","total_loss")},
                c_emp_100k=float(df.c_emp_100k.iloc[-1]),
                end_budget_fraction=float(df.d_k.iloc[-1]/df.c_emp_100k.iloc[-1]) if df.c_emp_100k.iloc[-1] else None)


def markdown(data):
    text = ["## 训练成本与安全梯度", "",
            "| 路线 | 世界步（含热身） | 正式更新 | 全车转移（含热身） | 正式期全车转移 | 首生写入累计 | 训练时长 | 更新/秒 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for route in (*ROUTES, "combined"):
        c = data[route]["counts"]
        sec = round(c["train_seconds"])
        text.append(f"| {'两路线合计' if route=='combined' else route} | {c['total_world_steps']:,} | "
                    f"{c['gradient_updates']:,} | {c['agent_transitions']:,} | {c['training_agent_transitions']:,} | "
                    f"{c['replay_committed_transitions']:,} | {sec//3600}:{sec//60%60:02d}:{sec%60:02d} | {c['updates_per_second']:.2f} |")
    text.extend(["", "每条路线先采集 10K 世界步。训练计时含热身与存档，扣除闭环评估。全车转移包括重生车辆，首生写入只统计已完成的首生轨迹。", "",
                 "| 路线 | 更新 | 经验成本 | 批预测 | EMA | 预算 | 积分 | β | λ PID | λ 有效 | Q 均值 [P05, P95] | π 尺度 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for route in (*ROUTES, "C_v4"):
        for step, r in data[route]["milestones"].items():
            if route == "C_v4" and step != "200000":
                continue
            budget = "—" if r["d_k"] is None else f"{r['d_k']:.3f}"
            text.append(f"| {route} | {int(step)//1000}K | {r['c_emp']:.3f} | {r['cost_batch']:.3f} | "
                        f"{r['ema_cost']:.3f} | {budget} | {r['I']:.3f} | {r['beta']:.3f} | "
                        f"{r['lambda_pid']:.3f} | {r['lambda_eff']:.3f} | {r['reward_q_mean']:.3f} "
                        f"[{r['reward_q_p05']:.3f}, {r['reward_q_p95']:.3f}] | {r['pi_scale']:.3f} |")
    text.extend(["", "100K 更新完成后用各自近期完整首生轨迹锁定预算起点，此后 PID 使用预测成本的 EMA。动态经验成本仅取刷新点的 empirical.c_emp。"
                 "批预测来自当前 Actor 在全池与近期混合样本上的 CostValue，两者的采样权重与动作不同，差值不能直接当作校准误差。C_v4 的经验成本包含终态位置，C_v6 排除这些位置。", "",
                 "| 100K 后 | 有效权重 > 0 | 奖励梯度中位 | 成本梯度中位（原始 / 加权） | 范数比中位 | 比值 > 1 | 余弦 < 0 | 同时满足后两项 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for route in (*ROUTES, "C_v4"):
        w = data[route]["active_100k_200k"]
        text.append(f"| {route} | {w['nonzero_safety_weight']:.0%} | {w['g_R']['median']:.5f} | "
                    f"{w['g_C_raw']['median']:.5f} / {w['g_C_weighted']['median']:.5f} | "
                    f"{w['grad_ratio_rho_g']['median']:.3f} | {w['gradient_ratio_gt1']:.0%} | "
                    f"{w['negative_cosine']:.0%} | {w['opposing_and_larger']:.0%} |")
    text.extend(["", "每 2K 记录一次单批梯度，100K 后每条路线共 50 个观测点。奖励梯度含熵项，范数比为加权成本梯度与奖励梯度之比。"
                 "负余弦表示两个局部下降方向存在冲突，单批记录无法证明约束导致驾驶表现变化。", ""])
    for route in ROUTES:
        s = data[route]
        m = list(s["milestones"].values())
        w = s["active_100k_200k"]
        scale_path = " → ".join(f"{r['pi_scale']:.4f}" for r in m)
        periods = [s["early_0k_100k"], s["late_150k_200k"]]
        loss = " → ".join(f"{p['total_loss']['median']:.4f}" for p in periods)
        ratio = w["grad_ratio_rho_g"]["median"]
        strength = "高于" if ratio > 1 else "等于" if ratio == 1 else "低于"
        trend = "连续上升" if all(b['pi_scale']>a['pi_scale'] for a,b in zip(m,m[1:])) else "未连续上升"
        text.append(f"- **{route}** 的 Reward Q 批均值范围为 {s['reward_q_mean']['min']:.3f} 至 "
                    f"{s['reward_q_mean']['max']:.3f}。π 尺度在四个里程碑{trend}（{scale_path}），"
                    f"世界模型总损失中位数（前 100K → 末 50K）为 {loss}。100K 后梯度比中位数{strength} 1，"
                    f"末 50K 中位数为 {s['late_150k_200k']['grad_ratio_rho_g']['median']:.3f}。")
    return "\n".join(text)+"\n"


def figures(frames, dest):
    for family in ("Noto Sans CJK JP", "WenQuanYi Zen Hei", "Droid Sans Fallback"):
        if any(f.name == family for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = [family, "DejaVu Sans"]
            break
    plt.rcParams.update({"axes.unicode_minus":False, "axes.spines.top":False,
                         "axes.spines.right":False, "font.size":10, "axes.titlepad":8,
                         "text.color":"#233041", "axes.labelcolor":"#233041",
                         "xtick.color":"#465668", "ytick.color":"#465668"})
    blue, green, amber, red, gray = "#315CB0", "#008173", "#C36E03", "#BB3451", "#64748B"
    scale_max = max(1.2, max(1.1*frames[route].pi_scale.max() for route in ROUTES))
    for pid in (True, False):
        fig, ax = plt.subplots(3,2, figsize=(13,9.2), sharex=True, layout="constrained")
        fig.suptitle("C_v6   |   经验成本、PID 与奖励价值" if pid else "C_v6   |   Actor 奖励与安全梯度",
                     fontsize=17, fontweight="bold")
        for col, route in enumerate(ROUTES):
            x = frames[route]
            t = x.step.to_numpy()/1000
            a, b, c = ax[:,col]
            a.set_title(route, fontsize=14, fontweight="bold")
            c.set_xlabel("正式梯度更新（千次）")
            for chart in (a,b,c):
                chart.set_xticks([0,50,100,150,200])
                chart.set_xlim(-2,202)
                chart.grid(axis="y", color="#DDE4EC", lw=.7)
                chart.axvline(100, ls=":", color=gray, lw=1)
                chart.set_axisbelow(True)
            if pid:
                a.set_ylabel("折扣成本")
                a.plot(t, x.cost_batch, color=blue, alpha=.63, lw=1.1, label="批预测")
                a.plot(t, x.ema_cost, color=green, label="预测 EMA")
                a.plot(t, x.d_k, color=red, lw=2, label="预算")
                a.scatter(t, x.c_emp, color=amber, edgecolors="white", s=53, label="经验刷新点", zorder=4)
                b.set_ylabel("PID 与安全课程")
                for k,color,label in (("I",gray,"积分"), ("lambda_pid",blue,"PID 乘子"),
                                      ("lambda_eff",red,"有效乘子"), ("beta",green,"β")):
                    b.plot(t,x[k],color=color,label=label, lw=1.5)
                c.set_ylabel("Reward Q")
                c.fill_between(t, x.reward_q_p05.to_numpy(), x.reward_q_p95.to_numpy(), color=blue,
                               alpha=.16, label="P05 至 P95")
                c.plot(t,x.reward_q_mean,color=blue,label="均值")
                c2 = c.twinx()
                c2.spines["right"].set_visible(True)
                c2.spines["right"].set_color(amber)
                c2.tick_params(axis="y",colors=amber)
                c2.set_ylabel("π 尺度",color=amber)
                c2.plot(t,x.pi_scale,color=amber, lw=1.4)
                c2.set_ylim(0, scale_max)
            else:
                a.set_ylabel("梯度范数（对数）")
                for k,color,label in (("g_R",blue,"奖励（含熵）"), ("g_C_raw",gray,"原始成本"),
                                      ("g_C_weighted",red,"加权成本（> 0）")):
                    a.plot(t,x[k].where(x[k]>0),color=color, label=label, lw=1.35)
                a.set_yscale("log")
                b.set_ylabel("加权成本 / 奖励")
                b.plot(t,x.grad_ratio_rho_g,color=red,label="梯度范数比")
                b.axhline(1.,ls="--",color=gray,label="等强")
                c.set_ylabel("梯度余弦")
                c.plot(t,x.cos_gR_gC,color=green,label="奖励与原始成本")
                c.axhline(0.,color=gray,lw=.8)
                c.set_ylim(-1.,1.)
            for chart in (a,b,c):
                chart.legend(fontsize=9, ncol=2, framealpha=.85, edgecolor="white", loc="best")
        for row in ax:
            lims = [axis.get_ylim() for axis in row]
            for axis in row:
                axis.set_ylim(min(low for low,_ in lims),max(high for _,high in lims))
        fig.savefig(dest/("08_pid.png" if pid else "09_gradients.png"),dpi=160)
        plt.close(fig)


def main():
    dest, plots = ROOT/"analysis", ROOT/"figures"
    dest.mkdir(exist_ok=True)
    plots.mkdir(exist_ok=True)
    frames, summary = {}, {"semantics":SEMANTICS}
    for route in (*ROUTES,"C_v4"):
        logs = (ROOT.parent if route == "C_v4" else ROOT)/route/"logs"
        frame = read_series(logs/"training.jsonl",route)
        final = (json.loads((logs/"complete.json").read_text()) if route != "C_v4"
                 else json.loads(frame.iloc[-1].to_json()))
        frames[route] = frame
        summary[route] = summarize(frame, final)
    combined = {k:sum(summary[r]["counts"][k] for r in ROUTES) for k in (*COUNTS,"warmup_world_steps")}
    combined["updates_per_second"] = combined["gradient_updates"]/combined["train_seconds"]
    summary["combined"] = {"counts":combined}
    pd.concat(frames.values(),ignore_index=True).to_csv(dest/"training_series.csv",index=False)
    (dest/"training_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    (dest/"training.md").write_text(markdown(summary))
    figures(frames,plots)
    print(f"Training telemetry saved under {dest}", flush=True)


if __name__ == "__main__":
    main()

