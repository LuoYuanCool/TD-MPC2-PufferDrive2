"""Build the final DDR-v1 report only from completed weights and measured driving data."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analysis_data import (
    ADDITIVE,
    HERE,
    METRICS,
    RATES,
    case_files,
    csv_file,
    paired_comparison,
    parked,
    playback,
    read,
    summarize,
    training_distributions,
    write,
)
from baseline import main as baseline_evaluation


def gather():
    cfg = read(HERE / "configs/tdmpc2-seed-1.json")
    budget = cfg["steps"]
    stages = cfg["drive_eval_steps"]
    final_dir = HERE / "checkpoints/tdmpc2-seed-1"
    weight = torch.load(final_dir / "final.pt", map_location="cpu", weights_only=False, mmap=True)
    assert (
        budget == weight["step"] == weight["updates"] == 10_000_000
        and weight["drive_reward_mode"] == "ddr_v1"
    )
    elapsed = weight["elapsed_seconds"]
    del weight
    ids = set(read(HERE / "configs/validation-map-ids.json"))
    assert len(ids) == 256
    if not (HERE / "evaluations/native-step-10000000.json").exists():
        baseline_evaluation()
    params = read(HERE / "configs/ddr-v1-used.json")
    cols = read(HERE / "configs/reward-columns.json")
    data = {}
    curve = []
    per_scene = []
    for step in stages:
        assert (final_dir / f"step-{step:08d}.pt").is_file()
        for arm, prefix in (("DDR-v1", ""), ("Native", "native-")):
            path = HERE / "evaluations" / f"{prefix}step-{step:08d}.json"
            if not path.exists() and arm == "Native" and step == 250_000:
                continue
            result = read(path)
            rows = result["scenarios"]
            assert result["env_steps"] == step and {r["map_id"] for r in rows} == ids
            summary = summarize(rows)
            data[arm, step] = summary
            for row in sorted(rows, key=lambda r: r["map_id"]):
                per_scene.append(
                    dict(
                        model=arm,
                        steps=step,
                        **{
                            key: row[key]
                            for key in (
                                "map_id",
                                "scenario_id",
                                "start_goal_distance",
                                "episode_length",
                                "success",
                                "collision_rate",
                                "offroad_rate",
                                "truncated",
                                "route_completion",
                                "average_speed",
                                "native_episode_return",
                                "ddr_training_reward_sum",
                            )
                        },
                    )
                )
            curve.append(
                dict(
                    model=arm,
                    steps=step,
                    **{k: summary[k]["mean"] for k in METRICS},
                    outside_successes=summary["safe_outside"]["count"],
                    outside_scenes=summary["safe_outside"]["n"],
                    long_successes=summary["safe_15m"]["count"],
                    long_scenes=summary["safe_15m"]["n"],
                )
            )
    csv_file(HERE / "evaluations/learning-curve.csv", curve)
    csv_file(HERE / "evaluations/per-scene-milestones.csv", per_scene)
    native_rows = read(HERE / "evaluations/native-step-10000000.json")["scenarios"]
    final_rows = read(HERE / "evaluations/tdmpc2-seed-1.json")["scenarios"]
    paired = paired_comparison(native_rows, final_rows)
    columns, traces = playback(final_rows, cfg, params, compare_native=True)
    _, base_traces = playback(native_rows, cfg, params)
    cases = case_files(final_rows, columns, traces)
    profiles = {}
    for arm, rows, recorded in (("DDR-v1", final_rows, traces), ("Native", native_rows, base_traces)):
        outside = [r for r in rows if r["start_goal_distance"] >= 2 and r["truncated"]]
        parked_count = sum(parked(recorded[r["map_id"]], columns) for r in outside)
        all_steps = np.concatenate(tuple(recorded.values()))
        stats = {
            name: float(all_steps[:, columns.index(name)].mean(dtype=float))
            for name in (
                "progress",
                "road",
                "risk_cost",
                "comfort_cost",
                "overspeed_cost",
                "reference_speed_mps",
                "speed_mps",
            )
        }
        profiles[arm] = dict(
            parked_outside_timeouts=int(parked_count), outside_timeouts=len(outside), **stats
        )
    distribution = training_distributions(budget, stages, cols)
    csv_file(
        HERE / "evaluations/reward-distributions.csv",
        [dict(component=key, **values) for key, values in distribution["components"].items()],
    )
    csv_file(HERE / "evaluations/training-component-means.csv", distribution["stages"])
    historical_path = HERE.parent / "migration_fixed/h3-10000000-steps/evaluations/tdmpc2-seed-1.json"
    historical = summarize(read(historical_path)["scenarios"])
    saved = torch.load(final_dir / "resume.pt", mmap=True, weights_only=False, map_location="cpu")
    fields = saved["buffer"]["_storage"]["_storage"]
    dense = fields["reward"].numpy()
    original = fields["native_reward"].numpy()
    mask = np.isfinite(dense)
    assert saved["step"] == budget and np.array_equal(mask, np.isfinite(original))
    replay = dict(
        finite=int(mask.sum()),
        rewards_differ=int(np.count_nonzero(dense[mask] != original[mask])),
        dense_mean=float(dense[mask].mean(dtype=float)),
        native_mean=float(original[mask].mean(dtype=float)),
    )
    result = dict(
        env_steps=budget,
        updates=budget,
        seed=cfg["seed"],
        gamma=0.95,
        horizon=cfg["horizon"],
        seconds=elapsed,
        sps=budget / elapsed,
        checkpoint="checkpoints/tdmpc2-seed-1/final.pt",
        reward_parameters=params,
        milestones={
            arm: {str(step): stats for (label, step), stats in data.items() if label == arm}
            for arm in ("Native", "DDR-v1")
        },
        paired=paired,
        historical_native_10m=historical,
        training=distribution,
        profiles=profiles,
        cases=cases,
        replay=replay,
        native_equivalence_steps=sum(len(t) for t in traces.values()),
    )
    write(HERE / "evaluations/summary.json", result)
    return result


def plot(data):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.1), layout="constrained")
    metrics = (
        ("arrival", "All arrivals"),
        ("safe_outside", "Safe arrival, start outside goal"),
        ("safe_15m", "Safe arrival, start at least 15 m away"),
        ("collision", "Collision"),
        ("offroad", "Off-road"),
        ("completion", "Route completion"),
    )
    for ax, (key, title) in zip(axes.ravel(), metrics):
        for arm, color in (("Native", "#65768A"), ("DDR-v1", "#087E76")):
            records = data["milestones"][arm]
            steps = sorted(map(int, records))
            ax.plot(
                np.array(steps) / 1e6,
                [100 * records[str(s)][key]["mean"] for s in steps],
                marker="o",
                lw=2,
                color=color,
                label=arm,
            )
        ax.set(
            xlabel="Environment steps (million)",
            ylabel="Percent",
            title=title,
            xscale="log",
            xticks=[0.25, 0.5, 1, 2, 5, 10],
            xticklabels=[".25", ".5", "1", "2", "5", "10"],
        )
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.savefig(HERE / "figures/native-learning-curves.png", dpi=170)
    plt.close(fig)


def fmt(key, value):
    return f"{100 * value:.2f}%" if key in RATES or key == "completion" else f"{value:.3f}"


def cell(key, values):
    return fmt(key, values["mean"]) + (f" ({values['count']}/{values['n']})" if key in RATES else "")


def render(r):
    final = r["milestones"]["DDR-v1"]["10000000"]
    base = r["milestones"]["Native"]["10000000"]
    gains = r["paired"]
    lines = []

    def p(s):
        lines.extend((s, ""))

    def table(header, rows):
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        lines.append("")

    def num(key, model):
        return model[key]["count"]

    safe = gains["safe_outside"]
    long = gains["safe_15m"]

    def pctpt(x):
        return f"{100 * x:+.2f} 个百分点"

    if safe["ci95"][0] > 0:
        conclusion = "在固定验证集上，DDR-v1 提高了起点在目标外的无事故到达率。"
    elif safe["ci95"][1] < 0:
        conclusion = "在固定验证集上，DDR-v1 降低了起点在目标外的无事故到达率。"
    elif safe["mean"] > 0:
        conclusion = "DDR-v1 的目标外无事故到达数有所增加，配对区间仍包含零，本次数据不足以确认稳定改善。"
    elif safe["mean"] < 0:
        conclusion = "DDR-v1 的目标外无事故到达数有所下降，配对区间仍包含零，本次没有得到改善的证据。"
    else:
        conclusion = "DDR-v1 与原生奖励模型的目标外无事故到达数相同，本次没有提高这一主指标。"
    p("# DDR-v1 稠密奖励驾驶实验")
    p(
        f"**{conclusion}** 同一批 256 个验证场景中，原生奖励模型和 DDR-v1 的目标外无事故到达分别为 {num('safe_outside', base)} 和 {num('safe_outside', final)} 个，长距离（≥15 m）为 {num('safe_15m', base)} 和 {num('safe_15m', final)} 个。碰撞率变化 {pctpt(gains['collision']['mean'])}，出界率变化 {pctpt(gains['offroad']['mean'])}。"
    )
    p(
        f"DDR-v1 从空 Replay 随机初始化并完成 {r['env_steps']:,} 个真实环境步及 {r['updates']:,} 次更新。单张 NVIDIA RTX PRO 6000 Blackwell，训练入口记录 {r['seconds'] / 3600:.2f} 小时、平均 {r['sps']:.1f} SPS，含中途验证与存盘，最终验证另计。WOMD 训练池为 10,000 个场景，Seed 1，16 路 SDC、8 个环境线程、Classic 动力学、0.1 秒步长。TD-MPC2 使用 512 维 latent、512 维 MLP、5 个 Q 头、batch 256、Replay 容量 1,000,000 行、H=3、γ=0.95。MPPI 每轮 512 个候选含 24 条先验轨迹，6 次迭代，保留 64 条精英。Replay 按回合、窗口均匀采样。"
    )
    p("## 与原生奖励 10M 的配对比较")
    table(
        ["原生驾驶指标", "原生奖励 10M", "DDR-v1 10M", "差值及按场景配对的 95% 区间"],
        [
            [
                name,
                cell(key, base[key]),
                cell(key, final[key]),
                (
                    f"{100 * gains[key]['mean']:+.2f} [{100 * gains[key]['ci95'][0]:+.2f}, {100 * gains[key]['ci95'][1]:+.2f}] pp"
                    if key in RATES or key == "completion"
                    else f"{gains[key]['mean']:+.3f} [{gains[key]['ci95'][0]:+.3f}, {gains[key]['ci95'][1]:+.3f}]"
                ),
            ]
            for key, name in METRICS.items()
        ],
    )
    p(
        "两组均重新运行相同的 256 个验证 ID、相同评估随机种子和批量 MPPI。总到达、碰撞、出界、超时分母为 256。两个无事故指标分别以起点距目标 ≥2 m 和 ≥15 m 的场景为分母，要求成功且全回合没有原生碰撞或出界事件。事件可重叠，超时取原生 truncated。路线完成度沿用环境定义，平均车速先在各回合内平均，再按场景平均。表中回报使用原生累计奖励。8,000 次按地图配对重采样反映固定验证样本的不确定性，两组各只有一个训练种子。"
    )
    hist = r["historical_native_10m"]
    p(
        f"原实验归档的 10M 基线为 {cell('arrival', hist['arrival'])} 到达，平均原生回报 {hist['native_return']['mean']:.3f}。上表采用本轮成对复评值。DDR-v1 最终动作在两种奖励模式下共重放 {r['native_equivalence_steps']:,} 步，逐步核对观测、原生奖励、事件和终止标志一致。"
    )
    p("## 学习曲线")
    keys = (
        "arrival",
        "safe_outside",
        "safe_15m",
        "collision",
        "offroad",
        "timeout",
        "completion",
        "speed",
        "native_return",
    )
    table(
        ["DDR-v1 步数", *[METRICS[k] for k in keys]],
        [
            [f"{int(s):,}", *[fmt(k, v[k]["mean"]) for k in keys]]
            for s, v in r["milestones"]["DDR-v1"].items()
        ],
    )
    p("![同预算的固定验证驾驶表现](figures/native-learning-curves.png)")
    common = sorted(set(r["milestones"]["Native"]) & set(r["milestones"]["DDR-v1"]), key=int)
    early = [s for s in common if s != "10000000"]
    early_diffs = [
        r["milestones"]["DDR-v1"][s]["safe_outside"]["count"]
        - r["milestones"]["Native"][s]["safe_outside"]["count"]
        for s in early
    ]
    p(
        "可配对的中期预算中，DDR-v1 的目标外安全到达数相对基线分别为 "
        + "、".join(f"{int(s) / 1e6:g}M {int(diff):+d} 个" for s, diff in zip(early, early_diffs))
        + f"。{sum(x > 0 for x in early_diffs)}/{len(early_diffs)} 个中期点领先。原生模型未保存 250k 权重，该点只展示 DDR-v1 实测值。 [学习曲线数据](evaluations/learning-curve.csv) · [各场景原生指标](evaluations/per-scene-milestones.csv)"
    )
    p("## 奖励公式与实现")
    p("计算位置为原生 Classic 的一步仿真之后。总训练奖励为")
    p(
        "$$r=0.03 R_{progress}R_{road}(1-C_{risk})(0.8+0.2R_{speed})-0.04C_{risk}-0.01C_{speed}-0.002C_{comfort}+R_{goal}-0.5I_{collision}-0.5I_{offroad}.$$"
    )
    p(
        "连续因子相乘体现了 Walker 将姿态与速度表现结合的思路。驾驶项为正时，原生碰撞或出界会把当步驾驶项截为零。原生事件码在同一帧只报告一种，按该码计分，原生 +1 到达和原生 jerk 惩罚独立记录。 [Walker 参考实现](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/walker.py) · [原生适配入口](../../../tdmpc2/envs/pufferdrive_native.c) · [DDR 几何与公式](../../../tdmpc2/envs/pufferdrive_ddr_v1.h) · [全部参数](../../../tdmpc2/envs/ddr_v1.json)"
    )
    table(
        ["项", "实际定义和参数"],
        [
            ["进展", "clip((前一步目标距离−当前目标距离)/0.8 m, −1, 1)，使用终点欧氏距离。"],
            [
                "道路",
                "0.4 + 0.6 exp[−(中心线距离/2.5 m)²] max(0, cos 航向误差)，出界为零。遍历原生邻域全部车道段，以投影距离 + 3(1−cos 航差) + 0.35 m 换道滞后代价选最小值，匹配半径 12 m，可切换车道和交叉口分支。缺失匹配时取 0.4。",
            ],
            [
                "安全",
                "用所有有效背景车辆的实际速度与有向车身矩形，对双方四个分离轴求恒速、定航向下的重叠时间交集，取 3 秒内最早接触。已有几何重叠取 TTC=0，无威胁风险为零。C_risk=clip((3−TTC)/3,0,1)²。几何在原生平面内计算。",
            ],
            [
                "车速",
                "R_speed=exp[−((v−v_ref)/(2+0.3 v_ref))²]，C_speed=clip((max(v−v_ref,0)/5)²,0,1)。使用运动速度模长，v_ref=min(10, v_curve, v_lead)，单位 m/s。",
            ],
            [
                "弯道",
                "在匹配中心线上看前方 10 m 的局部转角，曲率为方向转角绝对值除以相邻两段的平均长度。v_curve=min(10, sqrt(2.5/最大曲率))，直线或缺失匹配上限为 10。",
            ],
            [
                "前车",
                "在车道切向前方、航向余弦 ≥0.5、横向车身投影重合（另留 0.25 m）的车辆中取最小限速。v_lead=max(0, v_front+(车身净距−2 m−1.5 s·max(0,v_ego,along))/1.5 s)，再以 10 m/s 封顶。车速均投影到车道切向，无前车时取 10。",
            ],
            [
                "平顺",
                "C_comfort=0.5 clip(j_long²/64,0,1)+0.5 clip(Δδ²/0.15²,0,1)。纵向加速度取有符号速度的实际步差，jerk 再做一次步差。转角取 Classic 实际执行角，单位 rad。首步没有可用动作历史，两项变化成本取零。GOAL_STOP 清零速度时由当步位移恢复刚执行的运动速度。",
            ],
            [
                "安全到达",
                "R_goal=1.5·I_safe_goal·clip((初始目标距离−2 m)/8 m,0,1)。重置状态或任一实际执行帧出现原生碰撞或出界即取消本回合终点奖。起点在半径内为零，初始距离至少 10 m 才可拿满。",
            ],
        ],
    )
    p("## 真实训练步上的分布")
    dist = r["training"]
    keys = (
        "progress",
        "road",
        "safety",
        "speed_score",
        "risk_cost",
        "overspeed_cost",
        "comfort_cost",
        *ADDITIVE,
        "training_reward",
        "native_reward",
    )
    table(
        ["每步分量", "均值", "标准差", "最小", "P05", "P50", "P95", "最大", "非零步占比"],
        [
            [
                k,
                *[
                    f"{dist['components'][k][f]:.5f}"
                    for f in ("mean", "std", "min", "p05", "p50", "p95", "max")
                ],
                f"{100 * dist['components'][k]['nonzero_fraction']:.3f}%",
            ]
            for k in keys
        ],
    )
    rep = r["replay"]
    p(
        f"统计覆盖全部 {dist['steps']:,} 个训练转移，因子单列，带 reward 后缀的是实际加权贡献。危险帧出现正驾驶项 {dist['unsafe_positive_drive']} 次，带符号贡献与返回总训练奖励最大差 {dist['max_addition_error']:.2g}。最终 Replay 中同时保存了 {rep['finite']:,} 个有效训练奖励和原生奖励，有 {rep['rewards_differ']:,} 个数值不同。Reward Head 与 Critic 读取 Replay 的 reward 字段。 [精确分布](evaluations/reward-distributions.csv) · [分阶段均值](evaluations/training-component-means.csv)"
    )
    p("## 典型验证场景")
    labels = {
        "safe_goal": "安全到达",
        "collision": "碰撞",
        "offroad": "出界",
        "stopped": "停车",
        "timeout": "超时",
    }
    case_table = []
    for key, label in labels.items():
        row = r["cases"][key]
        if row is None:
            case_table.append([label, "无符合条件场景", *["—"] * 10])
            continue
        case_table.append(
            [
                label,
                row["map_id"],
                row["length"],
                *[
                    f"{row[k]:.3f}"
                    for k in (
                        "drive_reward",
                        "risk_reward",
                        "speed_reward",
                        "comfort_reward",
                        "goal_reward",
                        "collision_reward",
                        "offroad_reward",
                        "training_return",
                        "native_return",
                    )
                ],
            ]
        )
    table(
        [
            "类别",
            "地图",
            "步数",
            "驾驶",
            "风险",
            "超速",
            "舒适",
            "到达",
            "碰撞",
            "出界",
            "DDR 总和",
            "原生回报",
        ],
        case_table,
    )
    p(
        "案例来自最终验证实测动作，各类优先选不同地图并选择组内指标接近中位的代表。安全到达优先 ≥15 m，停车要求目标外超时且最后连续 2 秒速度 ≤0.5 m/s，超时优先选持续运动且无事件的回合。 [逐步动作与奖励](evaluations/typical-traces.csv)"
    )
    p("## 效果与下一项调整")
    p(
        conclusion
        + f" ≥15 m 无事故到达率变化 {pctpt(long['mean'])}，配对区间 [{100 * long['ci95'][0]:+.2f}, {100 * long['ci95'][1]:+.2f}] pp。原生平均回报变化 {gains['native_return']['mean']:+.3f}，平均车速变化 {gains['speed']['mean']:+.3f} m/s。"
    )
    native = r["profiles"]["Native"]
    new = r["profiles"]["DDR-v1"]
    p(
        f"最终目标外超时回合中，满足末段停车定义的数量为原生组 {native['parked_outside_timeouts']}/{native['outside_timeouts']}、DDR-v1 组 {new['parked_outside_timeouts']}/{new['outside_timeouts']}。两组实测动作的平均进展因子为 {native['progress']:.3f} / {new['progress']:.3f}，风险成本为 {native['risk_cost']:.3f} / {new['risk_cost']:.3f}。"
    )
    if gains["offroad"]["mean"] > 0 and gains["offroad"]["mean"] >= gains["collision"]["mean"]:
        suggestion = "优先检验道路保持项。目前道路因子最低仍有 0.4，且只调节进展收益。可单独降低 road_floor，检验弯道和路边动作的相对评分及出界率，同时复查 ≥15 m 安全到达。"
    elif gains["collision"]["mean"] > 0:
        suggestion = "优先检验 TTC 风险项。目前风险使用恒速、定航向的三秒外推。可在一次对照中仅调整 risk_weight，重点比较碰撞率和无事故到达，确认额外风险反馈是否也使车辆更容易停住。"
    elif new["parked_outside_timeouts"] and new["parked_outside_timeouts"] / max(
        1, new["outside_timeouts"]
    ) >= native["parked_outside_timeouts"] / max(1, native["outside_timeouts"]):
        suggestion = "优先检验进展项。停车时进展收益为零，部分困难局面也能靠停住回避风险成本。可单独调整 drive_weight，比较目标外停车超时和长距离安全到达，同时保留碰撞与出界监测。"
    else:
        suggestion = "优先检验距离进展的方向性。当前只看欧氏终点距离，合法绕行和转弯可能暂时远离目标。可在独立对照中只替换 progress 的距离度量，再用相同地图检查长距离安全到达和出界率。"
    p(suggestion + " 本轮同时引入整套 DDR-v1，各分量的独立因果贡献需单项对照验证。")
    p(
        "最终权重位于服务器 experiments/pufferdrive/ddr_v1/checkpoints/tdmpc2-seed-1/final.pt。对应目录中的 resume.pt 含优化器、Replay 和在途环境状态。逐步训练分量位于 logs/reward-steps.f32（按 configs/reward-columns.json 的列顺序），模型权重、WOMD 文件和完整训练日志保留在服务器。 [固定验证 ID](configs/validation-map-ids.json) · [结构化结果](evaluations/summary.json) · [启动脚本](run.sh)"
    )
    pending = HERE / "REPORT.md.tmp"
    pending.write_text("\n".join(lines))
    pending.replace(HERE / "REPORT.md")


if __name__ == "__main__":
    result = gather()
    plot(result)
    render(result)
    print(f"DDR-v1 report complete: {HERE / 'REPORT.md'}", flush=True)
