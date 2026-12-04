"""Summarize the completed, paired native-reward driving experiment."""

import csv

import torch

from protocol import (
    GOAL_RADIUS,
    HERE,
    LABELS,
    METRICS,
    RATES,
    check_matched,
    ordered,
    paired_results,
    read,
    reference,
    summarize,
    write_csv,
    write_json,
)


def scene_table(rows, baseline):
    table = []
    for new, old in zip(rows, baseline, strict=True):
        outside = new["start_goal_distance"] >= GOAL_RADIUS
        row = {k: new[k] for k in ("map_id", "scenario_id", "start_goal_distance")}
        row.update(
            start_outside_goal=int(outside),
            ppo_episode_steps=new["episode_length"],
            tdmpc2_episode_steps=old["episode_length"],
        )
        for name, field in METRICS.items():
            if name == "outside_success_rate" and not outside:
                a, b, delta = "", "", ""
            else:
                a, b = float(new[field]), float(old[field])
                delta = a - b
            row.update({f"ppo_{name}": a, f"tdmpc2_{name}": b, f"difference_{name}": delta})
        table.append(row)
    return table


def format_metric(key, row):
    if key in RATES:
        return f"{row['mean']:.2%}（{row['count']}/{row['n']}）"
    if key == "route_completion":
        return f"{row['mean']:.2%}"
    return f"{row['mean']:.3f}"


def report_text(out, curve):
    ppo, td, paired = out["ppo"], out["tdmpc2"], out["paired"]
    seconds = out["training"]["elapsed_seconds"]
    wins = paired["success_rate"]["ci95"]
    if wins[0] > 0:
        success = "PPO 的总到达率更高"
    elif wins[1] < 0:
        success = "TD-MPC2 的总到达率更高"
    else:
        success = "总到达率差值的配对区间包含零"
    lines = [
        "# SDC-PPO 原生奖励 10M 基线",
        "",
        f"同一批 256 个场景中，PPO 到达 {ppo['success_rate']['count']} 次，TD-MPC2 到达 "
        f"{td['success_rate']['count']} 次，{success}。起点在目标半径外时，分别到达 "
        f"{ppo['outside_success_rate']['count']}/224 和 {td['outside_success_rate']['count']}/224。",
        "",
        f"PPO 与 TD-MPC2 的平均车速分别为 {ppo['average_speed_mps']['mean']:.2f} 和 "
        f"{td['average_speed_mps']['mean']:.2f} m/s。发生出界的场景分别为 {ppo['offroad_rate']['count']} "
        f"和 {td['offroad_rate']['count']} 个，碰撞场景则为 {ppo['collision_rate']['count']} "
        f"和 {td['collision_rate']['count']} 个。",
        "",
        "| 原生驾驶指标 | SDC-PPO 10M | TD-MPC2 10M | PPO − TD-MPC2（配对 95% CI） |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, label in zip(METRICS, LABELS, strict=True):
        estimate = paired[name]
        diff = estimate["ppo_minus_tdmpc2"]
        low, high = estimate["ci95"]
        if name in RATES or name == "route_completion":
            effect = f"{100 * diff:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}] 个百分点"
        else:
            effect = f"{diff:+.3f} [{low:+.3f}, {high:+.3f}]"
        lines.append(
            f"| {label} | {format_metric(name, ppo[name])} | {format_metric(name, td[name])} | {effect} |"
        )
    lines.extend(
        [
            "",
            "到达为原生 success，目标外子集按初始距离 ≥2 m 选取，到达允许途中有碰撞或出界。"
            "碰撞、出界按回合是否发生分别统计。回报为未经缩放的原生累计奖励，车速按回合等权平均。"
            "两组按 map_id、WOMD scenario_id 和初始目标距离一一对应。以场景对为单位有放回抽样 20,000 次，"
            "取差值均值的 2.5% 和 97.5% 分位。224 场景在子集内重采样。区间反映场景差异，两组各训练一个种子。",
            "",
            "## 训练与评估",
            "",
            f"Seed 1 从零训练，单张 {out['gpu']} 执行 {out['training']['env_steps']:,} 个自车环境步，"
            f"训练循环用时 {seconds / 60:.1f} 分钟，平均 {out['training']['env_steps'] / seconds:,.0f} SPS。"
            "耗时含中间验证，最终验证另计。2 万步烟雾测试使用独立输出并通过全部 256 个场景验证。"
            " [烟雾测试记录](smoke/passed.json)",
            "",
            "原生 ScenarioBatch 控制单一 SDC，WOMD 回放背景车辆，Classic 动力学。10,000 个训练场景"
            "均匀有放回抽取，PPO 同时采集 125 个场景。相同的 1121 维观测直接进入两层 256 单元的 tanh MLP，"
            "共享表征连接价值头和两维对角高斯动作头。训练采样后取 tanh，并计算相应对数密度。"
            "评估固定取 tanh(均值)，两维沿用适配层的加速度与转向映射。",
            "",
            "PPO 使用 γ=0.98、GAE λ=0.95、策略与价值裁剪 0.2、熵系数 0.005、价值系数 0.5。"
            "每轮最多采集 32 步，均匀打乱后更新 4 个 epoch，minibatch 500，Adam 学习率从 0.0003 线性衰减。"
            "超时从重置前的末观测估计后续价值，到达时终止价值归零。"
            "验证复用历史评估函数、256 张地图、评估种子 20261119、16 场景和 8 线程。"
            "TD-MPC2 列使用原生奖励 H=3、Seed 1 纯在线 10M 的归档逐场景结果。"
            " [配置](config.json) · [TD-MPC2 归档](../migration_fixed/h3-10000000-steps/evaluations/tdmpc2-seed-1.json)",
            "",
            "## 固定验证学习曲线",
            "",
            "| 自车步数 | 总到达 | 目标外到达 | 碰撞率 | 出界率 | 原生平均回报 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in curve:
        lines.append(
            f"| {int(row['env_steps']):,} | {row['success_rate_count']}/256 | "
            f"{row['outside_success_rate_count']}/224 | {float(row['collision_rate']):.2%} | "
            f"{float(row['offroad_rate']):.2%} | {float(row['native_episode_return']):.3f} |"
        )
    lines.extend(
        [
            "",
            "服务器上运行 `bash experiments/pufferdrive/sdc_ppo/run.sh` 可启动或续训。"
            "在本实验目录中运行 `../../../.venv/bin/python evaluate.py checkpoints/step-10000000.pt` "
            "可单独复评最终权重，结果写入 `recheck/formal/evaluations/`。",
            "",
            "完整结果保留各步的确定性评估、训练日志和六个权重。"
            " [学习曲线 CSV](learning_curve.csv) · [10M 逐场景配对 CSV](per_scene_10m.csv) · "
            "[汇总 JSON](summary.json) · [10M 权重](checkpoints/step-10000000.pt)",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    cfg = read(HERE / "config.json")
    native, _, ids, baseline = reference(cfg)
    training = read(HERE / "logs/training-complete.json")
    smoke = read(HERE / "smoke/passed.json")
    assert training["env_steps"] == training["audit"]["training_transitions"] == cfg["steps"]
    assert smoke["passed"] and smoke["env_steps"] == cfg["smoke_steps"]
    run = read(HERE / "run_config.json")
    with (HERE / "learning_curve.csv").open() as stream:
        curve = list(csv.DictReader(stream))
    if [int(r["env_steps"]) for r in curve] != cfg["milestones"]:
        raise ValueError("Missing PPO validation milestone")
    for step in cfg["milestones"]:
        path = HERE / "checkpoints" / f"step-{step:08d}.pt"
        weight = torch.load(path, map_location="cpu", weights_only=False)
        measured = read(HERE / "evaluations" / f"step-{step:08d}.json")
        assert weight["env_steps"] == measured["env_steps"] == step and weight["spec"] == run
        rows = ordered(measured["scenarios"], ids)
        check_matched(rows, baseline)
    data = {
        "training": training,
        "gpu": run["gpu"],
        "seed": cfg["seed"],
        "baseline": cfg["baseline"] + "/evaluations/tdmpc2-seed-1.json",
        "validation_ids": cfg["validation_ids"],
        "native_adapter": native["drive_adapter_version"],
        "reward": "native",
        "outside_definition": "start_goal_distance >= 2 m; native success",
        "bootstrap": {
            "unit": "matched scenario",
            "samples": cfg["bootstrap_samples"],
            "seed": cfg["bootstrap_seed"],
            "method": "percentile, two-sided 95%",
        },
        "ppo": summarize(rows),
        "tdmpc2": summarize(baseline),
        "paired": paired_results(rows, baseline, cfg),
    }
    write_csv(HERE / "per_scene_10m.csv", scene_table(rows, baseline))
    write_json(HERE / "summary.json", data)
    temp = HERE / "REPORT.md.tmp"
    temp.write_text(report_text(data, curve))
    temp.replace(HERE / "REPORT.md")
    print("10M complete. Paired native metrics, CSV files and REPORT.md are ready.", flush=True)


if __name__ == "__main__":
    main()
