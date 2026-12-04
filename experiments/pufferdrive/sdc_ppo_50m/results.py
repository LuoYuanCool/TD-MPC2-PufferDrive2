"""Join the original six validations to the continuation's native driving results."""

import csv
from pathlib import Path

from protocol import GOAL_RADIUS, check_matched, ordered, read, summarize, write_csv


def learning_curve(source, output, run, ids, baseline, through):
    with (source / "learning_curve.csv").open() as stream:
        curve = list(csv.DictReader(stream))
    if [int(r["env_steps"]) for r in curve] != run["source_milestones"]:
        raise ValueError("Original 10M learning curve does not match its recorded milestones")
    for step in run["config"]["milestones"]:
        if step > through:
            break
        result = read(output / "evaluations" / f"step-{step:08d}.json")
        if (
            result["env_steps"],
            result["episodes"],
            result["evaluation_seed"],
            result["policy"],
            result["reward"],
        ) != (step, len(ids), run["eval_seed"], "tanh(mean)", "native"):
            raise ValueError(f"Unexpected evaluation protocol at {step} steps")
        rows = ordered(result["scenarios"], ids)
        check_matched(rows, baseline)
        stats = summarize(rows)
        curve.append(
            {
                "env_steps": step,
                "scenes": len(rows),
                "outside_scenes": stats["outside_success_rate"]["n"],
                **{k: v["mean"] for k, v in stats.items()},
                **{k + "_count": v["count"] for k, v in stats.items() if "count" in v},
            }
        )
    write_csv(output / "learning_curve.csv", curve)
    return curve


def finish(source, output, run, ids, baseline, continuation_seconds):
    cfg = run["config"]
    curve = learning_curve(source, output, run, ids, baseline, cfg["steps"])
    final = ordered(read(output / "evaluations" / f"step-{cfg['steps']:08d}.json")["scenarios"], ids)
    rows = []
    for r in final:
        outside = r["start_goal_distance"] >= GOAL_RADIUS
        rows.append(
            {
                "map_id": r["map_id"],
                "scenario_id": r["scenario_id"],
                "start_goal_distance_m": r["start_goal_distance"],
                "start_outside_goal": int(outside),
                "success": int(r["success"]),
                "success_if_start_outside": int(r["success"]) if outside else "",
                "collision": int(r["collision_rate"]),
                "offroad": int(r["offroad_rate"]),
                "native_episode_return": r["native_episode_return"],
                "timeout": int(r["truncated"]),
                "route_completion": r["route_completion"],
                "average_speed_mps": r["average_speed"],
                "episode_length": r["episode_length"],
            }
        )
    write_csv(output / "per_scene_50m.csv", rows)
    first, last = curve[len(run["source_milestones"]) - 1], curve[-1]
    lines = [
        "# SDC-PPO 从 10M 续训到 50M",
        "",
        f"续训新增 {(cfg['steps'] - run['source_steps']):,} 个自车环境步，累计 {cfg['steps']:,} 步。"
        f"10M 和 50M 的总到达分别为 {first['success_rate_count']}/256 和 {last['success_rate_count']}/256，"
        f"目标半径外起点到达分别为 {first['outside_success_rate_count']}/224 和 "
        f"{last['outside_success_rate_count']}/224。",
        "",
        "| 自车步数 | 总到达率 | 目标外到达率 | 碰撞率 | 出界率 | 原生平均回报 | 超时率 | 平均路线完成度 | 平均车速（m/s） |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in curve:
        lines.append(
            f"| {int(row['env_steps']):,} | {float(row['success_rate']):.2%} | "
            f"{float(row['outside_success_rate']):.2%} | {float(row['collision_rate']):.2%} | "
            f"{float(row['offroad_rate']):.2%} | {float(row['native_episode_return']):.3f} | "
            f"{float(row['timeout_rate']):.2%} | {float(row['route_completion']):.2%} | "
            f"{float(row['average_speed_mps']):.3f} |"
        )
    lines.extend(
        [
            "",
            "前六行沿用原始 10M 实验的实测值。后四行均使用同一批 256 个验证场景、种子 20261119 "
            "和确定性动作 tanh(均值)。目标外子集按初始距目标 ≥2 m 选取，到达沿用原生 success，允许途中发生碰撞或出界。",
            "",
            f"续训从完整 10M checkpoint 恢复策略、价值头、Adam、随机数及 125 个场景的在途状态。"
            f"10M 最后一次更新的学习率为 {run['source_last_lr']:.2g}。续训以累计步数 s 计算 "
            f"lr = {cfg['learning_rate']:.4g} × (1 − s / {cfg['steps']:,})，首轮 lr = "
            f"{run['first_continuation_lr']:.4g}。前 10M 使用当时的 10M 衰减计划。"
            f"Seed 1，单张 {run['gpu']}，新增训练用时 {continuation_seconds / 60:.1f} 分钟"
            "（含中间验证，末次验证另计）。",
            "",
            "[学习曲线 CSV](learning_curve.csv) · [50M 逐场景 CSV](per_scene_50m.csv) · "
            "[50M 完整 checkpoint](checkpoints/step-50000000.pt) · [续训配置](run_config.json)",
            "",
        ]
    )
    pending = Path(output) / "REPORT.md.tmp"
    pending.write_text("\n".join(lines))
    pending.replace(output / "REPORT.md")
