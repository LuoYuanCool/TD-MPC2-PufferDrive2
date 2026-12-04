"""Finalize and identify the best of the six predeclared scratch PPO checkpoints."""

from collections import deque
import json

import numpy as np
import torch

from native_results import (
    A,
    PPO,
    RESTART,
    cohort,
    link_checkpoint,
    measure,
    record_curve,
    select_best,
    table,
    write_report,
)
from protocol import read, write_json


def stability(cfg):
    keys = (
        "approx_kl",
        "policy_gaussian_std_longitudinal",
        "policy_gaussian_std_steering",
        "sample_action_std_longitudinal",
        "sample_action_std_steering",
        "det_action_mean_longitudinal",
        "det_lower_fraction_longitudinal",
        "det_upper_fraction_longitudinal",
        "det_lower_fraction_steering",
        "det_upper_fraction_steering",
    )
    recent = deque(maxlen=100)
    stages, previous, first_lr, last_lr = {}, 0, None, None
    with (A / "logs/updates.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            rate = row["lr"]
            if (
                rate != cfg["learning_rate"] * max(0, 1 - previous / cfg["steps"])
                or row["env_steps"] <= previous
            ):
                raise ValueError("Recorded PPO learning rate or step disagrees with the continuous schedule")
            if first_lr is None:
                first_lr = rate
            last_lr, previous = rate, row["env_steps"]
            recent.append(row)
            if previous in cfg["milestones"]:
                stages[previous] = {
                    "last_applied_lr": rate,
                    "rollouts_averaged": len(recent),
                    "optimizer_steps_to_date": row["optimizer_steps"],
                    **{k: float(np.mean([r[k] for r in recent])) for k in keys},
                }
    assert previous == cfg["steps"] and list(stages) == cfg["milestones"]
    return stages, first_lr, last_lr


def main():
    run = read(A / "run_config.json")
    cfg = run["config"]
    training = read(A / "logs/training-complete.json")
    budget = cfg["steps"]
    assert training["env_steps"] == training["native_transitions"] == budget == 50_000_000
    cohort_data = cohort()
    curve = record_curve(A, cfg["milestones"], cohort_data)
    checkpoints = A / "checkpoints"
    for step in curve:
        saved = torch.load(
            checkpoints / f"step-{step:08d}.pt", map_location="cpu", weights_only=False, mmap=True
        )
        assert saved["env_steps"] == saved["collector"]["audit"]["training_transitions"] == step
        assert saved["spec"] == run and saved["optimizer"]["state"] and "cuda_rng" in saved
    adam_counts = {int(v["step"].item()) for v in saved["optimizer"]["state"].values()}
    assert adam_counts == {training["optimizer_steps"]} and training["rollouts"] == saved["rollouts"]
    best, tied = select_best(curve, checkpoints)
    link_checkpoint(checkpoints, "final.pt", f"step-{budget:08d}.pt")
    stable, first_lr, last_lr = stability(cfg)
    _, original = measure(PPO / "evaluations/step-10000000.json", 10_000_000, cohort_data)
    _, restart = measure(RESTART / "evaluations/step-50000000.json", budget, cohort_data)
    historical = {}
    for root, points, key in [
        (PPO, [5_000_000, 10_000_000], "original_10m"),
        (RESTART, [20_000_000, 30_000_000, 40_000_000, 50_000_000], "restarted"),
    ]:
        historical[key] = {
            step: measure(root / "evaluations" / f"step-{step:08d}.json", step, cohort_data)[1]
            for step in points
        }
    summary = {
        "env_steps": budget,
        "optimizer_updates": training["optimizer_steps"],
        "rollouts": training["rollouts"],
        "seconds": training["elapsed_seconds"],
        "sps": budget / training["elapsed_seconds"],
        "gpu": run["gpu"],
        "seed": cfg["seed"],
        "evaluation_seed": run["eval_seed"],
        "milestones": curve,
        "best_step": best,
        "tied_best_steps": tied,
        "best_checkpoint": f"checkpoints/step-{best:08d}.pt",
        "final_checkpoint": "checkpoints/step-50000000.pt",
        "historical_native_metrics": historical,
        "first_lr": first_lr,
        "last_applied_lr": last_lr,
        "stability_last_100_rollouts": stable,
    }
    write_json(A / "summary.json", summary)
    final_count, best_count = curve[budget]["success_rate"]["count"], curve[best]["success_rate"]["count"]
    difference = best_count - final_count
    trend = (
        f"末点比六点中的最高值少到达 {difference} 个场景。"
        if difference
        else "末点达到六个预定评估点中的最高到达数。"
    )
    if best == budget:
        trend += "中途的波动见逐点表。"
    stability_lines = [
        "| 步数 | 上次更新 LR | 近似 KL | 纵向高斯标准差 | 确定性纵向均值 | ≤−0.95 | ≥+0.95 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for step, m in stable.items():
        stability_lines.append(
            f"| {step:,} | {m['last_applied_lr']:.3g} | {m['approx_kl']:.4f} | "
            f"{m['policy_gaussian_std_longitudinal']:.3f} | {m['det_action_mean_longitudinal']:.3f} | "
            f"{m['det_lower_fraction_longitudinal']:.2%} | {m['det_upper_fraction_longitudinal']:.2%} |"
        )
    write_report(
        A / "REPORT.md",
        [
            "# 实验 A · SDC-PPO 从零训练 50M",
            f"最高验证总到达率出现在 {best / 1e6:g}M（{best_count}/256），50M 为 {final_count}/256。{trend}"
            "最佳点以总到达数选定，同分取最早预算。选择和报告使用同一验证集。",
            f"Seed 1 从随机网络、空 Adam 状态和新原生环境开始，125 路 SDC 共执行 {budget:,} 自车步，"
            f"{training['rollouts']:,} 次 rollout 更新，{training['optimizer_steps']:,} 次 Adam 小批量更新。"
            f"单张 {run['gpu']}，训练循环含中途评估用时 {training['elapsed_seconds'] / 3600:.2f} 小时，"
            f"平均 {summary['sps']:,.0f} SPS，最终评估另计。",
            "## 六个固定验证点",
            table([(f"{s / 1e6:g}M", m) for s, m in curve.items()], "累计自车步数"),
            "每点 256 场景，种子 20261119，确定性动作 tanh(均值)。224 个目标外场景按初始距离 ≥2 m 选取。"
            "到达使用原生 success，允许途中发生碰撞或出界。回报为原生累计回报。",
            "## 与历史 PPO 的对照",
            table(
                [
                    ("原始 10M", original),
                    ("连续调度 10M", curve[10_000_000]),
                    ("学习率重启续训 50M", restart),
                    ("连续调度 50M", curve[budget]),
                ],
                "运行及预算",
            ),
            f"连续调度的 10M 和 50M 分别有 {curve[10_000_000]['outside_success_rate']['count']}/224 和 "
            f"{curve[budget]['outside_success_rate']['count']}/224 个目标外场景到达。此前续训 50M 为 "
            f"{restart['outside_success_rate']['count']}/224。本实验在前 10M 已采用较慢衰减，10M 的权重和在线轨迹也随之"
            "变化。单种子对照能描述本次驾驶表现，无法单独识别此前学习率跳变的因果效应。",
            "## 训练稳定性",
            f"每次采集后、更新前按累计步数计算 0.0003 × max(0, 1 − s/50M)。实际首轮学习率 "
            f"{first_lr:.4g}，最后一个 rollout 使用 {last_lr:.3g}，函数在 50M 处为零。"
            "下表除学习率取该点最后一次实际更新外，其余指标取截至该点的最近 100 个 rollout 均值。"
            "标准差为 tanh 前高斯分布的标准差，纵向均值和饱和比例在实际训练观测上以 tanh 后的确定性动作计算。"
            "训练日志另含两维采样动作的实际标准差和两端比例。",
            "\n".join(stability_lines),
            "[最佳完整 checkpoint](checkpoints/best.pt) · [50M 最终 checkpoint](checkpoints/final.pt) · "
            "[学习曲线](learning_curve.csv) · [全部验证与稳定性数值](summary.json) · [逐更新日志](logs/updates.jsonl)",
        ],
    )
    print(
        f"A complete: {budget:,} native steps, {len(curve)} validations, best {best:,}; results saved.",
        flush=True,
    )


if __name__ == "__main__":
    main()
