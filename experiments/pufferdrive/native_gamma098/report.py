"""Build the native gamma comparison and the joint report from measured checkpoints."""

import json
from collections import deque
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sdc_ppo_50m_scratch"))
from native_results import (
    A,
    B,
    DDR,
    EXPERIMENTS,
    KEYS,
    NAMES,
    NATIVE,
    PPO,
    cohort,
    measure,
    record_curve,
    select_best,
    table,
    write_report,
)
from protocol import paired_results, read, write_csv, write_json

LABEL = "tdmpc2-seed-1"
WEIGHTS = B / "checkpoints" / LABEL
BUDGET = 10_000_000


def cpu_load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def actual_training():
    cfg = read(B / "configs" / f"{LABEL}.json")
    original = read(NATIVE / "configs" / f"{LABEL}.json")
    training_changes = {
        k: (original.get(k), cfg.get(k))
        for k in original.keys() | cfg.keys()
        if original.get(k) != cfg.get(k)
        and k not in {"drive_output", "drive_validation_ids", "drive_eval_steps"}
    }
    if training_changes != {"discount_min": (0.95, 0.98)}:
        raise ValueError(f"Unexpected baseline training-parameter differences: {training_changes}")
    observed = read(B / "configs/runtime-discount.json")["agent_discount"]
    heuristic = 1 - cfg["discount_denom"] / cfg["episode_length"]
    assert observed == min(max(heuristic, cfg["discount_min"]), cfg["discount_max"]) == 0.98
    resume = cpu_load(WEIGHTS / "resume.pt")
    final = cpu_load(WEIGHTS / "final.pt")
    with (B / "logs" / f"{LABEL}.jsonl").open() as stream:
        metrics = json.loads(deque(stream, maxlen=1)[0])
    assert final["step"] == resume["step"] == metrics["env_steps"] == BUDGET
    assert final["updates"] == resume["updates"] == metrics["updates"] == BUDGET
    assert (
        resume.get("drive_reward_mode", "native") == "native"
        and "native_reward" not in resume["buffer"]["_storage"]["_storage"]
    )
    assert (
        resume["optimizer"]["state"] and resume["policy_optimizer"]["state"] and resume["lanes"] is not None
    )
    for stage in cfg["drive_eval_steps"]:
        weight = cpu_load(WEIGHTS / f"step-{stage:08d}.pt")
        full = cpu_load(WEIGHTS / f"resume-step-{stage:08d}.pt")
        assert weight["step"] == full["step"] == full["updates"] == stage
    # Exact chance that uniform-episode / uniform-window sampling includes a far safe goal
    # at its terminal transition, evaluated on the final contents of the saved replay ring.
    storage = resume["buffer"]["_storage"]["_storage"]
    capacity = len(storage["reward"])
    starts, lengths = np.asarray(resume["episode_boundaries"], dtype=np.int64).T
    ends = starts + lengths
    retained_start = np.maximum(starts, max(0, resume["total_replay_rows"] - capacity))
    choices = ends - retained_start - cfg["horizon"]
    valid = choices > 0
    slots = (ends[valid] - 1) % capacity
    far = (
        (storage["terminated"].numpy()[slots] == 1)
        & storage["clean_goal"].numpy()[slots]
        & (storage["initial_goal_distance"].numpy()[slots] >= 15)
    )
    p_far = float((far / choices[valid]).mean())
    replay = {
        key: metrics[key]
        for key in (
            "replay_transitions",
            "replay_positive_rewards",
            "replay_positive_fraction",
            "replay_eligible_episodes",
            "replay_eligible_successes",
            "replay_eligible_clean_goals",
            "replay_window_goal_probability",
            "replay_window_clean_goal_probability",
        )
    }
    replay.update(
        eligible_clean_goals_from_15m=int(far.sum()),
        window_clean_goal_from_15m_probability=p_far,
        expected_clean_goals_from_15m_per_batch=p_far * cfg["batch_size"],
    )
    return cfg, dict(
        env_steps=final["step"],
        updates=final["updates"],
        seconds=final["elapsed_seconds"],
        sps=final["step"] / final["elapsed_seconds"],
        actual_gamma=observed,
        unclipped_gamma=heuristic,
        changed_training_config=training_changes,
        replay=replay,
    )


def compare(cohort_data, cfg, curve, scratch):
    base_rows = cohort_data[1]
    rows, _ = measure(B / "evaluations/step-10000000.json", BUDGET, cohort_data)
    ppo_best_step = scratch["best_step"]
    paths = {
        "原始 SDC-PPO 10M": (PPO / "evaluations/step-10000000.json", BUDGET),
        f"从零 SDC-PPO 最佳（{ppo_best_step / 1e6:g}M）": (
            A / "evaluations" / f"step-{ppo_best_step:08d}.json",
            ppo_best_step,
        ),
        "TD-MPC2 原生 γ=0.95 10M": (NATIVE / "evaluations" / f"{LABEL}.json", BUDGET),
        "TD-MPC2 原生 γ=0.98 10M": (B / "evaluations/step-10000000.json", BUDGET),
        "TD-MPC2 DDR-v1 γ=0.95 10M": (DDR / "evaluations/step-10000000.json", BUDGET),
    }
    models = {label: measure(path, step, cohort_data)[1] for label, (path, step) in paths.items()}
    files = {label: str(path.relative_to(EXPERIMENTS)) for label, (path, _) in paths.items()}
    write_csv(
        B / "model_comparison.csv",
        [
            {
                "model": label,
                "source": files[label],
                **{k: s[k]["mean"] for k in KEYS},
                **{k + "_count": v["count"] for k, v in s.items() if "count" in v},
            }
            for label, s in models.items()
        ],
    )
    paired = {
        key: {"n": v["n"], "gamma098_minus_gamma095": v["ppo_minus_tdmpc2"], "ci95": v["ci95"]}
        for key, v in paired_results(rows, base_rows, read(PPO / "config.json")).items()
    }
    matches = {}
    comparison_csv = []
    for step in cfg["drive_eval_steps"]:
        # Original final archival evaluation is the primary reference. The earlier
        # native-weight evaluations include all 256 outcomes from the same checkpoint protocol.
        path = (
            NATIVE / "evaluations" / f"{LABEL}.json"
            if step == BUDGET
            else DDR / "evaluations" / f"native-step-{step:08d}.json"
        )
        _, older = measure(path, step, cohort_data)
        newer = curve[step]
        matches[step] = {
            "source_gamma095": str(path.relative_to(EXPERIMENTS)),
            "gamma095": older,
            "gamma098": newer,
        }
        for key in KEYS:
            comparison_csv.append(
                dict(
                    env_steps=step,
                    metric=key,
                    gamma095=older[key]["mean"],
                    gamma098=newer[key]["mean"],
                    difference=newer[key]["mean"] - older[key]["mean"],
                )
            )
    write_csv(B / "gamma_matched_budgets.csv", comparison_csv)
    return models, files, paired, matches


def difference_table(paired):
    lines = ["| 原生指标 | γ=0.98 减 γ=0.95 | 场景配对 95% 区间 |", "| --- | ---: | ---: |"]
    for k in KEYS:
        q = paired[k]
        unit = "" if k in ("native_episode_return", "average_speed_mps") else " 个百分点"
        scale = 100 if unit else 1
        lo, hi = q["ci95"]
        lines.append(
            f"| {NAMES[k]} | {scale * q['gamma098_minus_gamma095']:+.3f}{unit} | "
            f"[{scale * lo:+.3f}, {scale * hi:+.3f}]{unit} |"
        )
    return "\n".join(lines)


def interpretation(paired, train):
    outside = paired["outside_success_rate"]
    total = paired["success_rate"]
    ret = paired["native_episode_return"]
    if outside["ci95"][0] > 0:
        primary = "提高 γ 后，目标外到达率在这批配对地图上提高。"
    elif outside["ci95"][1] < 0:
        primary = "提高 γ 后，目标外到达率在这批配对地图上下降。"
    else:
        primary = "目标外到达率差值的配对区间包含零，这次训练尚未证实 γ=0.98 能稳定改善目标外到达。"
    changes = (
        f"总到达率变化 {total['gamma098_minus_gamma095'] * 100:+.2f} 个百分点，原生回报变化 "
        f"{ret['gamma098_minus_gamma095']:+.3f}。平均车速变化 "
        f"{paired['average_speed_mps']['gamma098_minus_gamma095']:+.3f} m/s，路线完成度变化 "
        f"{paired['route_completion']['gamma098_minus_gamma095'] * 100:+.2f} 个百分点。碰撞和出界分别变化 "
        f"{paired['collision_rate']['gamma098_minus_gamma095'] * 100:+.2f}、"
        f"{paired['offroad_rate']['gamma098_minus_gamma095'] * 100:+.2f} 个百分点。"
    )
    exposure = train["replay"]["expected_clean_goals_from_15m_per_batch"]
    if outside["ci95"][0] > 0 and ret["gamma098_minus_gamma095"] >= 0:
        next_topic = (
            "优先验证长期价值传播。在独立训练种子上复查同一个 γ 单变量对照，并观察真实分支回报的 "
            "Critic 排序是否同步改善，区分回报折扣变化与驾驶策略变化。"
        )
    elif exposure < 0.25:
        next_topic = (
            "优先研究 Replay 中成功样本的暴露。下一次对照可固定 γ、损失和原生奖励，只改变"
            "目标外成功窗口进入小批量的概率，跟踪真实分支动作排序与同批地图的驾驶结果。"
        )
    else:
        next_topic = (
            "优先研究世界模型与 Critic 的学习。在 γ=0.98 的冻结模型上复查真实分支回报的排序、"
            "危险状态奖励误差和持久性基线，定位提高折扣后残余的价值误差。"
        )
    return primary + changes, next_topic


def main():
    cfg, train = actual_training()
    c = cohort()
    curve = record_curve(B, cfg["drive_eval_steps"], c)
    best, tied = select_best(curve, WEIGHTS)
    a = read(A / "summary.json")
    assert a["env_steps"] == 50_000_000 and len(a["milestones"]) == 6
    models, paths, paired, matches = compare(c, cfg, curve, a)
    diagnostics = read(EXPERIMENTS / "diagnose_world_model_critic/summary.json")["online"]
    evidence = {
        "gamma095_state_spearman": diagnostics["counterfactual"]["rank"]["q_vs_G"]["state_spearman"]["mean"],
        "gamma095_latent_rmse_ratios": [diagnostics["world"][str(h)]["all"]["rmse_ratio"] for h in (1, 2, 3)],
        "gamma095_expected_far_clean_goals_per_batch": cfg["batch_size"]
        * diagnostics["replay"]["window_clean_goal_from_15m_probability"],
    }
    verdict, next_topic = interpretation(paired, train)
    best_a = a["best_step"]
    best_a_weight = cpu_load(A / a["best_checkpoint"])
    old_ppo = cpu_load(PPO / "checkpoints/latest.pt")
    old_ppo_count = int(next(iter(old_ppo["optimizer"]["state"].values()))["step"].item())
    summary = dict(
        **train,
        seed=cfg["seed"],
        evaluation_seed=cfg["drive_eval_seed"],
        milestones=curve,
        best_step=best,
        tied_best_steps=tied,
        best_checkpoint=f"checkpoints/{LABEL}/step-{best:08d}.pt",
        final_checkpoint=f"checkpoints/{LABEL}/final.pt",
        full_resume=f"checkpoints/{LABEL}/resume.pt",
        matched_budgets=matches,
        paired_gamma_effect=paired,
        five_models=models,
        sources=paths,
        prior_diagnostics=evidence,
        interpretation=verdict,
        next_topic=next_topic,
        ppo_best_execution=dict(
            env_steps=best_a,
            optimizer_updates=best_a_weight["optimizer_steps"],
            seconds=best_a_weight["elapsed_seconds"],
        ),
        ppo_original_execution=dict(
            env_steps=old_ppo["env_steps"],
            optimizer_updates=old_ppo_count,
            seconds=old_ppo["elapsed_seconds"],
        ),
    )
    write_json(B / "summary.json", summary)
    a_curve = {int(s): m for s, m in a["milestones"].items()}
    end_actions = a["stability_last_100_rollouts"]["50000000"]
    peak_actions = a["stability_last_100_rollouts"][str(best_a)]
    old = a["historical_native_metrics"]["original_10m"]["10000000"]
    restarted = a["historical_native_metrics"]["restarted"]["50000000"]
    last_a = a_curve[50_000_000]
    last_b = curve[BUDGET]
    ddr = list(models.values())[-1]
    ppo10 = list(models.values())[0]
    pbest = a_curve[best_a]
    far = train["replay"]
    post_peak = pbest["success_rate"]["count"] - last_a["success_rate"]["count"]
    a_trend = f"50M 比本次最高点少到达 {post_peak} 个场景。" if post_peak else "50M 达到本次六点最高到达数。"
    by_budget = [
        "| 步数 | γ=.95 总到达 | γ=.98 总到达 | γ=.95 目标外 | γ=.98 目标外 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for step, m in matches.items():
        by_budget.append(
            f"| {step:,} | {m['gamma095']['success_rate']['count']}/256 | "
            f"{m['gamma098']['success_rate']['count']}/256 | {m['gamma095']['outside_success_rate']['count']}/224 | "
            f"{m['gamma098']['outside_success_rate']['count']}/224 |"
        )
    write_report(
        B / "REPORT.md",
        [
            "# 连续正式实验 · 50M SDC-PPO 与 10M 原生 TD-MPC2 γ=0.98",
            "两项实验依次完成。PPO 完成全部六次评估并保存报告后，顺序脚本启动 TD-MPC2。"
            "两组均从零初始化，使用相同的 10,000 个 WOMD 训练场景、原生奖励和固定 256 个验证场景。"
            "目标外子集是初始距目标 ≥2 m 的 224 个场景，到达使用原生 success，允许途中发生碰撞或出界。",
            "## 执行情况",
            "| 实验 | 自车环境步 | 更新次数 | 训练耗时 | 平均 SPS | 最佳验证权重 | 最终权重 |\n"
            "| --- | ---: | --- | ---: | ---: | --- | --- |\n"
            f"| 连续调度 PPO | {a['env_steps']:,} | {a['rollouts']:,} 个 rollout，{a['optimizer_updates']:,} 次 Adam 更新 | "
            f"{a['seconds'] / 3600:.2f} h | {a['sps']:,.1f} | [{best_a / 1e6:g}M](../sdc_ppo_50m_scratch/checkpoints/best.pt) | "
            "[50M](../sdc_ppo_50m_scratch/checkpoints/final.pt) |\n"
            f"| TD-MPC2 γ=0.98 | {train['env_steps']:,} | {train['updates']:,} 次 TD-MPC2 更新 | "
            f"{train['seconds'] / 3600:.2f} h | {train['sps']:.1f} | [{best / 1e6:g}M](checkpoints/{LABEL}/best.pt) | "
            f"[10M](checkpoints/{LABEL}/final.pt) |",
            "时长为各训练器的实际累计时间，包含中途评估，最终评估另计。最佳权重按这批验证场景上的原生总到达率选择，同分取最早检查点。",
            "## A · 全程连续学习率的 PPO",
            table([(f"{s / 1e6:g}M", v) for s, v in a_curve.items()], "步数"),
            f"原始 PPO 10M 的总到达/目标外到达为 {old['success_rate']['count']}/256、{old['outside_success_rate']['count']}/224，"
            f"有学习率跳变的续训 50M 为 {restarted['success_rate']['count']}/256、{restarted['outside_success_rate']['count']}/224，"
            f"本次从零 50M 为 {last_a['success_rate']['count']}/256、{last_a['outside_success_rate']['count']}/224。{a_trend}"
            "三种训练历程的前段学习率和在线采样也有差异。单种子数据不能把退化全部归因于学习率跳变，也不能确定性能上限。"
            " [PPO 对照和训练稳定性](../sdc_ppo_50m_scratch/REPORT.md)",
            f"在最佳点之前最近 100 个 rollout，平均近似 KL 为 {peak_actions['approx_kl']:.3f}。"
            f"50M 前最近 100 个 rollout 的纵向高斯标准差为 {end_actions['policy_gaussian_std_longitudinal']:.3f}，"
            f"确定性纵向动作达到 +0.95 以上的比例为 {end_actions['det_upper_fraction_longitudinal']:.2%}。"
            f"50M 验证车速为 {last_a['average_speed_mps']['mean']:.2f} m/s，出界率为 {last_a['offroad_rate']['mean']:.2%}。"
            "这是动作分布与驾驶表现的同期观察。",
            "## B · 原生奖励下提高 γ",
            f"当前 TD-MPC2 的 episode_length={cfg['episode_length']}、discount_denom={cfg['discount_denom']}，"
            f"未截断值 1−5/90={train['unclipped_gamma']:.6f}，上限 {cfg['discount_max']}。唯一训练参数变更为下限 "
            "0.95 → 0.98。训练器实际打印 Discount factor: 0.98，Critic 的 TD 目标和 MPPI 的价值估计均读取同一 agent.discount。"
            f"以 60 步后回报为例，权重从 {0.95**60:.3f} 变为 {0.98**60:.3f}。 [实际折扣日志](configs/runtime-discount.json) · "
            "[运行配置](configs/tdmpc2-seed-1.json)",
            table([(f"{s / 1e6:g}M", v) for s, v in curve.items()], "步数"),
            "### 同预算原生 γ=0.95 对照",
            "\n".join(by_budget),
            "0.5M 至 5M 的 γ=.95 行取自此前使用对应原生训练权重的同协议复评，只读取原生指标。"
            "10M 使用原生 γ=.95 实验的原始逐场景归档。[各预算八项差值](gamma_matched_budgets.csv)",
            verdict,
            difference_table(paired),
            "差值区间取 20,000 次配对场景有放回抽样的百分位数。各模型均为 Seed 1，区间不包含训练种子之间的波动。",
            "## 五个模型的原生驾驶表现",
            table(models.items(), "模型", tuple(k for k in KEYS if k != "timeout_rate")),
            f"DDR-v1 与原生 γ=.98 的目标外到达为 {ddr['outside_success_rate']['count']}/224 和 "
            f"{last_b['outside_success_rate']['count']}/224，出界率为 {ddr['offroad_rate']['mean']:.2%} 和 "
            f"{last_b['offroad_rate']['mean']:.2%}。这两组同时改变了奖励和折扣，差异只能用于描述方案表现。",
            f"原始 PPO 10M、最佳 PPO {best_a / 1e6:g}M、原生 TD-MPC2 γ=.98 各有 "
            f"{ppo10['success_rate']['count']}、{pbest['success_rate']['count']}、{last_b['success_rate']['count']} 个场景到达。"
            f"对应训练分别进行 {old_ppo_count:,}、{best_a_weight['optimizer_steps']:,} 次 PPO Adam 小批量更新和 "
            f"{train['updates']:,} 次 TD-MPC2 更新，训练时长约 {old_ppo['elapsed_seconds'] / 3600:.2f}、"
            f"{best_a_weight['elapsed_seconds'] / 3600:.2f}、{train['seconds'] / 3600:.2f} 小时。"
            "PPO 用确定性均值动作，TD-MPC2 用固定评估种子的 MPPI。场景和原生评价一致，算法、数据复用、计算预算和选模机会各异。",
            "## 下一步优先方向",
            next_topic,
            f"原生 γ=.98 最终 Replay 有 {far['replay_positive_rewards']:,}/{far['replay_transitions']:,} 个正奖励转移。"
            f"起点 ≥15 m 无事故到达终点在每批 256 个实际采样窗口中的期望命中数为 "
            f"γ=.95 {evidence['gamma095_expected_far_clean_goals_per_batch']:.3f}、γ=.98 {far['expected_clean_goals_from_15m_per_batch']:.3f}。"
            f"既往 γ=.95 冻结模型的状态内 Critic Spearman 为 {evidence['gamma095_state_spearman']:.3f}，"
            "1/2/3 步潜状态误差相对持久性基线为 "
            + " / ".join(f"{x:.2f}" for x in evidence["gamma095_latent_rmse_ratios"])
            + " 倍。这些排序和预测诊断只测过旧模型。DDR-v1 道路保持项的因果贡献也需要独立对照。"
            " [历史诊断](../diagnose_world_model_critic/REPORT.md)",
            f"[B 学习曲线](learning_curve.csv) · [所有检查点逐场景数据](per_scene.csv) · [五模型对比 CSV](model_comparison.csv) · "
            f"[汇总与来源](summary.json) · [完整续训状态](checkpoints/{LABEL}/resume.pt) · [训练日志](logs/tdmpc2-seed-1.log)",
        ],
    )
    print(
        f"B complete: {train['env_steps']:,} environment steps, {train['updates']:,} updates, best {best:,}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
