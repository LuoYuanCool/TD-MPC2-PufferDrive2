#!/usr/bin/env python3
"""Make the final report and video after a 10M experiment exits successfully."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analyze_online import DRIVING_DISTANCE, analyze, read_jsonl
from trainer.pufferdrive_telemetry import ACTION_EDGES


def plots(output, rows, evaluations):
    steps = np.asarray([r["env_steps"] for r in rows]) / 1e6
    eval_steps = np.asarray([r["env_steps"] for r in evaluations]) / 1e6
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    ax = axes[0, 0]
    for key, label in (("success", "All goals"), ("learnable_goal", "Goals from outside radius"),
                       ("clean_goal", "Clean goals from outside radius"),
                       ("collision_rate", "Any collision"), ("offroad_rate", "Any off-road")):
        ax.plot(eval_steps, [100 * r[key] for r in evaluations], label=label)
    ax.set(ylabel="Validation episodes (%)", xlabel="Environment steps (millions)")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 1]
    ax.plot(eval_steps, [r["route_completion"] for r in evaluations], label="Route completion")
    ax.set(ylabel="Relative goal distance completed", xlabel="Environment steps (millions)")
    speed = ax.twinx()
    speed.plot(eval_steps, [r["average_speed"] for r in evaluations], color="tab:orange", label="Speed")
    speed.set_ylabel("Mean speed (m/s)", color="tab:orange")

    ax = axes[1, 0]
    for key, label in (("replay_positive_fraction", "Positive reward transitions"),
                       ("replay_window_learnable_goal_probability", "Windows with a nontrivial goal"),
                       ("replay_window_clean_goal_probability", "Windows with a clean goal")):
        ax.plot(steps, [100 * r[key] for r in rows], label=label, linewidth=.9)
    ax.set(ylabel="Replay population (%)", xlabel="Environment steps (millions)")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 1]
    for key, label in (("replay_collision_fraction", "Collision transition"),
                       ("replay_offroad_fraction", "Off-road transition"),
                       ("replay_success_fraction", "Episode reaches goal"),
                       ("replay_eligible_success_fraction", "Eligible episode reaches goal")):
        ax.plot(steps, [100 * r[key] for r in rows], label=label, linewidth=.9)
    ax.set(ylabel="Replay population (%)", xlabel="Environment steps (millions)")
    ax.legend(fontsize=8, frameon=False)

    for ax, key, name in zip(axes[2], ("acceleration_histogram", "steering_histogram"), ("Acceleration", "Steering")):
        hist = np.asarray([r[key] for r in rows], dtype=float)
        hist /= hist.sum(axis=1, keepdims=True)
        image = ax.pcolormesh(np.r_[0, steps], ACTION_EDGES, hist.T, shading="flat", cmap="magma")
        ax.set(ylabel=f"{name} action", xlabel="Environment steps (millions)")
        fig.colorbar(image, ax=ax, label="Fraction in bin")
    fig.savefig(output / "figures" / "online-driving.png", dpi=165)
    plt.close(fig)

    keys = ("consistency_loss", "reward_loss", "value_loss", "termination_loss", "pi_loss", "total_loss")
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True, layout="constrained")
    for ax, key in zip(axes.flat, keys):
        values = np.asarray([r.get(key) for r in rows], dtype=float)
        ax.plot(steps, values, linewidth=.6, color="tab:blue", alpha=.65)
        ax.set_ylabel(key.replace("_", " ").capitalize())
        ax.grid(alpha=.18)
    for ax in axes[-1]:
        ax.set_xlabel("Environment steps (millions)")
    fig.savefig(output / "figures" / "online-losses.png", dpi=165)
    plt.close(fig)


def render_video(output, seed):
    name = "tdmpc2-online-driving.mp4"
    driver = Path(__file__).with_name("render_evaluation.py")
    env = os.environ.copy()
    port = Path("/tmp/liangshuang-pufferdrive-xvfb/usr/bin")
    if port.is_dir():
        env["PATH"] = f"{port}{os.pathsep}{env['PATH']}"
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    xvfb = shutil.which("xvfb-run", path=env["PATH"])
    prefix = [xvfb, "-a", "-s", "-screen 0 1280x720x24 -nolisten tcp"] if xvfb else []
    if not xvfb and not env.get("DISPLAY"):
        raise RuntimeError("Xvfb or an existing display is needed for the official driving renderer")
    with (output / "logs" / "driving-video.log").open("w") as log:
        subprocess.run([*prefix, sys.executable, str(driver), "--output", str(output), "--seed", str(seed),
                        "--video-name", name], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads((output / "videos" / name).with_suffix(".json").read_text())


def validation_table(evaluations):
    header = ["| 步数 | 到达 | 半径外到达 | 无事故到达 | 碰撞 | 出界 | 平均回报 |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    data = [
        f"| {r['env_steps']:,} | {r['success']:.2%} | {r['learnable_goal']:.2%} | {r['clean_goal']:.2%} | "
        f"{r['collision_rate']:.2%} | {r['offroad_rate']:.2%} | {r['episode_reward']:.2f} |" for r in evaluations
    ]
    return "\n".join(header + data)


def expert_decision(cfg, analysis, result):
    scenarios = [r for r in result["scenarios"] if r["start_goal_distance"] >= DRIVING_DISTANCE]
    clean = sum(r["clean_goal"] for r in scenarios)
    exposure = analysis["replay"]["window_clean_goal_from_15m_probability"] * cfg["batch_size"]
    reward_prediction = analysis["model_on_replay"]["positive_learnable"].get("predicted_reward")
    needs_experts = exposure < 1 and (clean == 0 or reward_prediction is None or reward_prediction <= 0)
    return dict(replay_clean_goals_from_15m=analysis["replay"]["eligible_clean_goals_from_15m"],
                expected_clean_goals_from_15m_per_batch=exposure, validation_scenes_from_15m=len(scenarios),
                validation_clean_goals_from_15m=clean, mean_predicted_goal_reward=reward_prediction,
                run_expert_initialization=needs_experts)


def report_text(output, seed, cfg, weights, analysis, result, evaluations, scene, video_error, recommendation):
    label = f"tdmpc2-seed-{seed}"
    train = analysis["completed_training"]
    replay = analysis["replay"]
    val = result["metrics"]
    elapsed = weights["elapsed_seconds"]
    val_outside = sum(not r["starts_inside_goal_radius"] for r in result["scenarios"])
    val_real = int(val["learnable_goal"] * result["episodes"])
    val_clean = int(val["clean_goal"] * result["episodes"])
    missed = [r for r in result["scenarios"] if not r["success"] and not r["starts_inside_goal_radius"]]
    too_little_motion = sum(r["average_speed"] * r["episode_length"] * .1 < r["start_goal_distance"] - 2 for r in missed)
    prediction = analysis["model_on_replay"]["positive_learnable"]
    exposure = replay["window_clean_goal_probability"] * cfg["batch_size"]
    expert = cfg.get("drive_expert_manifest")
    diagnostic = "ONLINE_100K_DIAGNOSTICS.md"
    mode = "纯在线"
    data = "训练数据全部由在线环境产生。"
    command = "run-online-10m.sh"
    if expert:
        mode = "WOMD 专家回放初始化"
        command = "run-expert-10m.sh"
        manifest = json.loads(Path(expert).read_text())
        data = (f"训练开始时向回放写入 {manifest['episodes']:,} 条专家路线、"
                f"{manifest['transitions']:,} 个原生仿真转移，随后执行同一份在线训练。")
        pure = output.with_name("h3-10000000-steps")
        diagnostic = f"../{pure.name}/ONLINE_100K_DIAGNOSTICS.md"
        prior = json.loads((pure / "evaluations" / f"{label}.json").read_text())["metrics"]
        decision = (f"与同种子纯在线 1,000 万步相比，半径外无事故到达率从 {prior['clean_goal']:.2%} "
                    f"变为 {val['clean_goal']:.2%}，平均回报从 {prior['episode_reward']:.2f} "
                    f"变为 {val['episode_reward']:.2f}。单种子差值反映这次匹配对照。")
    else:
        long_exposure = recommendation["expected_clean_goals_from_15m_per_batch"]
        long_goals = recommendation["validation_clean_goals_from_15m"]
        long_scenarios = recommendation["validation_scenes_from_15m"]
        decision = (f"以起点至少距离目标 15 m 的路线作为单独的驾驶经验诊断。回放中每批期望命中 "
                    f"{long_exposure:.3f} 个此类无事故到达终点，验证有 {long_goals}/{long_scenarios} "
                    f"个此类路线无事故到达。")
        if recommendation["run_expert_initialization"]:
            decision += "末期每批仍不足一个长路线到达样本，同时验证缺少长路线成功或奖励模型仍系统性低估到达。开展独立的专家回放对照。"
        else:
            decision += "本轮这些指标暂未同时满足探索样本稀缺和驾驶表现受限的判据。保留独立专家对照配置。"
    if scene:
        video = (f"视频展示固定评估的地图 {scene['map_id']}，场景 ID `{scene['scenario_id']}`，从距目标 "
                 f"{scene['start_goal_distance']:.1f} m 处起步，重放 {scene['episode_length']} 个实际评估动作，"
                 f"回报 {scene['episode_reward']:.2f}。 [驾驶视频](videos/{scene['file']})")
    else:
        video = f"当前渲染器报错，评估动作已保留，可独立重制视频。{video_error or ''} [渲染日志](logs/driving-video.log)"
    feasibility = output / "evaluations/expert-inverse-feasibility.json"
    feasibility_link = " [WOMD 反推与原生执行测试](evaluations/expert-inverse-feasibility.json)" if feasibility.is_file() else ""
    actual_reward = f"{prediction['predicted_reward']:.3f}" if prediction.get("count") else "无可测样本"
    return f"""# PufferDrive 2.0 上的原版 TD-MPC2 {mode}驾驶实验

Seed {seed} 完成 **{weights['step']:,} 环境步、{weights['updates']:,} 次更新**。单张 RTX PRO 6000 Blackwell 用时 {elapsed / 3600:.2f} 小时，平均 {weights['step'] / elapsed:.1f} SPS。采用修复版 WOMD 交通回放和 SDC 连续控制，Classic 车辆动力学、原生奖励与目标判据沿用 PufferDrive。世界模型、损失、Policy Prior 与 MPPI 更新沿用 TD-MPC2。{data} [解析后配置](configs/{label}.json) [训练日志](logs/{label}.log) [TD-MPC2 论文](https://arxiv.org/html/2310.16828v2)

## 固定场景的驾驶效果

在固定 256 个验证场景中，到达率 {val['success']:.2%}，碰撞率 {val['collision_rate']:.2%}，驶出道路率 {val['offroad_rate']:.2%}，超时率 {val['truncated']:.2%}，平均回报 {val['episode_reward']:.2f}，均速 {val['average_speed']:.2f} m/s，平均目标距离完成度 {val['route_completion']:.2%}。开局在目标半径外的 {val_outside} 个场景中，{val_real} 个至少用了 H={cfg['horizon']} 步并到达，{val_clean} 个全程无碰撞和出界。各阶段使用同一套场景。单个种子测得的是这组地图上的表现。 [最终评估和动作序列](evaluations/{label}.json) [验证场景清单](configs/validation-map-ids.json)

在目标半径外起步且最终未到达的 {len(missed)} 个回合里，有 {too_little_motion} 个的实际行驶路程短于初始位置到目标边界的直线距离。即使方向完全正确，这些回合的行驶距离也不足以到达。

{validation_table(evaluations)}

## 成功经验、动作和奖励

10 万步诊断中，227 个到达有 169 个开局就在目标半径内，缓冲区只有 55 条可训练的半径外到达。其终点动作原始奖励均为 +1，Reward Model 平均预测 −0.028，五个 Q 的均值 −1.47。 [10 万步诊断]({diagnostic})

1,000 万步内累计完成 {train['episodes']:,} 个回合，到达 {train['successes']:,} 个（{train['success_rate']:.2%}），获得 {train['positive_rewards']:,} 次原生正奖励。{train['learnable_goals']:,} 个为半径外起步且长度至少 H 的到达，其中 {train['clean_learnable_goals']:,} 个无碰撞和出界，覆盖 {train['clean_learnable_goal_maps']:,} 张训练地图。累计 {train['collision_steps']:,} 个碰撞步和 {train['offroad_steps']:,} 个出界步。训练回合均速 {train['mean_episode_speed']:.2f} m/s，平均目标距离完成度 {train['mean_route_completion']:.2%}。 [逐回合日志](logs/{label}-episodes.jsonl)

末期回放含 {replay['transitions']:,} 个有效转移，其中 {replay['positive_rewards']:,} 个正奖励（{replay['positive_rewards'] / replay['transitions']:.3%}）。有效采样回合 {replay['eligible_episodes']:,} 个，{replay['eligible_learnable_goals']:,} 个有半径外到达终点，其中 {replay['eligible_clean_goals']:,} 个全程无事件。按实际采样器，256 个窗口平均涉及 {exposure:.2f} 个无事故的到达终点。末期终点动作原生奖励 +1 时，Reward Model 的平均预测为 {actual_reward}。 [回放、动作、奖励及预测诊断](evaluations/10m-exploration-evidence.json) [探索、动作与评估曲线](figures/online-driving.png) [损失曲线](figures/online-losses.png)

## 专家初始化与交付

{decision} 候选专家动作应按 Classic 的加减速与转向方程反推，在同一环境从第 0 帧实际执行。仅保留通过原生成功和连续性筛选的回合，以原始 TD-MPC2 Replay Buffer 格式初始化后，由同一在线算法继续训练。{feasibility_link} [WOMD 训练集](https://huggingface.co/datasets/daphne-cornelisse/pufferdrive_womd_train)

{video}

[最终 checkpoint](checkpoints/{label}/final.pt) · [续训状态](checkpoints/{label}/resume.pt) · [复现命令](../{command})
"""


def write_matched_comparison(output, label, cfg, analysis, result, evaluations):
    pure = output.with_name("h3-10000000-steps")
    pure_result = json.loads((pure / "evaluations" / f"{label}.json").read_text())
    pure_replay = json.loads((pure / "evaluations" / "10m-exploration-evidence.json").read_text())
    pure_learning = read_jsonl(pure / "evaluations" / f"{label}-learning.jsonl")
    pure_sets = {r["map_id"]: r for r in pure_result["scenarios"]}
    expert_sets = {r["map_id"]: r for r in result["scenarios"]}
    if set(pure_sets) != set(expert_sets):
        raise ValueError("Matched comparisons require identical validation map IDs")
    keys = ("clean_goal", "episode_reward", "collision_rate", "offroad_rate")
    names = ("Clean goals from outside radius (%)", "Episode return", "Collision (%)", "Off-road (%)")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, key, name in zip(axes.flat, keys, names):
        factor = 1 if key == "episode_reward" else 100
        for rows, tag in [(pure_learning, "Pure online"), (evaluations, "WOMD replay init")]:
            ax.plot([r["env_steps"] / 1e6 for r in rows], [factor * r[key] for r in rows], label=tag)
        ax.set(xlabel="Environment steps (millions)", ylabel=name)
        ax.grid(alpha=.15)
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure = output / "figures" / "matched-driving-comparison.png"
    fig.savefig(figure, dpi=165)
    plt.close(fig)

    deploy = {}
    for name, entry in [("pure", pure_result["metrics"]), ("expert", result["metrics"])]:
        deploy[name] = dict(goal=entry["success"], outside=entry["learnable_goal"], clean=entry["clean_goal"],
                            coll=entry["collision_rate"], offroad=entry["offroad_rate"], reward=entry["episode_reward"],
                            speed=entry["average_speed"], completion=entry["route_completion"])
    a, b = deploy["pure"], deploy["expert"]
    only_a = sum(row["clean_goal"] and not expert_sets[i]["clean_goal"] for i, row in pure_sets.items())
    only_b = sum(row["clean_goal"] and not pure_sets[i]["clean_goal"] for i, row in expert_sets.items())
    both = sum(row["clean_goal"] and expert_sets[i]["clean_goal"] for i, row in pure_sets.items())
    manifest = json.loads(Path(cfg["drive_expert_manifest"]).read_text())
    predicted_goal = [entry["model_on_replay"]["positive_learnable"].get("predicted_reward")
                      for entry in (pure_replay, analysis)]
    pure_prediction, expert_prediction = [f"{value:.3f}" if value is not None else "无样本" for value in predicted_goal]
    evicted = analysis["expert_replay_evicted_at"]
    retained = analysis["replay"]["expert_transitions"]
    retention = (f"初始化专家样本在第 {evicted:,} 在线步完全被替换。" if evicted is not None else
                 f"最终回放仍包含 {retained:,} 个初始化转移。")
    exposure = (analysis["replay"]["window_clean_goal_from_15m_probability"] * cfg["batch_size"])
    phase = {r["env_steps"]: r for r in evaluations}
    reference = {r["env_steps"]: r for r in pure_learning}
    stages = [s for s in (500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000) if s in phase and s in reference]
    stage_table = "\n".join(
        f"| {s:,} | {reference[s]['clean_goal']:.2%} | {phase[s]['clean_goal']:.2%} | "
        f"{reference[s]['episode_reward']:.2f} | {phase[s]['episode_reward']:.2f} |" for s in stages
    )
    comparison = f"""# TD-MPC2 驾驶实验的 WOMD 回放初始化对照

两组使用相同的修复版 PufferDrive 2.0、TD-MPC2 H=3、Seed 1、单卡、1,000 万在线步和 256 个固定验证场景。唯一的训练配置差异是启动时写入 {manifest['episodes']:,} 条 WOMD 路线、{manifest['transitions']:,} 个原生仿真转移。两组均用原始奖励与损失执行在线更新。 [纯在线报告]({pure.name}/ONLINE_10M_REPORT.md) [专家初始化报告]({output.name}/ONLINE_10M_REPORT.md)

| 最终指标 | 纯在线 | WOMD 回放初始化 |
| --- | ---: | ---: |
| 到达率 | {a['goal']:.2%} | {b['goal']:.2%} |
| 半径外到达率 | {a['outside']:.2%} | {b['outside']:.2%} |
| 半径外无事故到达率 | {a['clean']:.2%} | {b['clean']:.2%} |
| 碰撞率 | {a['coll']:.2%} | {b['coll']:.2%} |
| 驶出道路率 | {a['offroad']:.2%} | {b['offroad']:.2%} |
| 平均回报 | {a['reward']:.2f} | {b['reward']:.2f} |
| 平均速度 | {a['speed']:.2f} m/s | {b['speed']:.2f} m/s |
| 目标距离完成度 | {a['completion']:.2%} | {b['completion']:.2%} |

半径外无事故到达在同一批场景上，两组都成功的有 {both} 个，仅纯在线成功的有 {only_a} 个，仅初始化组成功的有 {only_b} 个。末期可采样的长路线无事故到达终点，初始化组每批期望命中 {exposure:.3f} 个，已见目标动作的奖励预测均值由 {pure_prediction} 变为 {expert_prediction}。{retention} [对照曲线]({output.name}/figures/{figure.name})

| 在线步数 | 纯在线无事故到达率 | 初始化无事故到达率 | 纯在线平均回报 | 初始化平均回报 |
| ---: | ---: | ---: | ---: | ---: |
{stage_table}

两组使用同一种子，结果描述这次匹配实验的样本效率与最终表现。 [纯在线最终评估]({pure.name}/evaluations/{label}.json) [初始化最终评估]({output.name}/evaluations/{label}.json)
"""
    (output.parent / "TD_MPC2_DRIVING_COMPARISON.md").write_text(comparison)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    output = args.output.resolve()
    seed = args.seed
    label = f"tdmpc2-seed-{seed}"
    cfg = json.loads((output / "configs" / f"{label}.json").read_text())
    weights = torch.load(output / "checkpoints" / label / "final.pt", weights_only=True, map_location="cpu")
    result = json.loads((output / "evaluations" / f"{label}.json").read_text())
    fixed = json.loads((output / "configs" / "validation-map-ids.json").read_text())
    if not weights["step"] == weights["updates"] == result["env_steps"] == cfg["steps"] == 10_000_000:
        raise ValueError("The run has not completed the 10M budget")
    if len(fixed) != 256 or sorted(fixed) != sorted(row["map_id"] for row in result["scenarios"]):
        raise ValueError("Final evaluation does not match the 256 fixed validation scenarios")
    logs = read_jsonl(output / "logs" / f"{label}.jsonl")
    rows = [r for _, r in sorted({r["env_steps"]: r for r in logs}.items())]
    evaluations = read_jsonl(output / "evaluations" / f"{label}-learning.jsonl")
    at_steps = {r["env_steps"]: r for r in evaluations if r["scenarios"] == 256}
    at_steps[weights["step"]] = dict(env_steps=weights["step"], **result["metrics"])
    validated = [r for _, r in sorted(at_steps.items())]
    analysis = analyze(output, seed)
    (output / "evaluations" / "10m-exploration-evidence.json").write_text(json.dumps(analysis, indent=2) + "\n")
    recommendation = None if cfg.get("drive_expert_manifest") else expert_decision(cfg, analysis, result)
    if recommendation is not None:
        decision_path = output / "evaluations" / "expert-init-decision.json"
        decision_path.write_text(json.dumps(recommendation, indent=2) + "\n")
    plots(output, rows, validated)
    scene, video_error = None, None
    try:
        scene = render_video(output, seed)
    except (OSError, subprocess.SubprocessError, RuntimeError) as error:
        video_error = str(error)
        print(f"Driving render failed: {error}", flush=True)
    path = output / "ONLINE_10M_REPORT.md"
    path.write_text(report_text(output, seed, cfg, weights, analysis, result, validated, scene, video_error, recommendation))
    print(path, flush=True)
    if cfg.get("drive_expert_manifest"):
        write_matched_comparison(output, label, cfg, analysis, result, validated)
    followup = output / "configs" / "expert-followup.enabled"
    if recommendation is not None and recommendation["run_expert_initialization"] and followup.is_file():
        command = Path(__file__).with_name("run-expert-10m.sh")
        session = f"tdmpc2-pufferdrive-expert10m-seed{seed}"
        candidate = output.with_name("h3-10000000-steps-expert-init") / "evaluations" / f"{label}.json"
        active = subprocess.run(["tmux", "has-session", "-t", f"={session}"], capture_output=True).returncode == 0
        if not active and not candidate.is_file():
            subprocess.run(["tmux", "new-session", "-d", "-s", session,
                            shlex.join(["bash", str(command), str(seed)])], check=True)
            print(f"Started the conditional WOMD replay experiment in {session}", flush=True)


if __name__ == "__main__":
    main()
