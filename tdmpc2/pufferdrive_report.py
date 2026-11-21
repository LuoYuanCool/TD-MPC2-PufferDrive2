import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = {
    "episode_reward": ("平均回合奖励", 1, ""),
    "episode_length": ("平均回合长度", 1, " 步"),
    "success": ("到达率", 100, "%"),
    "collision_rate": ("碰撞率", 100, "%"),
    "offroad_rate": ("驶出道路率", 100, "%"),
    "dnf_rate": ("未完成率（PufferDrive DNF）", 100, "%"),
    "average_speed": ("平均速度", 1, " m/s"),
    "route_completion": ("目标距离进度", 100, "%"),
    "batched_inference_ms": ("每批推理墙钟耗时", 1, " ms"),
    "amortized_inference_ms": ("摊销每场景推理耗时", 1, " ms"),
}


def render_videos(output, config, results):
    if not results:
        return
    env = os.environ.copy()
    fallback_xvfb = Path("/tmp/liangshuang-pufferdrive-xvfb/usr/bin")
    if fallback_xvfb.is_dir():
        env["PATH"] = str(fallback_xvfb) + os.pathsep + env["PATH"]
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    xvfb = shutil.which("xvfb-run", path=env["PATH"])
    command = [xvfb, "-a", "-s", "-screen 0 1280x720x24 -nolisten tcp"] if xvfb else []
    driver = Path(__file__).with_name("pufferdrive_video.py")
    human_replay = Path(__file__).with_name("pufferdrive_human_replay.py")
    repo = Path(config["drive_map_dir"]).parents[3]
    for result in results:
        seed = result["seed"]
        label = f"tdmpc2-seed-{seed}"
        arguments = ["--output", str(output), "--seed", str(seed)]
        if not (output / "videos" / f"{label}.mp4").is_file():
            with (output / "logs" / f"{label}-video.log").open("a") as log:
                subprocess.run([*command, sys.executable, str(driver), *arguments],
                               cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not config.get("drive_adapter_version") and not (output / "evaluations" / f"{label}-official-human-replay.json").is_file():
            with (output / "logs" / f"{label}-official-human-replay.log").open("a") as log:
                subprocess.run([sys.executable, str(human_replay), *arguments], cwd=repo, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=False)


def jsonl(path):
    return pd.read_json(path, lines=True) if path.exists() and path.stat().st_size else pd.DataFrame()


def plot(output):
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True, layout="constrained")
    fields = ["episode_reward", "total_loss", "consistency_loss", "reward_loss", "value_loss", "pi_loss"]
    for seed in (1, 2, 3):
        history = jsonl(output / "logs" / f"tdmpc2-seed-{seed}.jsonl")
        episodes = jsonl(output / "logs" / f"tdmpc2-seed-{seed}-episodes.jsonl")
        for ax, key in zip(axes.flat, fields):
            data = episodes if key == "episode_reward" else history
            if key in data:
                smoothed = data[key].rolling(200 if key == "episode_reward" else 20, min_periods=1).mean()
                ax.plot(data.env_steps / 1e6, smoothed, label=f"Seed {seed}", linewidth=1.1)
            ax.set_ylabel(key.replace("_", " ").capitalize())
            ax.grid(alpha=0.2)
    if axes.flat[0].lines:
        axes.flat[0].legend(frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Environment steps (millions)")
    fig.savefig(output / "figures" / "tdmpc2-training.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")
    learning_series = []
    for algorithm, color in (("tdmpc2", "#12658e"), ("ppo", "#c67537")):
        traces = []
        for seed in (1, 2, 3):
            trace = jsonl(output / "evaluations" / f"{algorithm}-seed-{seed}-learning.jsonl")
            if not trace.empty:
                traces.append(trace.assign(seed=seed, algorithm=algorithm))
        if not traces:
            continue
        data = pd.concat(traces, ignore_index=True).drop_duplicates(["seed", "env_steps"], keep="last")
        learning_series.append(data)
        for ax, key in zip(axes.flat, ("success", "collision_rate", "offroad_rate", "episode_reward")):
            average = data.groupby("env_steps")[key].agg(["mean", "std"])
            x = average.index.to_numpy() / 1e6
            ax.plot(x, average["mean"].to_numpy(), label=algorithm.upper(), color=color)
            if len(traces) == 3:
                ax.fill_between(x, average["mean"] - average["std"], average["mean"] + average["std"], color=color, alpha=0.18)
            ax.set_ylabel(key.replace("_", " ").capitalize())
            ax.grid(alpha=0.2)
    if learning_series:
        axes.flat[0].legend(frameon=False)
        for ax in axes[-1]:
            ax.set_xlabel("Environment steps (millions)")
        fig.savefig(output / "figures" / "matched-sample-efficiency.png", dpi=160)
        pd.concat(learning_series).to_csv(output / "evaluations" / "matched-learning-curves.csv", index=False)
    plt.close(fig)


def result_table(output):
    algorithms = ["tdmpc2", "ppo"]
    results = {algorithm: [] for algorithm in algorithms}
    per_seed = []
    for algorithm in algorithms:
        for seed in (1, 2, 3):
            path = output / "evaluations" / f"{algorithm}-seed-{seed}.json"
            if path.is_file():
                result = json.loads(path.read_text())
                results[algorithm].append(result)
                per_seed.append(dict(algorithm=algorithm, seed=seed, env_steps=result["env_steps"],
                                     episodes=result["episodes"], **result["metrics"]))
    if per_seed:
        pd.DataFrame(per_seed).to_csv(output / "evaluations" / "final-summary.csv", index=False)
    lines = ["| 指标 | TD-MPC2 均值 ± 样本标准差 | PPO 均值 ± 样本标准差 |", "| --- | ---: | ---: |"]
    for key, (label, multiplier, unit) in METRICS.items():
        values = []
        for algorithm in algorithms:
            series = [row["metrics"][key] * multiplier for row in results[algorithm]]
            if len(series) >= 2:
                values.append(f"{np.mean(series):.3f} ± {np.std(series, ddof=1):.3f}{unit}（n={len(series)}）")
            elif series:
                values.append(f"{series[0]:.3f}{unit}（n=1）")
            else:
                values.append("待完成")
        lines.append(f"| {label} | {values[0]} | {values[1]} |")
    return "\n".join(lines), results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    plot(output)
    table, results = result_table(output)
    config = json.loads((output / "configs" / "tdmpc2-seed-1.json").read_text())
    map_ids = json.loads((output / "configs" / "validation-map-ids.json").read_text())
    td_revision = (output / "configs" / "tdmpc2-revision.txt").read_text().strip()
    drive_revision = (output / "configs" / "pufferdrive-revision.txt").read_text().strip()
    render_videos(output, config, results["tdmpc2"])
    rows = []
    for algorithm in ("tdmpc2", "ppo"):
        for seed in (1, 2, 3):
            label = f"{algorithm}-seed-{seed}"
            checkpoint = Path(f"checkpoints/{label}/final.pt" if algorithm == "tdmpc2" else f"checkpoints/{label}.pt")
            completed = next((result for result in results[algorithm] if result["seed"] == seed), None)
            history = jsonl(output / "logs" / f"{label}.jsonl")
            if completed:
                step = completed["env_steps"]
                status = f"完成，{step:,} 步，[权重]({checkpoint})"
            elif not history.empty:
                status = f"日志已记录 {int(history.env_steps.iloc[-1]):,} 步，训练进行中"
            else:
                status = "排队"
            if not history.empty:
                elapsed_col = "elapsed_seconds" if algorithm == "tdmpc2" else "uptime"
                elapsed = history[elapsed_col].iloc[-1]
                status += f"，{elapsed / 3600:.2f} 小时，累计平均 {history.env_steps.iloc[-1] / elapsed:,.1f} SPS"
            rows.append(f"- {algorithm.upper()} seed {seed} {status}。 [日志](logs/{label}.jsonl)" if not history.empty
                        else f"- {algorithm.upper()} seed {seed} {status}。")
    runs = "\n".join(rows)
    report = f"""# TD-MPC2 在 PufferDrive 2.0 的连续驾驶实验

## 任务与实现

使用 TD-MPC2 提交 `{td_revision[:7]}` 和 PufferDrive 2.0 提交 `{drive_revision[:7]}`，计算环境为单张 RTX PRO 6000 Blackwell。训练启动在世界模型更新的编译阶段遇到吞吐停滞，改用 CUDA Graph 捕获整次官方更新。按回放轨迹索引批量抽取样本，采样分布仍为均匀抽取合格回合后均匀抽取片段。 [运行记录](logs/run.log) [依赖版本](configs/python-environment.txt)

训练使用现有 WOMD 的 {config['drive_num_maps']:,} 个训练场景。独立测试从 WOMD 验证集固定抽取 {len(map_ids)} 个场景，种子 1、2、3 对两个算法共用场景清单。训练期间的学习曲线使用固定清单的前 {config['eval_episodes']} 个场景，每 {config['eval_freq']:,} 个环境决策步评估一次。 [验证场景清单](configs/validation-map-ids.json)

每个场景只控制 SDC，背景交通按 PufferDrive 的专家回放机制推进。输入是原生自车、邻车和道路特征，输出是两个归一化连续动作。经典动力学将纵向动作映射至 ±4 m/s²，时间步长为 0.1 秒。原生到达奖励为 +1，碰撞、出界各为 -0.5，保留原生平滑惩罚。首次到达结束回合，90 步时限标记为截断，回放保存边界处的真实末帧与终止标记。 [PufferDrive 2.0](https://github.com/Emerge-Lab/PufferDrive/tree/2.0)

TD-MPC2 采用官方 5M 单任务架构及 episodic 训练。编码器将状态映射至 SimNorm 潜空间。MPPI 用官方世界模型计算候选动作的多步潜状态、奖励、终止和终端 Q 值，每个场景保持自己的暖启动均值，使用 {config['horizon']} 步规划、{config['iterations']} 次迭代、{config['num_samples']} 个候选、{config['num_elites']} 个精英和 {config['num_pi_trajs']} 条策略先验轨迹。使用官方联合嵌入一致性、分布式奖励与价值、终止和策略先验训练目标，保留 EMA target Q 和轨迹片段回放。批量采样 {config['drive_envs']} 个场景，按每个实际环境步一次梯度更新计数。 [论文](https://arxiv.org/abs/2310.16828) [官方源码](https://github.com/nicklashansen/tdmpc2)

PPO 对照采用 PufferLib PPO 训练器和原生 Drive 前馈策略，共用 SDC 环境、奖励、连续动作、训练地图和验证清单。每个 seed 的目标预算为 {config['steps']:,} 个真实决策步。PPO 使用 250 个仿真槽与 40 步 rollout，对齐 50,000 步评估点。历史 PPO 使用多智能体离散动作，可作为独立参考。 [历史 PPO 结论](evaluations/historical-ppo-report.md)

## 训练进度和耗时

{runs}

### 验证集驾驶表现

{table}

目标距离进度使用初始与末帧直线目标距离的相对缩减比例，限制在 [0,1]，到达记为 1。DNF 沿用 PufferDrive 的无碰撞、无驶出道路且未到达定义。批量延迟包含决策计算和从 GPU 返回动作的墙钟时间，摊销延迟除以批内场景数。

训练日志记录批量动作返回的墙钟时间，它也包含等待先前 GPU 更新结束的时间。规划延迟比较使用验证集推理和单场景视频运行的延迟记录。

### 曲线和视频

"""
    for name, label in (("tdmpc2-training.png", "训练奖励和损失"), ("matched-sample-efficiency.png", "匹配协议样本效率")):
        if (output / "figures" / name).is_file():
            report += f"- [{label}](figures/{name})\n"
    for video in sorted((output / "videos").glob("*.mp4")):
        report += f"- [{video.stem} 驾驶视频](videos/{video.name})\n"
    for latency_file in sorted((output / "evaluations").glob("*-single-scenario-latency.json")):
        latency = json.loads(latency_file.read_text())
        report += (f"- {latency_file.stem.split('-single-')[0]} 在单场景中的单次规划平均耗时 "
                   f"{latency['single_scenario_mean_ms']:.2f} ms，P95 为 {latency['single_scenario_p95_ms']:.2f} ms。 "
                   f"[原始统计](evaluations/{latency_file.name})\n")
    replay = sorted((output / "evaluations").glob("*-official-human-replay.json"))
    if replay:
        report += "\n### 官方 Human Replay 补充评估\n\n"
        report += "官方评估使用日志背景交通、固定验证场景与原生到达重生规则。\n\n"
        for path in replay:
            result = json.loads(path.read_text())
            metrics = result["metrics"]
            report += (f"- Seed {result['seed']} 在 {len(result['maps'])} 个场景的综合成功率为 {metrics['score']:.2%}，"
                       f"碰撞率为 {metrics['collision_rate']:.2%}。 [原始统计](evaluations/{path.name})\n")
    (output / "TD_MPC2_PUFFERDRIVE_REPORT.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
