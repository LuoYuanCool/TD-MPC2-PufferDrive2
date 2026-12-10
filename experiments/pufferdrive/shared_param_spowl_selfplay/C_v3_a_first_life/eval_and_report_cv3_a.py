"""Finish outstanding C_v3-A milestone/track evaluations and publish the measured comparison."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from paired_cv3 import paired
from plot_cv3_a import plot
from report_driving import driving_section
from report_learning import learning_section

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
OLD = PARENT / "C_v2_pid_curriculum"
STEPS = (50000, 100000, 150000, 200000)
TRACKS = ("homo_actor", "target_spowl_bg_same_actor", "target_spowl_bg_ppo",
          "target_actor_bg_ppo", "target_spowl_bg_10m_actor")
OLD_FINAL = {"A 10M": "A_10M", "B 200K": "B_200000", "C_v1 200K": "C_v1_200000", "C_v2 200K": "C_v2_200000"}
RATE_NAMES = {"safe_success_rate": "全车无事故到达", "dnf_rate": "全车 DNF",
              "near_goal_completion_rate": "圈外进入 3 m 后到达", "collisions_per_km": "碰撞事件/km",
              "offroads_per_km": "出界事件/km"}

def read(path):
    return json.loads(path.read_text())

def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]

def evfile(group, step, mode):
    return ROOT / "evaluations" / f"C_v{group}_{step}" / f"{mode}.json"

def finish_evaluations():
    if not (ROOT / "logs/complete.json").is_file():
        raise RuntimeError("Formal C_v3-A training has not finished")
    tasks = [(2, k, "homo_actor") for k in (100000, 200000)]
    tasks.extend((3, k, "homo_actor") for k in STEPS)
    tasks.extend((3, STEPS[-1], mode) for mode in TRACKS[1:])
    for group, step, mode in tasks:
        if not evfile(group, step, mode).exists():
            subprocess.run([sys.executable, "-u", str(ROOT / "evaluate_cv3.py"), "--group",
                            f"cv{group}", "--step", str(step), "--track", mode], check=True)

def brief(raw):
    keys = ("all_agents", "target_all", "target_outside", "planning", "evaluation_seed",
            "numeric_failures", "cost_limit", "checkpoint", "elapsed_seconds")
    return {k: raw[k] for k in keys if k in raw}

def paired_table(result):
    rows = ["## 同场景配对差", "",
            "差值取 C_v3-A 减同期 C_v2。按场景配对重采样 20,000 次，每次保留该场景所有车辆，并按各策略实际入圈数和行驶里程重新计算分母。区间描述固定场景上的差异，本次训练使用 Seed 1。", "",
            "| 指标 | 100K 差值 [95% 区间] | 200K 差值 [95% 区间] |", "|---|---:|---:|"]
    for k, label in RATE_NAMES.items():
        values = []
        for step in (100000, 200000):
            m = result["milestones"][str(step)]["metrics"][k]
            lo, hi = m["ci95"]
            values.append(f"{m['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        unit = "（百分点）" if "km" not in k else ""
        rows.append(f"| {label}{unit} | {' | '.join(values)} |")
    return "\n".join(rows)

def write_result(path, contents):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(contents)
    tmp.replace(path)

def report():
    complete = read(ROOT / "logs/complete.json")
    if (complete["warmup_world_steps"], complete["train_world_steps"], complete["gradient_updates"]) != (10000, 200000, 200000):
        raise ValueError("Formal training budget incomplete")
    cfg = read(ROOT / "configs/resolved.json")
    warm = read(ROOT / "configs/warmup_c_emp.json")
    smoke = read(ROOT / "smoke/logs/complete.json")
    logs = records(ROOT / "logs/training.jsonl")
    cv2rows = records(OLD / "logs/training.jsonl")
    episode_log = records(ROOT / "logs/episodes.jsonl")
    maps = len({r["map_id"] for r in episode_log})
    old = read(OLD / "REPORT_CV2.json")
    curve, behaviors, tracks = {}, {}, {}
    for name, key in OLD_FINAL.items():
        tracks[name] = {track: brief(old["evaluations"][key][track]) for track in TRACKS}
        if name != "C_v2 200K":
            curve[name] = tracks[name]["homo_actor"]["all_agents"]
    for k in STEPS:
        label = f"C_v2@{k//1000}K"
        raw = (read(evfile(2, k, "homo_actor")) if k in (100000, 200000)
               else old["cv2_milestones"][label]["homo_actor"])
        curve[label] = raw["all_agents"]
        if "first_life_behavior" in raw:
            if not raw["cv2_scene_counts_identical"]:
                raise ValueError(f"C_v2 supplemental core results differ at {k}")
            behaviors[label] = raw["first_life_behavior"]
    for k in STEPS:
        label = f"C_v3-A@{k//1000}K"
        raw = read(evfile(3, k, "homo_actor"))
        behaviors[label] = raw["first_life_behavior"]
        curve[label] = raw["all_agents"]
    tracks["C_v3-A 200K"] = {mode: brief(read(evfile(3, 200000, mode))) for mode in TRACKS}
    for mode, s in tracks["C_v3-A 200K"].items():
        if (s["evaluation_seed"], s["all_agents"]["n_vehicles"], s["target_outside"]["scenarios"]) != (20261119, 1802, 224):
            raise ValueError(f"Final evaluation population mismatch: {mode}")
    comparison = paired()
    if comparison["pending"]:
        raise RuntimeError(f"Pairing incomplete: {comparison['pending']}")
    result = dict(training=complete, config=cfg, warmup=warm, smoke=smoke, maps_with_committed_target_episode=maps,
                  historical_c_emp=old["training_cv2"]["c_emp_stats"]["c_emp_adopted"],
                  training_nodes=[r for r in logs if r["gradient_updates"] in (1000,5000,10000,25000,*STEPS)],
                  all_agents_curve=curve, first_life_behavior=behaviors, final_tracks=tracks,
                  paired_scene_bootstrap=comparison, figures=plot())
    a = curve["A 10M"]
    old_end = curve["C_v2@200K"]
    new = curve["C_v3-A@200K"]
    mid = curve["C_v3-A@100K"]
    plan = tracks["C_v3-A 200K"]["target_spowl_bg_same_actor"]["target_outside"]["n_safe_success"]
    act = tracks["C_v3-A 200K"]["homo_actor"]["target_outside"]["n_safe_success"]
    # One assigned outside-start target per scene; compare the same vehicle under both deployment modes.
    states = []
    for mode in TRACKS[:2]:
        rows = read(evfile(3, 200000, mode))["scenarios"]
        states.append({(r["scenario_id"], r["target_track_id"]): int(r["safe_success"])
                       for r in rows if not r["starts_inside_goal_radius"]})
    actor_state, planner_state = states
    if len(actor_state) != 224 or actor_state.keys() != planner_state.keys():
        raise ValueError("Planner comparison requires matching outside-start targets")
    deltas = np.array([planner_state[k] - actor_state[k] for k in sorted(actor_state)])
    extra, lost = int((deltas > 0).sum()), int((deltas < 0).sum())
    rng = np.random.default_rng(20261119)
    # Resampling the three paired event counts is equivalent to drawing target scenes with replacement.
    draws = rng.multinomial(224, [lost/224, (224-lost-extra)/224, extra/224], size=20000)
    plan_ci = np.percentile(100 * (draws[:, 2] - draws[:, 0]) / 224, [2.5, 97.5])
    result["same_background_planner_minus_actor"] = dict(outside_targets=224, only_planner=extra,
        only_actor=lost, difference_pp=100*(plan-act)/224, paired_ci95_pp=plan_ci.tolist())
    dt = complete["train_only_seconds"] / 60
    invalid = {k:len(v["numeric_failures"]) for k,v in tracks["C_v3-A 200K"].items()}
    result["final_numeric_failures"] = invalid
    near = behaviors["C_v3-A@200K"]["outside"]
    dr = (new["safe_success_rate"] - old_end["safe_success_rate"]) * 100
    db = (new["safe_success_rate"] - a["safe_success_rate"]) * 100
    dm = (new["safe_success_rate"] - mid["safe_success_rate"]) * 100
    lower, upper = comparison["milestones"]["200000"]["metrics"]["safe_success_rate"]["ci95"]
    obs = ("高于同期 C_v2" if lower > 0 else "低于同期 C_v2" if upper < 0 else "与同期 C_v2 的差异区间跨过零")
    lines = ["# C_v3-A 全车共享策略自博弈", "",
             f"200K 的全车无事故到达为 **{new['n_safe_success']}/1,802（{new['safe_success_rate']:.2%}）**，{obs}。配对差 {dr:+.2f} 个百分点，95% 场景区间 [{lower:+.2f}, {upper:+.2f}]。相对热启动 A 的差为 {db:+.2f} 个百分点，C_v3-A 自身从 100K 到 200K 变化 {dm:+.2f} 个百分点。",
             f"圈外起步并曾进入 3 m 的车辆有 {near['n_entered_3m']} 辆，其中 {near['n_entered_3m_and_reached']} 辆到达。全车速度 {new['average_speed']:.2f} m/s，超时率 {new['timeout_rate']:.2%}。",
             f"正式热身 {complete['warmup_world_steps']:,} World Steps，随后 {complete['train_world_steps']:,} World Steps、{complete['gradient_updates']:,} 次梯度更新。一次向量步为 16 个 World Steps。训练过程耗时 {dt:.1f} 分钟（含热身、模型保存，扣除里程碑评估）；单卡、Seed 1。", "",
             "## 实现与评估口径", "",
             "场景内所有活动车辆始终执行同一随机 Actor。采集器按每条轨迹初始原生 Classic 观测第 7 个分量识别首生，在场景重置后重新开放收集。它保留首次到达动作、事件、奖励和重生前末状态，也保留首生碰撞、出界与超时。Encoder、世界模型、Actor、价值网络及 PID 共用首生 Replay。预训练 A 的权重和 RunningScale 提供起点，优化器与 Replay 重新建立。原环境继续执行重生，正式预算按首生热身数据重估。",
             "4 个里程碑的主指标使用 256 张固定场景内 1,802 辆车的首次生命周期。混合模式另列每场景指定目标车，以及其中圈外起步的 224 辆。部署中的 Safe MPPI 沿用历史评估配置；训练 PID 使用本轮实测动态预算。"]
    if any(invalid.values()):
        lines.append(f"各模式的数值异常记录数为 {invalid}；分母保留原车数，逐场景文件提供对应标记。")
    lines.extend([learning_section(complete, warm, logs, cv2rows, curve), driving_section(curve, behaviors, tracks, comparison),
                  paired_table(comparison), "## 下一步实验", ""])
    # Choose an intervention supported by an observed same-model contrast or by recorded coverage.
    if plan > act and db < 0:
        decision = "C：规划反哺自博弈"
        body = (f"保持同一 200K 模型、同组背景和目标车，Actor 与 Safe MPPI 在 224 个圈外目标上分别无事故到达 {act}、{plan} 辆，"
                f"仅规划成功 {extra} 个、仅 Actor 成功 {lost} 个，配对差 {100*(plan-act)/224:+.2f} 个百分点（95% CI [{plan_ci[0]:+.2f}, {plan_ci[1]:+.2f}]）。"
                f"全车 Actor 与 A 仍相差 {db:+.2f} 个百分点。应优先检验能否把这个部署差距转化为学习收益。"
                "在 train_cv3_a.py 的在线动作选择处，仅让预先指定比例的首生车辆定期执行已有 H=3 Safe MPPI，"
                "采集器继续记录真实执行动作。以本次纯 Actor 收集为对照，固定相同地图流、首生筛选、预算、更新数和奖励，"
                "按四个里程碑评估纯 Actor。主要比较无事故到达，同时复核 DNF、每公里事故及规划额外耗时。"
                "本轮验证的是规划部署表现；实际回流能否改善 Actor 需要这项对照。"
                " [TD-MPC2](https://arxiv.org/abs/2310.16828)")
    else:
        decision = "A：提高训练地图覆盖率"
        body = (f"首生目标轨迹日志覆盖 {maps} 张不同地图；单图可连续重复多个任务回合。"
                f"同组背景下换用目标车 Safe MPPI 的圈外无事故到达差为 {plan-act:+d}/224。"
                "下一轮先在 bridge/all_agents_env.py 的场景整体结束处单独替换地图选择器，"
                "对原有训练池采用固定种子打乱、无放回取图。对照组保留每 910 步切图。"
                "两组使用相同 A 权重、首生规则、PID 预算口径、训练步和更新数。记录独立地图数与每地图轨迹数，"
                "在同一验证集比较全车无事故到达、DNF、单位里程事故及末端转化，检验增加交通组合是否改善泛化。"
                " [大规模驾驶自博弈](https://proceedings.mlr.press/v267/cusumano-towner25a.html)")
    lines.extend([f"**{decision}。** {body}",
                  "本轮识别了首生筛选与预算重标定的联合效果。共享策略更新也会改变其他车辆的行为和 Replay 分布。后续如需估计两项改动各自的贡献，需要独立控制其中一项。此次沿用历史超时自举。 [多智能体经验回放](https://proceedings.mlr.press/v70/foerster17b.html) · [时间限制与自举](https://proceedings.mlr.press/v80/pardo18a.html)",
                  "## 图与模型", ""])
    for fig in result["figures"]:
        lines.append(f"![{Path(fig).stem}]({fig})")
    lines.append("最终模型 `checkpoints/final.pt`，续训状态 `checkpoints/resume.pt`。逐车与逐场景文件位于 `evaluations/`，观测量与计算口径保存在各模式 JSON 中。")
    result["recommended_next_direction"] = decision
    write_result(ROOT / "REPORT_CV3_A.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    write_result(ROOT / "REPORT_CV3_A.md", "\n\n".join(filter(None, lines)) + "\n")
    print(f"Completed C_v3-A evaluation/report: {ROOT / 'REPORT_CV3_A.md'}", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report-only", action="store_true", help="reuse all completed evaluations")
    args = p.parse_args()
    if not args.report_only:
        finish_evaluations()
    report()
