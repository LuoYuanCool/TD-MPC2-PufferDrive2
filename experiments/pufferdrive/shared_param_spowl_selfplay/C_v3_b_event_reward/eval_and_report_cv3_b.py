"""Aggregate completed runs. Interpretations in research_findings.md are written from the measured results."""
import json
from pathlib import Path

from paired_cv3_b import paired, compare_files
from training_tables import training_data, render_training
from driving_tables import driving_data, render_driving
from plot_cv3_b import plot

ROOT = Path(__file__).resolve().parent
ARMS = {"B1": "B1_event_pid", "B2": "B2_event_no_actor_cost"}
SELECTED = {
    "safe_success_rate": "无事故到达 pp", "dnf_rate": "DNF pp",
    "route_completion": "路线完成度 pp", "collisions_per_km": "碰撞次/km",
    "offroads_per_km": "出界次/km", "near_goal_completion_rate": "进入3m后完成 pp",
}


def read(path):
    return json.loads(path.read_text())


def publish(path, body):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(body)
    temp.replace(path)


def metric_interval(metric):
    lo, hi = metric["ci95"]
    return f"{metric['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def paired_markdown(comparisons):
    rows = ["## 配对比较", "",
            "每次以同一批场景同时抽两组数据，保留场景内全部相关车辆。共 20,000 次，报告差值及百分位 95% 区间。"
            "路线完成度和比例用百分点，每公里事件按每次重采样的实际里程重新计算。近终点转化率使用各策略实际进入 3 m 的圈外车辆。"
            "规划对照重点列出指定的 224 辆圈外目标车，JSON 另含全车与全部目标车。训练 Seed 为 1。", ""]
    for title, labels, cohort in [
        ("事件奖励与 Actor 安全约束（全车）", [k for k in comparisons if "_minus_A_" in k or "B2_minus_B1_" in k],
         "all_agents"),
        ("规划对照（目标外起步）", [k for k in comparisons if "_200000" in k and any(t in k for t in
          ("Reward_minus_Actor","Safe_minus_Reward","Safe_minus_Actor"))], "target_outside"),
    ]:
        rows.extend(["### " + title, "", "| 对照 | " + " | ".join(SELECTED.values()) + " |",
                     "|" + "---|" * (len(SELECTED) + 1)])
        for name in labels:
            metrics = comparisons[name][cohort]["metrics"]
            rows.append("| " + name + " | " + " | ".join(metric_interval(metrics[k]) for k in SELECTED) + " |")
        rows.append("")
    return "\n".join(rows)


def build():
    training, driving = training_data(), driving_data()
    pairs = paired()
    if pairs["pending"]:
        raise RuntimeError(f"Incomplete comparisons: {pairs['pending']}")
    base_csv = ROOT / "reference_evaluations/A10M/homo_actor_all_vehicles.csv"
    early = {}
    arm_info = {}
    for label, dirname in ARMS.items():
        arm = ROOT / dirname
        done = read(arm / "logs/complete.json")
        if (done["gradient_updates"], done["train_world_steps"], done["warmup_world_steps"]) != (200000,200000,10000):
            raise RuntimeError(f"Unexpected training budget for {label}")
        if not (arm / "checkpoints/final.pt").is_file() or not (arm / "checkpoints/resume.pt").is_file():
            raise FileNotFoundError(f"Final or resume checkpoint missing in {arm}")
        early[label] = {str(k): compare_files(arm/"evaluations"/str(k)/"homo_actor_all_vehicles.csv",base_csv,"all_agents")
                        for k in (4000, 10000, 20000)}
        arm_info[label] = dict(warmup=read(arm/"configs/warmup_c_emp.json"), config=read(arm/"configs/resolved.json"),
                               completion=done, smoke=read(arm/"smoke/logs/complete.json"))
    figures = plot()
    if not figures or not all((ROOT / f).stat().st_size for f in figures):
        raise RuntimeError("No complete comparison plots")
    summary = dict(training=training, driving=driving, arm_details=arm_info, paired=pairs,
                   early_vs_initial=early, figures=figures, event_checks=read(ROOT/"checks/event_reward.json"),
                   reference_probe=read(ROOT/"checks/actor_drift_A10M.json"))
    narrative = ROOT / "research_findings.md"
    if narrative.is_file():
        summary["research_findings"] = narrative.read_text()
    publish(ROOT/"REPORT_CV3_B.json", json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    if not narrative.is_file():
        print("All measurements and figures are ready for scientific interpretation.",flush=True)
        return
    sections = ["# C_v3-B 事件级奖励与 Actor 安全约束",
                narrative.read_text().strip(), "## 训练与计量口径",
                "两组从同一 A 10M 模型和 RunningScale 出发，分别新建优化器和 Replay。每组由 16 个场景执行 10K 热身与 200K 正式 World Steps，正式更新 200K 次。全车训练执行共享随机 Actor，只有首次生命周期可采样。碰撞和出界权重由原 DDR 配置读取，均为 0.5。第 0 行保留 NaN；实际动作行只回补与上一帧同类型的重复事故扣分，事件切换重新计罚。原始事件、逐帧 Cost、原生奖励与边界标签保持历史定义。",
                "B1 延用 EMA PID，B2 每步仅以奖励损失更新 Actor，安全网络及其目标网络继续训练。B2 报告的 shadow λ 只用于观察。训练 PID 期望折扣成本、评估 Episode Cost 和每公里独立事故是三个不同量。固定观测探针使用相同的 1,802 辆首生车辆重置帧，KL 方向为当前策略相对 A 10M。探针仅用于解释训练中的策略变化。",
                render_driving(driving), paired_markdown(pairs["contrasts"]), render_training(training),
                "## 曲线","\n\n".join(f"![{Path(f).stem}]({f})" for f in figures),
                "完整训练状态保存在各组的 `checkpoints/resume.pt`，最终权重为 `checkpoints/final.pt`。逐车与逐场景数据按组、步数、部署模式保存在 `evaluations/`。"]
    publish(ROOT/"REPORT_CV3_B.md", "\n\n".join(sections)+"\n")
    print("Published REPORT_CV3_B.md and REPORT_CV3_B.json",flush=True)


if __name__ == "__main__":
    build()
