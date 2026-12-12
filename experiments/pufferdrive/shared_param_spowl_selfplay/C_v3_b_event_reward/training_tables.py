"""Tabulate the saved first-life runs and read-only validation Actor probes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = {"C_v3-A": ROOT.parent / "C_v3_a_first_life", "B1": ROOT / "B1_event_pid",
        "B2": ROOT / "B2_event_no_actor_cost"}
STEPS = (4000, 10000, 20000, 50000, 100000, 150000, 200000)
SCALARS = ("unique_maps_seen", "reward_loss", "value_loss", "cost_loss", "cost_value_loss",
           "reward_q_mean", "reward_q_p05", "reward_q_p50", "reward_q_p95", "reward_q_p95_minus_p05",
           "pi_scale", "pi_loss", "pi_entropy", "actual_cost", "predicted_cost", "cost_batch",
           "cvalue_target", "ema_cost", "d_t", "lam_k", "shadow_lam_k")
DRIFT = ("action_l2_vs_A10M", "policy_kl_vs_A10M", "actor_std_mean")


def read(path):
    with path.open() as f:
        return json.load(f)


def training_data():
    """Require every specified update and a fixed-observation probe for every new-arm milestone."""
    data = {}
    for arm, dest in ARMS.items():
        cfg = read(dest / "configs/resolved.json")
        done = read(dest / "logs/complete.json")
        raw = {}
        with (dest / "logs/training.jsonl").open() as f:
            for line in f:
                record = json.loads(line)
                k = record.get("gradient_updates")
                if k in STEPS:
                    if k in raw:
                        raise ValueError(f"Duplicate training record for {arm}/{k}")
                    raw[k] = record
        snapshots = []
        for k in STEPS:
            r = raw[k]
            node = dict(step=k, **{f: r.get(f) for f in SCALARS}, **r["grad_diag"])
            node.update({f: None for f in DRIFT})
            if arm != "C_v3-A":
                probe = read(dest / "evaluations" / str(k) / "actor_drift.json")
                node.update({f: probe[f] for f in DRIFT})
                totals = r["lifecycle"]["first_life_reward_totals"]
                node["completed_first_lives"] = totals["episodes"]
                node["ddr_v1_completed_first_life_mean"] = totals["ddr_v1_episode_return_mean"]
                node["ddr_v2_completed_first_life_mean"] = totals["ddr_v2_episode_return_mean"]
            snapshots.append(node)
        data[arm] = dict(snapshots=snapshots, seed=cfg["seed"], batch=cfg["batch_size"], horizon=cfg["horizon"],
                         num_envs=cfg["num_envs"], replay_capacity=cfg["replay_capacity"], lr=cfg["lr"],
                         enc_lr=cfg["warmstart"]["enc_lr"], gamma_cost=cfg["spowl_safety"]["cost_discount"],
                         warmstart=cfg["warmstart"], warmup_world_steps=done["warmup_world_steps"],
                         train_world_steps=done["train_world_steps"], gradient_updates=done["gradient_updates"],
                         total_transitions=done["total_agent_transitions"],
                         replay_transitions=done["lifecycle"]["replay_transitions"],
                         time_seconds=done["train_only_seconds"], c_emp=done["c_emp_stats"]["c_emp_first"],
                         d_start=done["c_emp_stats"]["d_start"], d_end=done["c_emp_stats"]["d_end"],
                         effective_final_lambda=done["final_metrics"]["lam_k"])
    return data


def _table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in
                     [headers, ["---"] + ["---:"] * (len(headers) - 1), *rows])


def fmt(x):
    return "—" if x is None else f"{x:.4g}"


def _snapshot_table(data, columns):
    rows = []
    for step in STEPS:
        for arm, block in data.items():
            node = next(n for n in block["snapshots"] if n["step"] == step)
            rows.append([arm, f"{step//1000}K", *[fmt(node.get(field)) for _, field in columns]])
    return _table(["组", "更新数", *[label for label, _ in columns]], rows)


def render_training(data):
    model = data["B1"]
    sections = ["## 训练设置与轨迹", (
        f"各组由同一 A 10M 模型和 RunningScale 热启动，重新建立优化器和 Replay。Seed {model['seed']}，"
        f"{model['num_envs']} 个训练环境，首生 Replay 容量 {model['replay_capacity']:,}，"
        f"batch {model['batch']}，H={model['horizon']}，学习率 {model['lr']:.1e}，"
        f"Encoder 学习率 {model['enc_lr']:.1e}，Cost 折扣 {model['gamma_cost']}。"
        "B1、B2 在完整首生轨迹上重标 DDR 事故回报，安全成本按原生事故帧记录。"
        "B1 沿用 C_v3-A 的 PID Actor 更新，B2 以奖励和熵更新 Actor，继续训练两个安全价值模块。"
        "以下训练耗时包括热身和存档，各里程碑的独立评估从计时中扣除。")]
    rows = []
    for name, d in data.items():
        rows.append([name, f"{d['warmup_world_steps']:,}", f"{d['train_world_steps']:,}",
                     f"{d['gradient_updates']:,}", f"{d['total_transitions']:,}", f"{d['replay_transitions']:,}",
                     fmt(d["d_start"]), fmt(d["d_end"]), f"{d['time_seconds']/60:.1f}"])
    sections.extend([_table(["组", "热身世界步", "正式世界步", "梯度更新", "全车转移（含热身）",
                             "累计入池首生转移", "初始预算", "最终预算", "训练分钟"], rows),
                     "### 价值学习与 Actor 更新",
                     "每个数取相应更新的实际训练 batch。Q 分位数取 RunningScale 更新前同一组 Actor 查询的 qs[0]。"])
    sections.append(_snapshot_table(data, [
        ("Reward Loss", "reward_loss"), ("Reward Q Loss", "value_loss"), ("Cost Head Loss", "cost_loss"),
        ("CostValue Loss", "cost_value_loss"), ("Q 均值", "reward_q_mean"), ("P05", "reward_q_p05"),
        ("P50", "reward_q_p50"), ("P95", "reward_q_p95"), ("pi_scale", "pi_scale"),
        ("Actor Loss", "pi_loss"), ("策略熵", "pi_entropy")]))
    sections.append("### 安全梯度与预算")
    sections.append("Cost 实际值和预测值对应单步事故帧。CostValue 是 Actor 动作的长期 Cost 预测，"
                    "EMA 与预算属于策略分布的期望量。B2 的影子 PID 独立记录，实际乘子始终为零。")
    sections.append(_snapshot_table(data, [
        ("实际 Cost", "actual_cost"), ("预测 Cost", "predicted_cost"), ("CostValue", "cost_batch"),
        ("EMA", "ema_cost"), ("预算", "d_t"), ("实际 λ", "lam_k"), ("影子 λ", "shadow_lam_k"),
        ("奖励梯度范数", "g_R"), ("原始 Cost 梯度范数", "g_C_raw"),
        ("加权 Cost 梯度范数", "g_C_weighted"), ("加权比", "grad_ratio_rho_g"), ("余弦", "cos_gR_gC")]))
    sections.append("### 地图覆盖、策略偏移及训练回报")
    sections.append("地图数统计训练中实际打开的不同地图。动作 L2、KL 和标准差使用固定 256 个验证场景中 "
                    "1,802 辆车的相同首帧观测，KL 方向为当前策略相对于 A 10M，标准差为 tanh 前两维的均值。"
                    "V1/V2 是截至节点所有已提交首生训练回合的平均回报，包含热身。"
                    "C_v3-A 未记录同协议策略偏移、完整地图覆盖与双口径训练回报，对应格标为“—”。")
    sections.append(_snapshot_table(data, [
        ("累计地图", "unique_maps_seen"), ("动作 L2", "action_l2_vs_A10M"), ("KL", "policy_kl_vs_A10M"),
        ("Actor std", "actor_std_mean"), ("累计首生回合", "completed_first_lives"),
        ("DDR-v1 回报", "ddr_v1_completed_first_life_mean"), ("DDR-v2 回报", "ddr_v2_completed_first_life_mean")]))
    return "\n\n".join(sections)
