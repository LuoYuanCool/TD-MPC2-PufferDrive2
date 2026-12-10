"""Draw figures from recorded C_v2 and C_v3-A logs and first-life evaluations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "C_v2_pid_curriculum"
COLORS = {"C_v2": "#b4592a", "C_v3-A": "#136b7a"}
MILESTONES = (50000, 100000, 150000, 200000)


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def metric(ax, x, rows, key, label, color, factor=1, **kwargs):
    values = [row.get(key) for row in rows]
    y = np.array([np.nan if value is None else float(value) * factor for value in values])
    if np.isfinite(y).any():
        ax.plot(x, y, color=color, label=label, **kwargs)


def finish(fig, axes, path, xlabel):
    for ax in axes.flat:
        ax.set_xlabel(xlabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, fontsize=8, loc="best", frameon=False)
    fig.tight_layout(pad=1.7)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot():
    dest = ROOT / "figures"
    dest.mkdir(exist_ok=True)
    histories = {group: [r for r in records(path / "logs/training.jsonl") if r.get("phase") == "train"]
                 for group, path in (("C_v2", OLD), ("C_v3-A", ROOT))}
    row3 = histories["C_v3-A"]
    x3 = [r["gradient_updates"] / 1000 for r in row3]
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.8))
    ax[0, 0].set_title("Reward Q entering Actor normalization")
    p05 = [r["reward_q_p05"] for r in row3]
    p95 = [r["reward_q_p95"] for r in row3]
    ax[0, 0].fill_between(x3, p05, p95, color=COLORS["C_v3-A"], alpha=0.2, label="P05 to P95")
    metric(ax[0, 0], x3, row3, "reward_q_p50", "Median", COLORS["C_v3-A"])
    metric(ax[0, 0], x3, row3, "reward_q_mean", "Mean", "#623b83", linestyle="--")
    ax[0, 1].set_title("RunningScale and sampled Q width")
    metric(ax[0, 1], x3, row3, "reward_q_p95_minus_p05", "C_v3-A batch P95–P05", "#623b83", linestyle=":")
    for group, rows in histories.items():
        x = [r["gradient_updates"] / 1000 for r in rows]
        for a, key in [(ax[0, 1], "pi_scale"), (ax[1, 0], "pi_entropy"), (ax[1, 1], "pi_loss")]:
            metric(a, x, rows, key, group, COLORS[group], linewidth=1.3)
    ax[1, 0].set_title("Policy entropy (logged)")
    ax[1, 1].set_title("Actor loss")
    finish(fig, ax, dest / "reward_q_scale_entropy.png", "Gradient updates (thousands)")

    fig, ax = plt.subplots(3, 2, figsize=(11.6, 9.3))
    titles = ["PID multiplier", "Cost estimate and scheduled budget", "Reward gradient norm",
              "Raw and weighted Cost gradient norms", "Weighted Cost / Reward gradient norm", "Reward–Cost gradient cosine"]
    for a, title in zip(ax.flat, titles):
        a.set_title(title)
    for group, rows in histories.items():
        x = [r["gradient_updates"] / 1000 for r in rows]
        color = COLORS[group]
        grad = [r.get("grad_diag") or {} for r in rows]
        metric(ax[0, 0], x, rows, "lam_k", group, color)
        metric(ax[0, 1], x, rows, "ema_cost", group + " EMA", color)
        metric(ax[0, 1], x, rows, "d_t", group + " budget", color, linestyle="--")
        metric(ax[1, 0], x, grad, "g_R", group, color)
        metric(ax[1, 1], x, grad, "g_C_raw", group + " raw", color, linestyle="--")
        metric(ax[1, 1], x, grad, "g_C_weighted", group + " weighted", color)
        metric(ax[2, 0], x, grad, "grad_ratio_rho_g", group, color)
        metric(ax[2, 1], x, grad, "cos_gR_gC", group, color)
    ax[2, 1].axhline(0, color="0.45", linewidth=0.6)
    finish(fig, ax, dest / "pid_cost_reward_gradients.png", "Gradient updates (thousands)")

    first = {}
    for group in COLORS:
        prefix = "C_v2" if group == "C_v2" else "C_v3"
        rows = []
        for step in MILESTONES:
            relative = Path("evaluations") / f"{prefix}_{step}" / "homo_actor.json"
            path = ROOT / relative
            if group == "C_v2" and not path.exists():
                path = OLD / relative
            rows.append(json.loads(path.read_text()))
        first[group] = rows
    x = np.array(MILESTONES) / 1000
    fig, ax = plt.subplots(3, 2, figsize=(10.6, 9.3))
    panels = [("Safe arrivals (%)", "safe_success_rate", 100), ("Arrivals (%)", "reached_rate", 100),
              ("Collisions (%)", "collision_rate", 100), ("Off-road (%)", "offroad_rate", 100),
              ("Timeout (%)", "timeout_rate", 100), ("Route completion (%)", "route_completion", 100)]
    for a, (title, field, factor) in zip(ax.flat, panels):
        a.set_title(title)
        for group, runs in first.items():
            metric(a, x, [r["all_agents"] for r in runs], field, group, COLORS[group], factor, marker="o")
    finish(fig, ax, dest / "shared_actor_driving.png", "Training world steps (thousands)")

    fig, ax = plt.subplots(3, 2, figsize=(11.3, 9.3))
    panels = [("Completion after entering 3 m (%)", "near_goal_completion_rate", "near", 100),
              ("Timeouts ending at 2–3 m (vehicles)", "n_timeout_2_3m", "near", 1),
              ("Average speed at 2–3 m (m/s)", "mean_speed_2_3m", "near", 1),
              ("Average first-life speed (m/s)", "average_speed", "all", 1),
              ("Collision events per km", "collisions_per_km", "all", 1),
              ("Off-road events per km", "offroads_per_km", "all", 1)]
    for a, (title, field, scope, factor) in zip(ax.flat, panels):
        a.set_title(title)
        for group, runs in first.items():
            rows = [r["all_agents"] if scope == "all" else r.get("first_life_behavior", {}).get("outside", {}) for r in runs]
            metric(a, x, rows, field, group, COLORS[group], factor, marker="o")
    finish(fig, ax, dest / "near_goal_safety_speed.png", "Training world steps (thousands)")
    return sorted(str(f.relative_to(ROOT)) for f in dest.glob("*.png"))


if __name__ == "__main__":
    plot()
