"""Generate the report and figure from the frozen-checkpoint diagnostic results."""

import ast
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
MODELS = ("online", "expert")
NAMES = ("纯在线", "专家初始化")


def figure(data):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    for i, (m, color) in enumerate(zip(MODELS, ("#176B80", "#B9602D"))):
        w, c = data[m]["world"], data[m]["counterfactual"]
        x = [1, 2, 3]
        axes[0].plot(
            x,
            [w[str(k)]["all"]["latent_nrmse"] for k in x],
            "-o",
            color=color,
            label=("Online 10M", "Expert init 7.625M")[i],
        )
        axes[0].plot(x, [w[str(k)]["all"]["persistence_nrmse"] for k in x], "--", color=color)
        for j, key in enumerate(("q_vs_G", "plan_score_vs_measured_G", "true_h_real_boot_vs_measured_G")):
            stat = c["rank"][key]["state_spearman"]
            y, (lo, hi) = stat["mean"], stat["mean_ci95"]
            axes[1].errorbar(
                j - 0.08 + 0.16 * i, y, yerr=[[y - lo], [hi - y]], fmt="o", capsize=3, color=color
            )
        for j, key in enumerate(("H_error", "latent_boot_error", "terminal_critic_error")):
            axes[2].bar(j - 0.18 + 0.36 * i, c["credit"]["all"][key]["mae"], width=0.35, color=color)
    axes[0].set(
        xticks=[1, 2, 3],
        xlabel="Open-loop horizon (steps)",
        ylabel="Latent normalized RMSE",
        title="Dynamics and persistence",
    )
    axes[0].plot([], [], "k--", label="Persistence")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].axhline(0, color=".6", linewidth=0.9)
    axes[1].set(
        xticks=[0, 1, 2],
        xticklabels=["Direct Q", "MPPI score", "Native H\n+ real-state Q"],
        ylabel="Mean within-state Spearman",
        title="Candidate action ranking",
    )
    axes[2].set(
        xticks=[0, 1, 2],
        xticklabels=["H-step\nreward", "Latent /\ntermination", "Real-state\nterminal Q"],
        ylabel="Mean absolute error (return units)",
        title="Planning score error",
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "diagnostic-summary.png", dpi=180)
    plt.close(fig)


def f(x, digits=3):
    return "—" if x is None else f"{x:.{digits}f}"


def pct(x, denominator=1):
    return f"{100 * x / denominator:.1f}%" if denominator else "—"


def ci(stat):
    lo, hi = stat["mean_ci95"]
    return f"{stat['mean']:.3f} [{lo:.3f}, {hi:.3f}]"


def report(d):
    records = [d[m] for m in MODELS]
    a, b = records
    cc = [v["counterfactual"] for v in records]
    c, e = cc
    qs = [z["rank"]["q_vs_G"] for z in cc]
    parts = []

    def p(s):
        parts.extend((s, ""))

    def table(headers, rows):
        parts.append("| " + " | ".join(headers) + " |")
        parts.append("| " + " | ".join(["---"] * len(headers)) + " |")
        parts.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        parts.append("")

    def both(values):
        return " / ".join(values)

    def get(z, key):
        for k in key.split("."):
            z = z[k]
        return z

    def pair(key, digits=3):
        return both(f(get(z, key), digits) for z in cc)

    def values(key, fmt=f):
        return [fmt(get(z, key)) for z in cc]

    table(
        ["问题", "实测结论", "核心证据", "是否为主要瓶颈"],
        [
            [
                "世界模型预测不准确",
                "连续预测误差累积，危险和到达奖励预测偏弱",
                "纯在线 1/2/3 步相对持久性基线的 RMSE 比为 "
                + both(f(a["world"][str(h)]["all"]["rmse_ratio"], 2) for h in (1, 2, 3))
                + "，两组各 45 次到达均未预测出正奖励",
                "是，第二",
            ],
            [
                "Critic 价值判断错误",
                "在同一真实状态上很难区分较优动作",
                "状态内平均 Spearman 为 "
                + pair("rank.q_vs_G.state_spearman.mean")
                + "，真实末状态的终端价值误差 MAE 为 "
                + pair("credit.all.terminal_critic_error.mae"),
                "是，第一",
            ],
            [
                "MPPI 规划错误",
                "精英随机选择会损失回报，候选评分也会错排",
                f"纯在线 MPPI 差于最优超过 0.05 的 {c['classes']['mppi_poor']} 个状态中，{c['classes']['mppi_poor_and_better_in_sample_radius_01']} 个已采到较优首动作邻域",
                "有额外损失，搜索实现作为首因的证据不足",
            ],
            [
                "折扣因子与任务不匹配",
                "远期到达奖励被明显衰减",
                "γ=0.95，60 步权重为 0.046，89 步为 0.010，H=3 后的终端 Q 系数为 0.857",
                "可能放大问题，训练因果待验证",
            ],
            [
                "Replay 数据分布不合理",
                "长距离无事故到达终点很少进入训练窗口",
                "每批 256 个窗口期望命中 "
                + both(f(256 * v["replay"]["window_clean_goal_from_15m_probability"]) for v in records)
                + " 个，专家样本已全部被覆盖",
                "已证实暴露不足，是优先验证的上游因素",
            ],
            [
                "PufferDrive 观测适配问题",
                "按实体顺序填充 31 个邻车槽，部分关键帧会漏近车",
                "碰撞临近帧中，10 m 内至少一辆车未入观测的帧为 47/449 和 25/487",
                "局部缺陷，未证明是整体主因",
            ],
        ],
    )
    p("# TD-MPC2 在 PufferDrive 2.0 上的故障定位")
    p(
        "全文成对数字依次为纯在线 10,000,000 步和专家初始化 7,624,832 步。两组均为 H=3，训练 Seed 1。原生观测 1,121 维、潜状态 512 维、动作 2 维、Q 头数 5。MPPI 每决策迭代 6 轮，每轮 512 条轨迹包含 24 条策略先验轨迹，保留 64 条精英。本轮在 RTX PRO 6000 Blackwell 上只运行冻结权重的推理及原生仿真。"
    )
    p("## 四个判断")
    p(
        "**1. 第一原因是 Critic 的动作估值缺乏分辨力，第二原因是世界模型低估危险和到达信号。** 纯在线的规划误差分解中，真实末状态 Q 的 MAE 为 "
        + f(c["credit"]["all"]["terminal_critic_error"]["mae"])
        + "，预测末状态和终止门控对终端估值引入的 MAE 为 "
        + f(c["credit"]["all"]["latent_boot_error"]["mae"])
        + "，前三步奖励 MAE 为 "
        + f(c["credit"]["all"]["H_error"]["mae"])
        + "。将前三步和末状态都换为真实仿真，候选评分的状态内 Spearman 仅为 "
        + f(c["rank"]["true_h_real_boot_vs_measured_G"]["state_spearman"]["mean"])
        + "。排序反映现有权重在这些决策上的故障证据，训练机制的因果效应还需对照实验。"
    )
    p(
        "**2. 证据更符合原版采样和时域配置迁移到稀疏奖励驾驶任务后，价值与奖励学习不充分。** 两组都漏掉了到达信号，批量移植中也能测到数值和观测差异。原版单环境 MPPI 的整场到达率同样偏低。现有实验不足以判定 TD-MPC2 算法本身不适用于驾驶。"
    )
    p(
        "**3. 只优先改 Replay 窗口采样。** 建议在 BatchedReplay.sample_updates 增加可关闭的成功终点采样比例，先试 8/256。每批 8 个窗口从起点距目标至少 15 m、无碰撞无出界、原生到达的在线回合抽取，让原生终点成为窗口最后一步，其余 248 个继续按现有逻辑采样。无合格回合时全部回退到原采样。当前是先均匀抽合格回合，再均匀抽其中的起点。增加正例暴露可以同时作用于原有奖励头、终止头和 Q，少数路线也可能被过采样。8/256 是下一轮待验证的设置。 [当前采样实现](../../../tdmpc2/trainer/pufferdrive.py#L171)"
    )
    p(
        "**4. 最小对照只改变该比例。** A=0，B=8/256，均为纯在线 10M，同初始化、同训练场景随机种子、H=3、γ=0.95、同原生奖励。可复用条件一致的现有 A 权重，与 B 在共同的评估随机流上配对复评。主指标为 256 场景中起点在目标外的无事故到达数，同时报告 ≥15 m 无事故到达、碰撞率和出界率及其按场景配对区间。用这 112 个冻结状态重测 Q 排序和到达奖励召回。驾驶指标也改善才能支持这一修改，跨训练种子的通用性需另外验证。"
    )
    p("## 冻结模型与真实轨迹")
    table(
        [
            "模型",
            "本轮原生步数",
            "到达 / 256",
            "目标外到达 / 其中无事故",
            "碰撞 / 出界场景",
            "超时",
            "平均原生回报",
        ],
        [
            [
                name,
                v["transitions"],
                v["goals"],
                f"{v['outside_goals']} / {v['clean_outside_goals']}",
                f"{v['collisions']} / {v['offroads']}",
                v["timeouts"],
                f(v["mean_return"]),
            ]
            for name, record in zip(NAMES, records)
            for v in [record["evaluation"]]
        ],
    )
    p(
        "两组读取相同的 256 个固定验证 ID。两组各有 32 次到达的起点已在目标半径内。碰撞、出界是途中事件，可与到达或超时重叠。历史纯在线终评为 46/256，本轮新采样为 45/256，MPPI 在评估模式仍抽取先验、候选、Q 头和最终精英。后续统计均使用本轮原生轨迹。 [环境终止条件](../../../tdmpc2/envs/pufferdrive_native.c#L206)"
    )
    p(
        "反事实测试包含 112 个不同场景各一个状态，其中 58 个来自纯在线轨迹，54 个来自专家组轨迹。分层包括 16 个目标外到达、4 个起点在目标内、32 个碰撞、28 个出界、32 个无事件超时。危险层覆盖首次事件前 0、1、2、5 步，干净超时分早、中、晚期。两模型均重放相同动作前缀，逐步核对原生观测逐元素相等、奖励和事件相等。分层样本用于识别故障，不能直接估计部署故障率。 [状态清单](raw/shared-states.json)"
    )
    p("## 世界模型对真实动作的预测")
    p(
        "目标由原 consistency loss 所用的当前 encoder 在无梯度模式下编码。每个起点只编码一次，连续输入实际动作，第 k 步奖励对应第 k 个真实转移，只保留同一回合内的有效窗口。每个模型独立用全部真实观测估计 512 维潜变量标准差，分母下限 0.01，分别有 3 / 5 维触及下限。持久性基线始终预测起点潜状态，与模型使用相同目标、窗口和尺度。 [目标编码](../../../tdmpc2/tdmpc2.py#L262)"
    )
    table(
        [
            "模型",
            "步数",
            "窗口数",
            "潜状态 NRMSE",
            "持久性 NRMSE",
            "模型/基线",
            "奖励 MAE",
            "奖励 RMSE",
            "奖励 Pearson",
        ],
        [
            [
                name,
                h,
                v["n"],
                *[
                    f(v[k])
                    for k in (
                        "latent_nrmse",
                        "persistence_nrmse",
                        "rmse_ratio",
                        "reward_mae",
                        "reward_rmse",
                        "reward_pearson",
                    )
                ],
            ]
            for name, record in zip(NAMES, records)
            for h in (1, 2, 3)
            for v in [record["world"][str(h)]["all"]]
        ],
    )
    p(
        "按回合结果和驾驶状态分组。每格为纯在线 / 专家初始化。临近状态指进入碰撞或出界事件的动作及其前两步，正常状态要求当前及前一步无事件且不在临近窗口。"
    )

    def ws(h, g, k, integer=False):
        return both(
            str(v["world"][str(h)][g][k]) if integer else f(v["world"][str(h)][g][k]) for v in records
        )

    table(
        ["分类", "一步样本数", "一步潜状态 NRMSE", "一步奖励 MAE", "三步潜状态 NRMSE", "三步奖励 MAE"],
        [
            [
                name,
                ws(1, g, "n", True),
                ws(1, g, "latent_nrmse"),
                ws(1, g, "reward_mae"),
                ws(3, g, "latent_nrmse"),
                ws(3, g, "reward_mae"),
            ]
            for name, g in (
                ("成功轨迹", "success"),
                ("有碰撞轨迹", "collision"),
                ("有出界轨迹", "offroad"),
                ("超时轨迹", "timeout"),
                ("无事件超时轨迹", "clean_timeout"),
                ("正常状态", "normal"),
                ("碰撞临近", "pre_collision"),
                ("出界临近", "pre_offroad"),
            )
        ],
    )
    p(
        "危险状态的绝对预测误差通常更大，误差比则依对照而变。例如纯在线模型在出界临近状态的三步潜状态 NRMSE 为 0.638，持久性为 0.692，这一子集中模型优于持久性。"
    )
    p(
        "真实到达奖励为 +1，两组一步平均预测为 −0.055 / −0.057，各 45 次均未预测为正，终止概率也均未越过原版 0.5 阈值。仅算起点在目标外的 13 次到达，平均预测为 −0.115 / −0.081。碰撞或出界帧的实际奖励均值为 −0.499 / −0.498，预测为 −0.165 / −0.186。全体奖励的相关性掩盖了关键事件上的误差。"
    )
    p(
        "固定同一真实状态只替换首动作，再对候选对比较动作引起的真实与预测潜状态差。相对「动作不影响潜状态」基线的 RMSE 比为 "
        + pair("action_effects.relative_error")
        + "，预测与真实动作效应的整体余弦为 "
        + pair("action_effects.cosine")
        + "。这项检验隔离了背景交通随时间演化造成的差异。"
    )
    p("## Critic 对驾驶动作的排序")
    p(
        "Classic 连续控制映射为 ±4 m/s² 和 ±1 rad。逐状态测试实际 MPPI 动作、Actor 均值、零加速度直行、按有符号速度制动至零（受动力学限幅）、左右各 0.5 rad、加速、最高分精英首动作及原版标量首动作。动作最大坐标差 ≤10⁻⁶ 时合并。原模型有 5 个在线 Q 头，规划终端随机取两头均值，同一状态的直接 Q 比较共享最终规划迭代实际抽到的头对。原始文件保留头索引、两个输出、均值及全部五头。 [Q 聚合](../../../tdmpc2/common/world_model.py#L188)"
    )
    p(
        f"两组分别有 {c['candidates']} / {e['candidates']} 个去重候选。强制首动作之后由当前 MPPI 驾驶至原生终止，同状态候选使用共同规划均值和后续随机数，做 3 个配对重复，再比较 γ=0.95 的平均实际回报。区间以场景为单位做 2,000 次 bootstrap。平局用平均秩，全部候选回报完全相同的状态单列，最优命中率接受并列最优的任一动作。"
    )
    table(
        ["实测项", "纯在线", "专家初始化"],
        [
            ["合并候选 Pearson", *values("rank.q_vs_G.pooled_pearson")],
            ["减去各状态均值后的 Pearson", *values("rank.q_vs_G.within_state_pearson")],
            ["状态内平均 Spearman [95% 区间]", *[ci(q["state_spearman"]) for q in qs]],
            [
                "完全平局状态，真实回报相等的动作对",
                *[f"{q['all_return_ties']}/112，{q['return_tied_pairs']}/{q['pairs']}" for q in qs],
            ],
            [
                "Q 命中真实最优，随机选的期望命中率",
                *[pct(q["top_hit"]["mean"]) + "，" + pct(q["chance_top_hit"]) for q in qs],
            ],
            ["Q 选择相对真实最优的平均回报差距", *values("rank.q_vs_G.chose_regret.mean")],
            ["Q 对实际回报的平均偏差（Q−G）", *values("rank.q_vs_G.bias")],
            [
                "两头平均绝对差，两头选同一最优动作",
                *[f(z["heads"]["pair_mae"]) + "，" + pct(z["heads"]["head_agreement"]) for z in cc],
            ],
            [
                "状态内 Q 极差中位数，实测回报极差中位数",
                *[
                    f(z["heads"]["median_q_in_state_span"]) + "，" + f(z["heads"]["median_g_in_state_span"])
                    for z in cc
                ],
            ],
            ["Q 极差小于 0.001 的状态数", *values("heads.flat_q", str)],
            ["不同续驾种子的状态内秩相关均值", *values("paired.repeat_rank_reliability.mean")],
            [
                "仅比较两模型共有的固定控制，状态内 Spearman",
                *values("fixed_control_rank.state_spearman.mean"),
            ],
        ],
    )
    p(
        "危险动作比较要求一端至少 2/3 次发生事件、另一端 0/3 次，且危险端平均真实回报至少低 0.05。到达比较要求到达端回报至少高 0.05。同一状态可贡献多对。"
    )

    def ev(z, k):
        v = z["pairwise_danger_goal"].get(k, dict(incorrect=0, pairs=0))
        return f"{v['incorrect']} / {v['pairs']}"

    table(
        ["Q 错排对数 / 符合条件的动作对", "纯在线", "专家初始化"],
        [
            [lab, *[ev(z, k) for z in cc]]
            for lab, k in (
                ("易碰撞动作排高", "collision"),
                ("易出界动作排高", "offroad"),
                ("任一类危险动作排高", "danger"),
                ("更易到达动作排低", "goal"),
            )
        ],
    )
    p(
        "为减小续驾噪声的影响，仅考察三个种子回报差同号且均值差超过 0.05 的动作对，Q 仍错排 "
        + both(
            f"{z['consistent_paired_effects'].get('inversions', 0)}/{z['consistent_paired_effects'].get('pairs', 0)}"
            for z in cc
        )
        + "。两头数值并非恒定，汇总 JSON 另存逐头偏置、分歧和各场景层的排名。"
    )
    p(
        "TD 更新用随机 Actor 先验与两目标 Q 的最小值，超时仍 bootstrap。为对齐训练口径，另用随机先验续驾，超时时以 16 个先验动作和全部 10 个两头组合估计目标末值。直接 Q 对该回报的状态内 Spearman 为 "
        + pair("rank.q_vs_prior_target_return.state_spearman.mean")
        + "。该辅助值依赖当前目标 Q，实际有限回报仍是主分析。 [TD 目标](../../../tdmpc2/tdmpc2.py#L242)"
    )
    p("## MPPI 的评分、筛选和真实后果")
    p(
        "诊断调用项目的批量规划函数，记录六轮各 512 条候选的首动作和原始得分、最终 64 条精英、Gumbel 实选索引、选中三步序列、终端先验随机量与 Q 头。锚点处用原函数 eager 执行读取中间张量，基线和后续闭环用项目的编译评估入口。替代动作与实选动作共享后两步、终端先验噪声和 Q 头。实选总分和终端 Q 直接取自最终原始评分。 [批量规划](../../../tdmpc2/trainer/pufferdrive.py#L42) · [轨迹评分](../../../tdmpc2/tdmpc2.py#L123)"
    )
    p(
        "对同一实选序列用小批量独立重算总分，绝对差中位数为 "
        + pair("score_rescore_median", 5)
        + "，最大差为 "
        + pair("score_rescore_max", 5)
        + "。表中实选动作使用当轮的原分，替代首动作使用受控重算分。"
    )
    p(
        "每条候选三步序列额外做 2 次原生分支。依次执行这三个动作，在实际末状态以共同噪声生成并执行终端 Actor 动作，随后由 MPPI 续驾至原生结束。三项有符号差逐行相加等于总评分偏差，下面分别报告各项 MAE。末状态一项包含潜状态错误与真实终止/超时门控的差异。"
    )
    table(
        ["误差或排序指标", "纯在线", "专家初始化"],
        [
            ["前三步预测与原生折扣奖励差 MAE", *values("credit.all.H_error.mae")],
            ["换为真实末状态和真实门控所产生的终端项差 MAE", *values("credit.all.latent_boot_error.mae")],
            ["真实末状态 Q 与实际续驾折扣回报差 MAE", *values("credit.all.terminal_critic_error.mae")],
            ["原始总分与该序列实测回报差 MAE", *values("credit.all.total_error.mae")],
            [
                "原规划分对该序列回报的状态内 Spearman",
                *values("rank.plan_score_vs_measured_G.state_spearman.mean"),
            ],
            [
                "替换为真实前三步和真实末状态 Q 后的 Spearman",
                *values("rank.true_h_real_boot_vs_measured_G.state_spearman.mean"),
            ],
            [
                "保留模型前三步、使用实测后续回报的 Spearman",
                *values("rank.pred_h_true_tail_vs_measured_G.state_spearman.mean"),
            ],
        ],
    )
    p(
        "为区分共同的价值偏置和真正影响排序的误差，再对各候选减去本状态均值。前三步奖励、末状态或门控、真实末状态 Critic 这三项的状态内平均绝对偏差，纯在线依次为 "
        + "、".join(
            f(c["paired"][k + "_within_state_mae"]["mean"])
            for k in ("H_error", "latent_boot_error", "terminal_critic_error")
        )
        + "，专家组为 "
        + "、".join(
            f(e["paired"][k + "_within_state_mae"]["mean"])
            for k in ("H_error", "latent_boot_error", "terminal_critic_error")
        )
        + "。这里的最优指有限候选、有限次数原生续驾中的实测最优。"
    )
    p(
        "以下均值取自同一组 112 个锚点。“最高分精英”一行仅替换其首动作，随后用共同后缀重估。该精英本身的完整序列与原分也已保存。实测 G 为强制首动作后由 MPPI 闭环续驾的回报。"
    )
    table(
        ["模型", "首动作", "预测三步奖励", "原始终端 Q", "规划总分", "实测 G", "至最优差距"],
        [
            [
                name,
                lab,
                *[
                    f(z["selection"][k][metric])
                    for metric in ("plan_h", "plan_q", "plan_score", "G", "regret")
                ],
            ]
            for name, z in zip(NAMES, cc)
            for k, lab in (
                ("mppi", "实选 MPPI"),
                ("actor", "Actor 均值"),
                ("best_elite", "最高分精英首动作"),
                ("original_scalar", "原版标量首动作"),
            )
        ],
    )
    table(
        ["差距阈值 0.05 的状态计数", "纯在线", "专家初始化"],
        [
            [lab, *[z["classes"].get(k, 0) for z in cc]]
            for k, lab in (
                ("informative_span_gt_05", "真实候选回报极差超过阈值"),
                ("mppi_poor", "实选 MPPI 差于最优超过阈值"),
                ("q_poor_and_mppi_poor", "其中直接 Q 与 MPPI 都选差"),
                ("q_near_and_mppi_poor", "其中直接 Q 近似最优，MPPI 仍选差"),
                ("mppi_poor_and_elite_best_improves_05", "差选择中改用最高分精英首动作能改善超过阈值"),
                ("mppi_poor_and_better_in_sample_radius_01", "差选择中曾采到较优首动作的 0.1 邻域"),
                ("mppi_poor_and_better_in_final_elite_radius_01", "差选择中最终精英也覆盖较优首动作邻域"),
            )
        ],
    )
    p(
        "邻域按二维归一化控制欧氏距离计算，邻近首动作仍可搭配不同后缀。Q、模型预测和最终精英随机选择都能影响同一个决策。"
    )
    examples = []
    for m in MODELS:
        with (HERE / "raw" / m / "state-rankings.csv").open() as fh:
            states = list(csv.DictReader(fh))
        with (HERE / "raw" / m / "candidate-results.csv").open() as fh:
            allrows = list(csv.DictReader(fh))
        for kind, cond in (
            ("Q 和 MPPI 均差", lambda r: float(r["q_regret"]) > 0.05),
            ("仅 MPPI 超出阈值", lambda r: float(r["q_regret"]) <= 0.05),
        ):
            sub = [r for r in states if float(r["mppi_regret"]) > 0.05 and cond(r)]
            if not sub:
                continue
            r = sorted(sub, key=lambda x: float(x["mppi_regret"]))[len(sub) // 2]
            for who, role in (("mppi", "实选"), ("actor", "Actor"), (r["actual_best"], "实测最优")):
                v = next(
                    v
                    for v in allrows
                    if v["state_id"] == r["state_id"] and who in ast.literal_eval(v["aliases"])
                )
                examples.append(
                    [
                        NAMES[MODELS.index(m)],
                        kind,
                        f"{r['map_id']} / {r['t']}",
                        role + " " + who,
                        *[f(float(v[k])) for k in ("q", "plan_h", "plan_q", "plan_score", "G")],
                    ]
                )
    p("从两类差选择各取一个 MPPI 损失位于该类中位的实例。地图 ID 和 t 可在原始分支文件定位该次完整仿真。")
    table(
        ["模型", "错误类型", "地图 / t", "候选", "直接 Q", "预测 H 段", "终端 Q", "规划分", "实测 G"],
        examples,
    )
    p("## 折扣、Replay、近车观测与移植")
    p(
        "**折扣与时域。** 90 步配合 discount_denom=5、discount_min=0.95 得到 γ=0.95。+1 到达奖励在 30、60、89 步后的现值为 0.215、0.046、0.010，H=3 约为 0.3 秒，此后 Q 的系数为 0.857（预测终止时归零）。本轮目标外成功回合的到达步数中位数为 "
        + both(f(v["evaluation"]["nontrivial_goal_median_steps"], 0) for v in records)
        + "。保持实际轨迹不变，仅将 γ 改为 0.99 重算，有 "
        + both(f"{z['gamma_95_to_99']['flips']}/{z['gamma_95_to_99']['pairs']}" for z in cc)
        + " 对候选发生偏好反转。H=3 的末端价值不可靠，三步潜状态误差也已经增长。更长规划时域或更高折扣是否改善训练，需分别干预后检验。 [折扣计算](../../../tdmpc2/tdmpc2.py#L57) · [默认设置](../../../tdmpc2/config.yaml#L26)"
    )
    replay = [v["replay"] for v in records]
    table(
        ["实际续训文件中的 Replay", "纯在线", "专家初始化"],
        [
            [
                "有效转移 / 有转移的回合",
                *[f"{v['transitions']:,} / {v['represented_episodes']:,}" for v in replay],
            ],
            *[
                [lab, *[f"{v[k]:,} ({pct(v[k], v[den])})" for v in replay]]
                for k, lab, den in (
                    ("goals", "成功回合", "represented_episodes"),
                    ("collision_episodes", "含碰撞回合", "represented_episodes"),
                    ("offroad_episodes", "含出界回合", "represented_episodes"),
                    ("timeouts", "超时回合", "represented_episodes"),
                    ("positive_transitions", "正奖励转移", "transitions"),
                    ("collision_transitions", "碰撞转移", "transitions"),
                    ("offroad_transitions", "出界转移", "transitions"),
                )
            ],
            ["可采样的 ≥15 m 无事故到达回合", *[v["eligible_clean_goals_from_15m"] for v in replay]],
            ["每批上述终点的期望数", *[f(256 * v["window_clean_goal_from_15m_probability"]) for v in replay]],
        ],
    )
    p(
        "统计直接读取两个 resume.pt 的环形存储、回合边界和已完成回合日志，碰撞和出界允许重叠。专家组初始为 8,483 条 WOMD 轨迹、686,839 个原生转移，在线 987,488 步时已全部离开容量 1,000,000 行的 Replay，目前为 0 条。两个 checkpoint 的训练步数不同，不能仅凭差异估计初始化的因果效果。"
    )
    p(
        "**近车观测。** 对每个动作前的原生快照，将有效 VEHICLE 的中心转到自车坐标，与实际邻车槽的位置在 1 cm 内匹配。10 m 内有车的帧中，至少漏一车的帧为 786/10,758 和 740/10,048。在碰撞临近且有近车的帧中为 47/434 和 25/470，把半径收紧到 5 m，为 21/172 和 8/220。源码按实体顺序取 50 m 内前 31 个参与者，碰撞检测遍历全部有效参与者。这能证明近车遗漏，不能逐例认定遗漏的车是碰撞对象。 [修复版邻车遍历](../../../tdmpc2/envs/pufferdrive_sdc.patch#L64)"
    )
    p(
        "**批量与原版。** 对每个模型取相同 32 个锚点，锁定热启动和所有高斯噪声、Q 头、Gumbel 随机量。训练的 high 精度下，16 路批量与原版单场景第一轮随机候选完全相同，精英集平均重合 "
        + both(pct(z["precision_parity"]["high"]["first_elite_overlap"]["mean"]) for z in cc)
        + "，最终动作最大坐标差的均值为 "
        + pair("precision_parity.high.selected_delta.mean")
        + "。仅将诊断计算切到最高 FP32 精度，对应差降为 "
        + pair("precision_parity.highest.selected_delta.mean")
        + "。训练精度下，B=1 批量与原版标量动作的最大差为 "
        + pair("precision_parity.high.batch1_delta.maximum", 6)
        + "。批量数值差异会被迭代筛选放大。"
    )
    table(
        ["完整 256 场景，原版标量 / 当前批量", "纯在线", "专家初始化"],
        [
            [lab, *[f(z["scalar_full"][k]["scalar"]) + " / " + f(z["scalar_full"][k]["batch"]) for z in cc]]
            for k, lab in (
                ("success", "到达率"),
                ("collision_rate", "碰撞率"),
                ("offroad_rate", "出界率"),
                ("route_completion", "路线完成度"),
                ("total_reward", "平均原生回报"),
            )
        ],
    )
    p(
        "整场标量评估逐场景设种子，批量评估采用原项目的分组随机流。此处按地图配对，整场随机数未逐步绑定。在 112 个锚点，以标量首动作替换批量首动作的实测回报差 [95% 区间] 为 "
        + both(ci(z["paired"]["scalar_minus_batch"]) for z in cc)
        + "。专家组在分层锚点上更换首动作的区间高于零，纯在线组的区间跨零。整场标量评估中，两组的到达率都没有提高。"
    )
    table(
        ["全部验证动作，归一化控制", "纯在线", "专家初始化"],
        [
            [
                lab,
                *[
                    both(pct(v["evaluation"][key][j]) for key in ("lower_99", "upper_99", "saturation_99"))
                    for v in records
                ],
            ]
            for j, lab in ((0, "加速度 ≤−0.99 / ≥0.99 / 任一端"), (1, "转向 ≤−0.99 / ≥0.99 / 任一端"))
        ],
    )
    p("![两个冻结模型的潜状态预测、状态内动作排序和规划误差分解](diagnostic-summary.png)")
    p(
        "**专家初始化对照。** 相同状态上的直接 Q 排序为 "
        + pair("rank.q_vs_G.state_spearman.mean")
        + "，规划总分的排序为 "
        + pair("rank.plan_score_vs_measured_G.state_spearman.mean")
        + "。两组均只有 13 次目标外到达，安全到达为 9 / 8，专家组平均回报较高，同时出界场景更多。专家初始化在当前保存点仍未消除共同的奖励漏判和终端估值误差。"
    )
    p("## 权重、复现与原始结果")
    p(
        "工作目录为 experiments/pufferdrive/diagnose_world_model_critic。服务器沿用原工程的 .venv 和 womd-sdc-replay-v2。纯在线权重为 migration_fixed/h3-10000000-steps/checkpoints/tdmpc2-seed-1/final.pt，专家组为 migration_fixed/h3-10000000-steps-expert-init/checkpoints/tdmpc2-seed-1/step-07624832.pt，两者均相对于 experiments/pufferdrive。训练权重和训练日志保持原样。"
    )
    p("""~~~bash
cd /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnose_world_model_critic
source ../../../.venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python collect.py online expert
python world_replay.py
python branches.py online expert
python continuation_control.py
python action_effects.py
python scalar_eval.py
python numerical_parity.py
python paired_reproduction.py
python summarize.py
python report.py
~~~""")
    p(
        "逐候选 CSV 保留五头 Q、实选头对、动作、三步序列、奖励段、终端 Q、总分及真实回报。branches 分组 JSON 保留每个随机重复，state-rankings CSV 列出地图、时刻和错误决策。raw 目录中的 world-h1/2/3 保存逐窗口误差和分组掩码，planner 保存六轮候选，counterfactual 保存各分支逐步的两维动作、原生奖励和事件码。含真实 WOMD 观测的 trajectories 文件留在服务器。每个模型各取 16 个状态重复运行闭环与固定序列，同输入逐步重现结果见 paired-reproduction.json。 [数值汇总](summary.json) · [纯在线逐候选](raw/online/candidate-results.csv) · [专家组逐候选](raw/expert/candidate-results.csv)"
    )
    return "\n".join(parts)


if __name__ == "__main__":
    data = json.loads((HERE / "summary.json").read_text())
    figure(data)
    (HERE / "REPORT.md").write_text(report(data))
