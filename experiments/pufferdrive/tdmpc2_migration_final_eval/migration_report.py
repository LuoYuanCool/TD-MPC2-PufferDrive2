"""Scientific figures and the Chinese report for the completed paired comparison."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from migration_inputs import LABELS, ROOT, RUNS, checkpoint

PLOT_MODELS = ("struct_mppi","p1","flat_mppi","p0")
COLORS = dict(struct_mppi="#146C6B",struct_actor="#68A995",p1="#A13F21",flat_mppi="#244C83",
              flat_actor="#7794BA",p0="#755496")
PLOT_KW = dict(dpi=170, bbox_inches="tight", facecolor="white")


def figures(final, curve):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.titleweight":"bold","grid.alpha":.22})
    fig, grid = plt.subplots(2,2,figsize=(10,6.7),layout="constrained")
    for ax, (key,title,scale) in zip(grid.flat,[
        ("outside_safe_success_rate","Safe arrival, starts outside (%)",100),
        ("goal_success_rate","Arrival, all scenarios (%)",100),
        ("ddr_episode_return","DDR-v1 episode return",1),
        ("native_episode_return","Native episode return",1),
    ]):
        for model in PLOT_MODELS:
            rows = [row for row in curve if row["model"]==model]
            ax.plot([r["target_training_steps"]/1e6 for r in rows],[scale*r[key] for r in rows],
                    color=COLORS[model],label=LABELS[model],linewidth=2,marker="o",markersize=4)
        ax.set_title(title,loc="left")
        ax.set_xlabel("Target-vehicle training steps (millions)")
        ax.set_xticks([0.5,1,2,5,8,10])
        ax.grid(axis="y")
    handles, legend = grid[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc="outside upper center",ncols=2,frameon=False)
    fig.savefig(ROOT/"figures/learning_curves.png",**PLOT_KW)
    plt.close(fig)

    labels = [r["label"] for r in final.values()]
    y = np.arange(len(labels))
    fig,ax = plt.subplots(figsize=(8.5,4.65),layout="constrained")
    for offset,(key, color, label) in zip((-.24,0,.24),[
        ("goal_success_rate","#8398AD","Arrival / 256"),
        ("outside_goal_success_rate","#41596D","Outside arrival / 224"),
        ("outside_safe_success_rate","#1E7C70","Outside safe arrival / 224"),
    ]):
        ax.barh(y+offset,[100*r[key] for r in final.values()],height=.21,color=color,label=label)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_xlabel("Scenarios (%)")
    ax.set_title("10M goal arrival",loc="left")
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.15),ncols=3,fontsize=8)
    ax.grid(axis="x")
    fig.savefig(ROOT/"figures/arrival_rates.png",**PLOT_KW)
    plt.close(fig)

    fig,(ax,bx) = plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    left = np.zeros(len(labels))
    for key,color,label in [
        ("clean_arrival","#2C7F72","Safe arrival"),("incident_arrival","#DABC59","Arrival with incident"),
        ("pure_timeout","#BBC6D2","Timeout without incident"),("incident_without_arrival","#AA4F3A","Incident without arrival"),
    ]:
        vals = [100*r[f"outside_{key}_rate"] for r in final.values()]
        ax.barh(y,vals,left=left,color=color,label=label)
        left+=vals
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set(title="Outcomes on 224 outside-goal scenes",xlabel="Scenarios (%)",xlim=(0,100))
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.16),ncols=2,fontsize=8)
    for key,offset,color,label in [("collision_rate",-.15,"#B85445","Collision"),("offroad_rate",.15,"#715D8D","Off-road")]:
        bx.barh(y+offset,[100*r[key] for r in final.values()],height=.28,color=color,label=label)
    bx.set_yticks(y,[""]*len(y))
    bx.invert_yaxis()
    bx.set(title="Incidents across all 256 scenes",xlabel="Scenarios (%)")
    bx.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.16),ncols=2,fontsize=8)
    fig.savefig(ROOT/"figures/safety_outcomes.png",**PLOT_KW)
    plt.close(fig)


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def pct(value):
    return f"{100*value:.2f}%"


def interval(x):
    digits = 2 if x["unit"]=="percentage points" else 3
    return f'{x["difference"]:+.{digits}f} [{x["ci95"][0]:+.{digits}f}, {x["ci95"][1]:+.{digits}f}]'


def generate(final, curve, stats, archive, protocol):
    figures(final,curve)
    evidence = json.loads((ROOT/"migration_evidence.json").read_text())
    primary = stats["struct_mppi__p1"]
    diff = primary["estimates"]
    td, ppo = final["struct_mppi"],final["p1"]
    safe = diff["safe_success_224"]
    inference = ("目标外无事故到达率的配对区间覆盖零，目前没有证据表明两者在这个指标上存在显著差距。"
                 if safe["ci95"][0]<=0<=safe["ci95"][1] else
                 f"目标外无事故到达率差值的配对区间{('全为正' if safe['ci95'][0]>0 else '全为负')}。")
    early = evidence["loss_windows"]["450k_to_500k"]["means"]["consistency_loss"]
    late = evidence["loss_windows"]["9950k_to_10m"]["means"]["consistency_loss"]
    altered = sorted({r["model"] for r in archive if any(r["changed_scene_rows_per_metric"].values())})
    primary_old = next(r for r in archive if r["model"]=="struct_mppi" and r["step"]==10_000_000)
    lines = [
        "# TD-MPC2 在 PufferDrive 2.0 的迁移验证",
        "## 结论",
        f"**A. TD-MPC2 核心迁移成功。** 结构化版在原生多智能体场景完成 10,000,000 个目标车训练步及 10,000,000 次学习更新。"
        f"Encoder、Dynamics、Reward Head、Termination Head、Q ensemble 与 Policy Prior 均有非零 Adam 二阶矩和已变化的权重，Target Q 也随训练更新。"
        f"450k～500k 与 9.95M～10M 的采样日志中，潜在动力学一致性损失均值分别为 {early:.6f} 和 {late:.6f}。"
        f"10M MPPI 用学习后的世界模型做 H=3 规划。逐步核验了全部 {evidence['native_evaluation_target_actions_verified']:,} 个目标车动作，规划输出与原生 C 仿真步前的目标车槽位一致，受控背景车采用冻结的 PPO。",
        "训练的前 1,000 个目标车步用于均匀随机探索，随后训练一直使用 TD-MPC2 规划生成目标车动作。环境先写入其他车辆的冻结 PPO 控制，再把目标车动作写入目标槽位。[训练入口](../native_multiagent_ddr_v1_struct_enc_10m/train.py#L184) · [原生动作入口](../native_multiagent_tdmpc2/mixed_env.py#L168)",
        f"**B. 结构化 TD-MPC2 MPPI 在首要指标上与连续 PPO P1 表现相近。** 目标外无事故到达为 "
        f"{td['outside_safe_successes']}/224 对 {ppo['outside_safe_successes']}/224，差值及 95% CI 为 {interval(safe)} 个百分点。{inference} "
        f"TD 的总到达率差 {interval(diff['goal_success_256'])} 个百分点，路线完成度差 {interval(diff['route_completion_256'])} 个百分点。"
        f"TD 的碰撞和出界场景率点估计更高，DDR-v1 与原生回报点估计更低，这四项区间均覆盖零。"
        f"224 个目标外场景多到达 {td['outside_successes']-ppo['outside_successes']} 个，其中带事故到达净增 "
        f"{td['outside_incident_arrival_n']-ppo['outside_incident_arrival_n']} 个。"
        f"结构化 MPPI 的目标外无事故到达率比扁平 MPPI 高 {interval(stats['struct_mppi__flat_mppi']['estimates']['safe_success_224'])} 个百分点。"
        f"P0（含 LSTM）在相同协议达到 {final['p0']['outside_safe_successes']}/224，作为额外参考。",
        "这组结果可作为论文中明确标注 Seed 1 的迁移基线。若论文需要复现原论文式跨种子区间或提出稳健性能结论，至少再给两个独立训练种子。场景配对 Bootstrap 量化固定训练权重在评估场景间的差异。TD-MPC2 原论文图 4 对各训练种子报告均值和 95% CI。[TD-MPC2 原论文](https://arxiv.org/html/2310.16828v2#S4)",
        "## 评估口径",
        f"各策略用原 10M 检查点，评估 Seed {protocol['evaluation_seed']}，16 场景一组。按场景 ID 与目标车轨迹 ID 配对，256 对均成功匹配。地图、目标实体、初始距离和全体受控车辆初始观测指纹也逐一匹配。"
        "策略共享 Classic 动力学、二维连续动作缩放、原生评价终止规则及冻结背景 PPO 的确定性 tanh(mean)。"
        "DDR-v1 保持原 29 个参数，在原有预重生钩子中记录目标车每步奖励，按回合无折扣累加。原生累计回报也来自同一轨迹。"
        "TD-MPC2 MPPI 共用历史验证规划器及按组、按步播种规则，PPO 和 Actor-only 使用确定性动作。",
        f"历史逐场景文件留存了原生回报和事故步数。为补齐 DDR-v1 回报及事故事件数，复跑了有存档的评估节点。"
        f"历史与本次有场景级指标差异的组为 {', '.join(altered) or '无'}。结构化 MPPI 10M 的历史总到达为 "
        f"{primary_old['archived_successes']}/256、目标外无事故到达 {primary_old['archived_outside_safe_successes']}/224，本次分别为 "
        f"{td['successes']}/256 和 {td['outside_safe_successes']}/224。以下统计均使用本次轨迹，具体差异见 [核对记录](historical_crosscheck.json)。",
        "碰撞和出界场景率指回合内至少出现一次相应原生标记。步数累计每个标记帧，独立事件数按同类标记连续段的起点计数，连续段可包含多步。"
        "无事故到达要求全回合没有两类标记。纯超时要求超时、未到达且全程无事故。"
        "平均到达时间只纳入到达回合，按执行步数乘原生步长 0.1 s。平均实际行驶步数包含所有回合，含停车步。平均速度先在每个目标车回合取均值，再按场景等权。路线完成度沿用原验证算法。",
        "## 10M 驾驶结果",
        table(["模型","全部到达 /256","全场景无事故到达 /256","目标外到达 /224","目标外无事故到达 /224","DDR 回报","原生回报",
               "碰撞率","出界率","路线完成度","均速 m/s","超时率"],
              [[r["label"],r["successes"],r["safe_successes"],r["outside_successes"],r["outside_safe_successes"],
                f'{r["ddr_episode_return"]:.3f}',f'{r["native_episode_return"]:.3f}',pct(r["collision_rate"]),
                pct(r["offroad_rate"]),pct(r["route_completion"]),f'{r["average_speed"]:.2f}',pct(r["timeout_rate"])]
               for r in final.values()]),
        table(["模型","无事故到达 /224","带事故到达 /224","纯超时 /224","事故未到达 /224","碰撞步 / 事件","出界步 / 事件",
               "到达时间 s 全部 / 目标外","平均行驶步数"],
              [[r["label"],*[r["outside_"+k+"_n"] for k in
                             ("clean_arrival","incident_arrival","pure_timeout","incident_without_arrival")],
                f'{r["collision_steps"]} / {r["collision_events"]}',f'{r["offroad_steps"]} / {r["offroad_events"]}',
                f'{r["avg_arrival_seconds"]:.2f} / {r["outside_avg_arrival_seconds"]:.2f}',f'{r["mean_driving_steps"]:.2f}']
               for r in final.values()]),
        "## 结构化 TD-MPC2 MPPI 与 P1 的配对结果",
        "20,000 次按场景配对的百分位 Bootstrap。比率差以百分点计，回报和车速差使用原单位。事故指标越低越好，车速只比较高低。",
        table(["指标","差值及 95% CI","TD 较好","P1 较好","平局"],[
            [label,interval(diff[key]),diff[key]["scenario_counts"].get("first_better",diff[key]["scenario_counts"]["first_higher"]),
             diff[key]["scenario_counts"].get("second_better",diff[key]["scenario_counts"]["second_higher"]),
             diff[key]["scenario_counts"]["tied"]]
            for key,label in [("goal_success_256","总到达 /256"),("goal_success_224","目标外到达 /224"),
                ("safe_success_224","目标外无事故到达 /224"),("collision_rate_256","碰撞 /256"),("offroad_rate_256","出界 /256"),
                ("ddr_return_256","DDR-v1 回报"),("native_return_256","原生回报"),("route_completion_256","路线完成度"),
                ("mean_speed_256","车速（TD 更快 / P1 更快）")]]),
        table(["判据","仅 TD 成功","仅 P1 成功","两者成功","两者失败"],[
            [label,*[primary["paired_outcomes"][key][k] for k in ("first_only","second_only","both","neither")]]
            for key,label in [("goal_all","总到达 /256"),("goal_outside","目标外到达 /224"),("safe_outside","目标外无事故到达 /224")]]),
        "## 学习效率与计算成本",
        "所有组都用 10,000,000 个目标车训练交互。受控智能体总步数为目标车步加冻结背景 PPO 实际输出的动作数，原生非受控交通参与者的更新未计入。"
        "TD-MPC2 每次从在线 Replay 采样并更新世界模型及策略。PPO 每次更新为一个 minibatch 的 Adam 更新，共 2,500 次 rollout、每次 4 epoch × 8 minibatch。"
        "等目标车训练步允许比较样本效率，优化计算量和背景互动步数各有差异。下表 GPU 小时按单卡运行墙钟折算，训练显存峰值与功耗没有历史逐进程数据，CSV 另列本次评估进程的 CUDA 分配峰值。",
        table(["训练模型","并行场景","目标车步","冻结背景步","受控智能体总步","学习更新","单卡墙钟 h"],[
            [r["label"],r["train_parallel_scenes"],f'{r["target_training_steps"]:,}',f'{r["frozen_controlled_steps"]:,}',
             f'{r["total_controlled_agent_steps"]:,}',f'{r["learner_updates"]:,}',f'{r["run_wall_hours"]:.2f}']
            for key,r in final.items() if not key.endswith("_actor")]),
        "各组使用单张 NVIDIA RTX PRO 6000 Blackwell。结构化 TD 第一次运行在 500k 验证后因汇总脚本同名导入失败退出，约 38 分 50 秒另行归档。"
        "表中的结构化 TD 预算与耗时取随后独立完成的正式 10M 运行。历史扁平 TD 在 2M 后显式关闭训练侧 MPPI CUDA Graph，结构化 TD 从起点关闭。两组优化和规划公式一致。",
        "P1 和 P0 首个存档为 1M，500k 节点留空。结构化 TD 在前 5M 获得了主要安全性提升，后续稳定性可通过逐节点数据判断。"
        "官方连续 PPO 的 2,000,158,720 步模型用不同奖励、训练预算与多智能体评估协议，作为冻结背景模型及独立参考。其历史协议下到达 5,887/6,400（91.98%）。"
        "[官方环境连续 PPO 实验报告](../../../../pufferdrive/experiments/ppo_continuous_baseline/REPORT.md)",
        "## 附件",
        "[学习曲线](learning_curves.csv) · [主指标](main_comparison.csv) · [逐场景结果](per_scene_comparison.csv) · [所有配对及场景胜负](paired_bootstrap.json) · [迁移证据](migration_evidence.json) · [评估配置](protocol.json)",
        "[学习图](figures/learning_curves.png) · [到达率图](figures/arrival_rates.png) · [安全对比图](figures/safety_outcomes.png)",
    ]
    (ROOT/"final_report.md").write_text("\n\n".join(lines)+"\n")
