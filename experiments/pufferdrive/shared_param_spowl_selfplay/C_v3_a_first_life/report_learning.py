"""Render the first-life sampling, empirical budget and Actor learning sections."""
from pathlib import Path
import json
from statistics import median

ROOT = Path(__file__).resolve().parent
NODES = (1, 5, 10, 25, 50, 100, 150, 200)


def num(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def frac(a, b):
    return f"{100*a/b:.2f}%" if b else "—"


def table(cols, data):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [cols, ["---"]*len(cols), *data])


def load_rows(arm):
    path = ROOT.parent / arm / "logs/training.jsonl"
    with path.open() as f:
        return {r["gradient_updates"]: r for line in f if (r := json.loads(line)).get("phase") == "train"}


def learning_section(complete, warm, rows, cv2rows, world_curve):
    life = complete["lifecycle"]
    groups = life["by_life"]
    missed = life["third_plus_inside_goal_without_reach"]
    all_episodes = groups["first"]["completed_trajectories"] + groups["respawn"]["completed_trajectories"]
    all_eligible = groups["first"]["eligible_trajectories"] + groups["respawn"]["eligible_trajectories"]
    total_steps = groups["first"]["observed_transitions"] + groups["respawn"]["observed_transitions"]
    tab = []
    for key, name in (("first", "首次"), ("second", "第二次"), ("third_plus", "第三次及以后"), ("respawn", "重生合计")):
        g = groups[key]
        tab.append([name, f'{g["completed_trajectories"]:,}', f'{g["eligible_trajectories"]:,}',
                    frac(g["eligible_trajectories"], g["completed_trajectories"]), f'{g["observed_transitions"]:,}',
                    f'{g["completed_transitions"]:,}', f'{g["mean_completed_length"]:.2f}'])
    lines = ["## 交互经验与首次生命周期",
             "统计覆盖热身和正式训练。已观测步数包含仍在途的轨迹，完成步数仅累计已触发边界的轨迹。"
             "每次场景重置后按车重新计数，各车独立提交首次生命周期，含原生终止末状态及超时、碰撞、出界经验。",
             table(["场景内生命周期", "完成轨迹", "可采样轨迹", "可采样占比", "已观测车步", "完成轨迹车步", "平均完成长度"], tab),
             f'重生占已观测车步的 {frac(groups["respawn"]["observed_transitions"],total_steps)}、'
             f'已完成轨迹的 {frac(groups["respawn"]["completed_trajectories"], all_episodes)}。'
             f'若沿用全生命周期等轨迹采样，第三次及以后占本轮全部已完成可采样轨迹的 '
             f'{frac(groups["third_plus"]["eligible_trajectories"], all_eligible)}（累计历史，未套用 FIFO 容量截断）。'
             f'第三次及以后累计有 {missed["entries"]:,} 段进入或持续位于目标圈但未触发到达，涉及 '
             f'{missed["affected_lifecycles"]:,} 条生命周期，合计 {missed["steps"]:,} 车步，其中 '
             f'{missed["speed_eligible_steps"]:,} 步同时满足原生速度条件。每段相邻帧只计一次进入。'
             f'这些数字来自本轮实际交互，不能据此反推出历史 C_v2 的精确轨迹占比。',
             f'累计写入 Replay {life["replay_transitions"]:,} 个首次生命周期转移；'
             f'正式训练进行 {complete["gradient_updates"]:,} 次更新，每个累计入池转移对应 '
             f'{num(life["gradient_updates_per_replay_transition"])} 次更新。只计热身结束后提交的 '
             f'{life["training_replay_transitions_committed_after_warmup"]:,} 个转移时，该比值为 '
             f'{num(life["updates_per_post_warmup_committed_transition"])}。入池量按提交时点累计，'
             '训练末仍在途的转移尚不可采样。']
    old = json.loads((ROOT.parent/"C_v2_pid_curriculum/configs/warmup_c_emp.json").read_text())
    budget_rows = [["历史 C_v2 全部", old["eligible_episodes"], num(old["c_emp_adopted"],6)]]
    for key, name in (("all","本轮全部（对照）"),("first","本轮首次（采用）"),("respawn","本轮重生（对照）")):
        g=warm["lifecycle_costs"][key]
        budget_rows.append([name, g["eligible_episodes"], num(g["c_emp"], 6)])
    diff = warm["c_emp_first"]-warm["c_emp_all"]
    lines += ["## 同次热身的安全预算", table(["分布","可采样轨迹","经验折扣成本"], budget_rows),
              f'按合法轨迹、轨迹内 4 行窗口和窗口内 4 个状态依次等权汇总，γ_C={warm["gamma_cost"]}。'
              f'同一热身内剔除重生轨迹后，经验成本变化 {diff:+.6f}'
              + (f'（相对全部轨迹 {100*diff/warm["c_emp_all"]:+.2f}%）' if warm["c_emp_all"] else '')
              + f'。C_v3-A 的实际预算从 {warm["d_start"]:.6f} 到 {warm["d_end"]:.6f}，'
              f'C_v2 从 {old["d_start"]:.6f} 到 {old["d_end"]:.6f}。'
              '两组同时改变学习经验与预算，闭环差值只能反映联合改动。']
    indices = [{r["gradient_updates"]: r for r in run if r.get("phase")=="train"} for run in (rows,cv2rows)]
    b = load_rows("B_single_actor_cont")
    c1 = load_rows("C_shared_selfplay")
    qtab = []
    gtab = []
    for step in NODES:
        k = step * 1000
        rec = indices[0][k]
        r2 = indices[1].get(k,{})
        scales = [b.get(k,{}).get("pi_scale"),c1.get(k,{}).get("pi_scale"),r2.get("pi_scale"),rec["pi_scale"]]
        qtab.append([f'{step}K',*[num(rec[key]) for key in ("reward_q_mean","reward_q_p05","reward_q_p50","reward_q_p95","reward_q_p95_minus_p05")],
                     " / ".join(num(v,3) for v in scales),num(rec["pi_entropy"],3),num(rec["pi_loss"])])
        g = rec["grad_diag"]
        gtab.append([f'{step}K',*[num(rec[key]) for key in ("lam_k","ema_cost","d_t")],
                     *[num(g[key]) for key in ("g_R","g_C_raw","g_C_weighted","grad_ratio_rho_g","cos_gR_gC")]])
    lines += ["## Reward Q、尺度与安全梯度", table(["更新","Q 均值","P05","P50","P95","P95−P05",
                "Scale (B / C_v1 / C_v2 / C_v3-A)","策略熵","Actor Loss"], qtab),
              "Q 分布取自 C_v3-A 同一次 Actor 更新送入 RunningScale 的未缩放 qs[0]。早期对照日志仅有 scale 时保留原始记录，未反推 Q 分位数。"
              "各行是节点单批快照。RunningScale 跟踪分布宽度，取值接近 1 本身不能证明驾驶质量。",
              table(["更新","λ","EMA Cost","预算","‖g_R‖","‖g_C_raw‖","λ‖g_C_raw‖","梯度比","梯度余弦"],gtab)]
    for name,index in zip(("C_v3-A","C_v2"), indices):
        gradrows = [r["grad_diag"] for k, r in index.items()
                    if r.get("grad_diag") and (name == "C_v3-A" or k % 2000 == 0)]
        if not gradrows:
            continue
        cos = [g["cos_gR_gC"] for g in gradrows]
        active = [g for g in gradrows if g["g_C_weighted"]>0]
        lines.append(f'{name} 已记录的 {len(gradrows)} 个梯度快照中，两原始损失梯度余弦中位数 '
                     f'{median(cos):.4f}，负值占 {frac(sum(c<0 for c in cos),len(cos))}；'
                     f'λ 起作用的 {len(active)} 个快照内负值占 {frac(sum(g["cos_gR_gC"]<0 for g in active),len(active))}，'
                     f'全快照加权梯度比中位数 {median(g["grad_ratio_rho_g"] for g in gradrows):.4f}。')
    a_baseline = json.loads((ROOT.parent/"evaluations/A_10M/homo_actor.json").read_text())["all_agents"]
    for label,index in zip(("C_v3-A","C_v2"), indices):
        prev = a_baseline["safe_success_rate"]
        last = 0
        for step in (50,100,150,200):
            target = world_curve.get(f"{label}@{step}K")
            if not target: continue
            safe=target["safe_success_rate"]
            if safe < prev:
                lambdas=[r["lam_k"] for k,r in index.items() if last*1000<k<=step*1000]
                if lambdas:
                    lines.append(f'{label} 首个可观察到全车无事故到达率下降的区间是 {last}K→{step}K'
                                 f'（{100*prev:.2f}%→{100*safe:.2f}%）。期间记录的 λ 中位数 {median(lambdas):.4f}、'
                                 f'最大值 {max(lambdas):.4f}、零值占 {frac(sum(v==0 for v in lambdas),len(lambdas))}。'
                                 '相邻评估间没有逐次闭环测量，下降起点只能定位到该区间。')
                break
            prev,last=safe,step
        else:
            lines.append(f'{label} 在已有的连续闭环评估节点中未观察到全车无事故到达率下降。')
    lines += ["梯度余弦比较含熵的归一化奖励损失与原始 Cost 均值对同一组 Actor 参数的导数；"
              "负值表示该批次局部梯度方向冲突，λ 为零时 Cost 项不会推动该次参数更新。"
              "安全梯度比、Q 尺度及单 Seed 行为轨迹只能描述共变。要归因于 DDR 事故扣分与 SPOWL Cost 重复计分，仍需专门的单因素对照。"]
    return "\n\n".join(lines)
