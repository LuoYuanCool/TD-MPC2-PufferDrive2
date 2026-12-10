"""Driving results for the first-life report, using only saved evaluator counts and returns."""


def _table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in
                     [headers, ["---"] + ["---:"] * (len(headers) - 1), *rows])


def _num(x, digits=2):
    return "—" if x is None else f"{float(x):.{digits}f}"


def _pct(x):
    return "—" if x is None else f"{100 * x:.2f}%"


def _count(a, n):
    return f"{a}/{n} ({_pct(a / n) if n else '—'})"


def _delta(a, b):
    return f"{100 * (a - b):+.2f}"


def driving_section(curve, behaviors, final_tracks, paired):
    """Render all-car curves, first-life driving behavior and matched-mode final results."""
    labels = ["A 10M", "B 200K", "C_v1 200K",
              *(f"{model}@{k}K" for model in ("C_v2", "C_v3-A") for k in (50, 100, 150, 200))]
    section = ["## 全车共享 Actor 的驾驶结果",
               "固定 256 个场景覆盖 1,802 辆受控车，每车统计首次生命周期。A 10M 是各组共同的热启动参考。"]
    rows = []
    for label in labels:
        r = curve[label]
        n = r["n_vehicles"]
        if n != 1802:
            raise ValueError(f"{label} reported {n} controlled vehicles")
        rows.append([label, _count(r["n_safe_success"], n), _pct(r["reached_rate"]), _pct(r["collision_rate"]),
                     _pct(r["offroad_rate"]), _pct(r["timeout_rate"]), _pct(r["route_completion"]),
                     _num(r["average_speed"]), _num(r["episode_cost"]), _num(r["ddr_episode_return"])])
    section.append(_table(["模型", "无事故到达", "总到达", "碰撞", "出界", "超时", "路线完成度",
                           "车速 m/s", "Episode Cost", "DDR 回报"], rows))

    hist, end = curve["C_v2@200K"], curve["C_v3-A@200K"]
    old_change = hist["safe_success_rate"] - curve["C_v2@100K"]["safe_success_rate"]
    new_change = end["safe_success_rate"] - curve["C_v3-A@100K"]["safe_success_rate"]
    if new_change >= 0:
        trend = "C_v3-A 在这两个节点之间保持或提高了无事故到达率。"
    elif new_change > old_change:
        trend = "C_v3-A 在这两个节点间仍有下降，降幅小于 C_v2。"
    else:
        trend = "C_v3-A 在这两个节点间同样退化，降幅达到或超过 C_v2。"
    section.append(f"100K 至 200K，全车无事故到达率在 C_v2 中变化 {100 * old_change:+.2f} 个百分点，"
                   f"在 C_v3-A 中变化 {100 * new_change:+.2f} 个百分点。{trend}"
                   f"200K 时 C_v3-A 相对同期 C_v2 的总到达率差为 {_delta(end['reached_rate'], hist['reached_rate'])} 个百分点，"
                   f"平均速度差为 {end['average_speed'] - hist['average_speed']:+.2f} m/s，"
                   + f"相对热启动 A 的无事故到达率差为 {_delta(end['safe_success_rate'], curve['A 10M']['safe_success_rate'])} 个百分点。")

    section.extend(["## 终点附近的驾驶行为与单位里程风险",
                    "下表仅计目标圈外起步的全体受控车。3 m 和 5 m 内包含初始观测，"
                    "转化率的分母是曾进入 3 m 内的车辆。2–3 m 指 [2, 3) m，速度按停留帧加权。"
                    "低速停留为 3 m 内车速低于 1 m/s 的累计时间，按进入 3 m 的车辆数取均值。"])
    measured = ["C_v2@100K", "C_v2@200K", *(f"C_v3-A@{k}K" for k in (50, 100, 150, 200))]
    region_rows, rate_rows = [], []
    for label in measured:
        entry = behaviors[label]
        out, all_, inside = entry["outside"], entry["all"], entry["inside"]
        if out["n_vehicles"] + inside["n_vehicles"] != all_["n_vehicles"] or all_["n_vehicles"] != 1802:
            raise ValueError(f"Initial-goal subset totals differ for {label}")
        region_rows.append([label, out["n_vehicles"], out["n_entered_5m"], out["n_entered_3m"],
                            _count(out["n_entered_3m_and_reached"], out["n_entered_3m"]),
                            out["n_timeout_2_3m"], _num(out["mean_speed_2_3m"]),
                            _num(out["near_low_speed_seconds_mean_per_entrant"]),
                            _num(out["mean_min_goal_distance"]), _num(out["mean_end_goal_distance"])])
        rate_rows.append([label, _count(inside["n_reached"], inside["n_vehicles"]),
                          _count(inside["n_safe_success"], inside["n_vehicles"]),
                          _count(out["n_dnf"], out["n_vehicles"]),
                          _count(all_["n_dnf"], all_["n_vehicles"]), _num(all_["distance_km"]),
                          f"{all_['collision_events']} / {_num(all_['collisions_per_km'])}",
                          f"{all_['offroad_events']} / {_num(all_['offroads_per_km'])}"])
    section.append(_table(["模型", "圈外车数", "进入 5 m", "进入 3 m", "进入 3 m 后完成", "2–3 m 超时辆数",
                           "2–3 m 速度 m/s", "近目标低速 s/进入车辆", "平均最小距离 m", "平均终止距离 m"], region_rows))
    section.append("初始圈内车辆单列。DNF 表示全程未到达且无碰撞、无出界。"
                   "公里数为全车首次生命周期累计实际位移换算的公里数。"
                   + "连续多帧同类事件计作一次。")
    section.append(_table(["模型", "圈内到达", "圈内无事故到达", "圈外 DNF", "全车 DNF", "全车里程 km",
                           "碰撞 次 / 次每km", "出界 次 / 次每km"], rate_rows))
    out0, out1 = behaviors["C_v2@200K"]["outside"], behaviors["C_v3-A@200K"]["outside"]
    all0, all1 = behaviors["C_v2@200K"]["all"], behaviors["C_v3-A@200K"]["all"]
    if out0["n_entered_3m"] and out1["n_entered_3m"]:
        section.append(f"与 C_v2 同预算比较，C_v3-A 在 200K 的圈外 3 m 进入数由 {out0['n_entered_3m']} "
                       f"变为 {out1['n_entered_3m']}，进入后的到达率变化 "
                       f"{_delta(out1['near_goal_completion_rate'], out0['near_goal_completion_rate'])} 个百分点。"
                       f"2–3 m 超时由 {out0['n_timeout_2_3m']} 辆变为 {out1['n_timeout_2_3m']} 辆，"
                       f"全车 DNF 由 {_pct(all0['dnf_rate'])} 变为 {_pct(all1['dnf_rate'])}。"
                       "进入 3 m 的车辆集合随策略变化，条件转化率和圈外总体到达率分别回答临近终点后的完成程度及总体任务表现。")

    models = ["A 10M", "B 200K", "C_v1 200K", "C_v2 200K", "C_v3-A 200K"]
    tracks = {"homo_actor": "全车共享 Actor", "target_spowl_bg_same_actor": "目标 Safe MPPI / 同组 Actor 背景",
              "target_spowl_bg_ppo": "目标 Safe MPPI / PPO 背景", "target_actor_bg_ppo": "目标 Actor / PPO 背景",
              "target_spowl_bg_10m_actor": "目标 Safe MPPI / 10M Actor 背景"}
    section.extend(["## 最终权重的五种部署模式",
                    "每格列出无事故到达辆数，依次为全车 /1,802、指定目标车 /256、圈外指定目标车 /224。"
                    "在混合控制模式中，全车结果包含背景策略的贡献。"])
    final_rows = []
    for key, display in tracks.items():
        cells = [display]
        for model in models:
            data = final_tracks[model][key]
            groups = (data["all_agents"], data["target_all"], data["target_outside"])
            denoms = (groups[0]["n_vehicles"], groups[1]["n_scenes"], groups[2]["n_scenes"])
            if denoms != (1802, 256, 224):
                raise ValueError(f"Unexpected denominators {model} {key}: {denoms}")
            cells.append(" / ".join(str(group["n_safe_success"]) for group in groups))
        final_rows.append(cells)
    section.append(_table(["推理模式", *models], final_rows))
    current = final_tracks["C_v3-A 200K"]
    hom = current["homo_actor"]["target_outside"]
    plan = current["target_spowl_bg_same_actor"]["target_outside"]
    refs = [current[mode]["target_outside"]["n_safe_success"] for mode in
            ("target_spowl_bg_same_actor", "target_spowl_bg_ppo", "target_spowl_bg_10m_actor")]
    section.append(f"C_v3-A 的背景策略固定为同组 Actor 时，将目标车切换为 Safe MPPI 后，"
                   f"圈外目标车无事故到达由 {hom['n_safe_success']}/224 变为 {plan['n_safe_success']}/224。"
                   f"保持目标车使用 Safe MPPI，在同组 Actor、冻结 PPO 和 10M Actor 三种背景下，"
                   f"圈外无事故到达分别为 {refs[0]}/224、{refs[1]}/224、{refs[2]}/224。")
    return "\n\n".join(section)
