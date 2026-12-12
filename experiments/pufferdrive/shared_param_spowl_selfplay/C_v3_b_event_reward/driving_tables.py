"""Compact first-life outcome tables for the event-reward experiments, using stored evaluations only."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SELFPLAY = ROOT.parent
STEPS = (4000, 10000, 20000, 50000, 100000, 150000, 200000)
GROUPS = {"B1":"B1_event_pid","B2":"B2_event_no_actor_cost"}
TRACKS = ("homo_actor","target_reward_mppi_bg_same_actor","target_spowl_bg_same_actor",
          "target_spowl_bg_ppo","target_actor_bg_ppo","target_spowl_bg_10m_actor")
TRACK_LABELS = ("全车 Actor","Reward MPPI / 同组 Actor","Safe MPPI / 同组 Actor","Safe MPPI / PPO",
                "Actor / PPO","Safe MPPI / 10M Actor")


def _load(path, mode, weights):
    native = json.loads(path.read_text())
    with path.with_name(f"{mode}_all_vehicles.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1802 or len({(r["scenario_id"],r["track_id"]) for r in rows}) != 1802:
        raise ValueError(f"Missing or repeated first lives at {path}")
    outside = [r for r in rows if r["starts_inside_goal_radius"] == "False"]
    inside = [r for r in rows if r["starts_inside_goal_radius"] == "True"]
    target = [r for r in rows if r["is_target"] == "True"]
    target_outside = [r for r in target if r["starts_inside_goal_radius"] == "False"]
    if [len(target),len(target_outside),len(inside)+len(outside)] != [256,224,len(rows)]:
        raise ValueError(f"Fixed evaluation cohorts changed at {path}")

    def summary(rr):
        n = len(rr)
        def number(key):
            return sum(float(row[key]) for row in rr)
        def yes(key):
            return sum(row[key] == "True" for row in rr)
        reached, safe, entered = yes("success"), yes("safe_success"), yes("entered_3m")
        entered_success = sum(row["entered_3m"] == row["success"] == "True" for row in rr)
        km = number("distance_m") / 1000.
        cf, of = int(number("collision_steps")), int(number("offroad_steps"))
        ce, oe = int(number("collision_events")), int(number("offroad_events"))
        pc, po = weights
        penalty1, penalty2 = -(pc*cf+po*of)/n, -(pc*ce+po*oe)/n
        v1 = number("ddr_episode_return") / n
        nf = int(number("frames_2_3m"))
        def div(a,b):
            return a/b if b else None
        return dict(n=n,n_reached=reached,n_safe_success=safe,safe_success_rate=safe/n,
                    reached_rate=reached/n,collision_rate=yes("collision_rate")/n,offroad_rate=yes("offroad_rate")/n,
                    timeout_rate=yes("timeout_rate")/n,dnf_rate=yes("dnf_rate")/n,route_completion=number("route_completion")/n,
                    average_speed=number("average_speed")/n,episode_cost=(cf+of)/n, distance_km=km,
                    collision_frames=cf,offroad_frames=of,collision_events=ce,offroad_events=oe,
                    frames_per_collision=div(cf,ce),frames_per_offroad=div(of,oe),frames_per_event=div(cf+of,ce+oe),
                    collisions_per_km=div(ce,km),offroads_per_km=div(oe,km),ddr_v1_return=v1,
                    ddr_v2_return=v1-penalty1+penalty2,non_accident_reward=v1-penalty1,
                    frame_accident_penalty=penalty1,event_accident_penalty=penalty2,n_entered_5m=yes("entered_5m"),
                    n_entered_3m=entered,n_entered_3m_and_reached=entered_success,near_goal_completion_rate=div(entered_success,entered),
                    n_timeout_2_3m=yes("timeout_2_3m"),mean_speed_2_3m=div(number("speed_sum_2_3m"),nf),frames_2_3m=nf,
                    near_low_speed_seconds_mean=number("near_low_speed_seconds")/n,
                    mean_end_goal_distance=number("end_goal_distance")/n,mean_min_goal_distance=number("min_goal_distance")/n)
    cohorts = {k:summary(rr) for k,rr in (("all_agents",rows),("outside",outside),("inside",inside),
                                            ("target_all",target),("target_outside",target_outside))}
    if cohorts["all_agents"]["n_safe_success"] != native["all_agents"]["n_safe_success"]:
        raise ValueError(f"Vehicle-level count does not match summary at {path}")
    return dict(**cohorts, planning=native["planning"], numeric_failure_count=len(native["numeric_failures"]),
                evaluation=str(path.relative_to(SELFPLAY)), elapsed_seconds=native["elapsed_seconds"])


def driving_data():
    params_path = ROOT.parents[3] / "tdmpc2/envs/ddr_v1.json"
    params = json.loads(params_path.read_text())
    weights = (params["collision_weight"], params["offroad_weight"])
    result = dict(homo_actor={}, final_modes={}, pending=[])
    sources = [(f"{k}", ROOT / "reference_evaluations" / k) for k in ("A10M","B200K","C1_200K")]
    cv3a = SELFPLAY / "C_v3_a_first_life/evaluations"
    sources += [(f"C_v2 {s//1000}K", cv3a / f"C_v2_{s}") for s in (100000,200000)]
    sources += [(f"C_v3-A {s//1000}K", cv3a / f"C_v3_{s}") for s in STEPS[3:]]
    sources += [(f"{g} {s//1000}K", ROOT / group_dir / "evaluations" / str(s))
                for g,group_dir in GROUPS.items() for s in STEPS]
    for name,folder in sources:
        path = folder / "homo_actor.json"
        if path.exists():
            result["homo_actor"][name] = _load(path, TRACKS[0], weights)
        else:
            result["pending"].append(name)
    for g,group_dir in GROUPS.items():
        modes = result["final_modes"][g] = {}
        for mode in TRACKS:
            path = ROOT / group_dir / "evaluations/200000" / f"{mode}.json"
            if path.is_file():
                modes[mode] = result["homo_actor"][f"{g} 200K"] if mode == TRACKS[0] else _load(path,mode,weights)
            else:
                result["pending"].append(f"{g} 200K {mode}")
    return result


def render_driving(data):
    def fmt(v, style="n"):
        if v is None:
            return "—"
        if style == "%":
            return f"{v*100:.2f}"
        if style == "i":
            return str(int(v))
        return f"{v:.3f}"
    lines = []
    def table(title, headers):
        lines.extend(["",f"### {title}","", "|"+"|".join(headers)+"|","|"+"|".join(["---"]*len(headers))+"|"])
    def row(label,cells):
        lines.append("|"+"|".join([label,*cells])+"|")
    def values(m,fields):
        return [fmt(m[key],style) for key,style in fields]
    h = data["homo_actor"]
    lines.extend(["## 共享 Actor 闭环驾驶","", "每个模型使用同一组 256 个场景、1,802 辆车。下表按车统计首次生命周期。"])
    table("任务与驾驶效率",["模型","无事故到达 %","到达 %","超时 %","DNF %","完成度 %","均速 m/s","总里程 km","每车 Cost"])
    for k,d in h.items():
        row(k,values(d["all_agents"],[(x,"%") for x in ("safe_success_rate","reached_rate","timeout_rate","dnf_rate","route_completion")]+
                    [(x,"n") for x in ("average_speed","distance_km","episode_cost")]))
    table("事故发生与持续时间",["模型","碰撞车 %","出界车 %","碰撞/出界事件","碰撞/出界帧","碰撞/出界每 km","帧/碰撞","帧/出界","帧/事故"])
    for k,d in h.items():
        m=d["all_agents"]
        row(k,values(m,[("collision_rate","%"),("offroad_rate","%")])+[
            f"{m['collision_events']}/{m['offroad_events']}",f"{m['collision_frames']}/{m['offroad_frames']}",
            f"{fmt(m['collisions_per_km'])}/{fmt(m['offroads_per_km'])}"]+values(m,[(x,"n") for x in ("frames_per_collision","frames_per_offroad","frames_per_event")]))
    table("同一驾驶轨迹的两种奖励",["模型","逐帧 DDR-v1","事件 DDR-v2","其余奖励合计","逐帧事故罚分","事件事故罚分"])
    for k,d in h.items():
        row(k,values(d["all_agents"],[(x,"n") for x in ("ddr_v1_return","ddr_v2_return","non_accident_reward","frame_accident_penalty","event_accident_penalty")]))
    table("目标外起步车辆的终点行为",["模型","车辆数","进入 5m","进入 3m 后到达/进入 3m","入圈后到达 %","2–3m 超时数","区间均速 m/s","近目标低速 s/车","平均最小/终点距离 m"])
    for k,d in h.items():
        m=d["outside"]
        row(k,[str(m["n"]),str(m["n_entered_5m"]),f"{m['n_entered_3m_and_reached']}/{m['n_entered_3m']}"]+
            values(m,[("near_goal_completion_rate","%"),("n_timeout_2_3m","i"),("mean_speed_2_3m","n"),("near_low_speed_seconds_mean","n")])+
            [f"{fmt(m['mean_min_goal_distance'])}/{fmt(m['mean_end_goal_distance'])}"])
    lines.extend(["","初始和每一步末状态都计入是否进入 3 m、5 m。近目标低速停留统计距离小于 3 m 且速度低于 1 m/s 的累计时间，按目标外起步车辆平均。"])
    table("初始已在目标圈内的车辆",["模型","到达/车辆数","无事故到达","均速 m/s","平均最小/终点距离 m"])
    for k,d in h.items():
        m=d["inside"]
        row(k,[f"{m['n_reached']}/{m['n']}",str(m["n_safe_success"]),fmt(m["average_speed"]),
               f"{fmt(m['mean_min_goal_distance'])}/{fmt(m['mean_end_goal_distance'])}"])
    lines.extend(["","## 最终推理模式","", "仅指定目标车切换规划模式。全车结果包含背景车辆；单目标车结果分别覆盖 256 个场景和 224 个目标外场景。"])
    for scope,title in (("all_agents","全车"),("target_all","目标车全集"),("target_outside","目标车圈外起步")):
        table(title,["组别及模式","无事故到达/总数","到达 %","碰撞 %","出界 %","超时 %","DNF %","完成度 %","均速","DDR-v1/v2","Cost"])
        for g,modes in data["final_modes"].items():
            for track,short in zip(TRACKS,TRACK_LABELS):
                if track not in modes:
                    continue
                m=modes[track][scope]
                row(f"{g} {short}",[f"{m['n_safe_success']}/{m['n']}"]+values(m,[(x,"%") for x in
                    ("reached_rate","collision_rate","offroad_rate","timeout_rate","dnf_rate","route_completion")]+[("average_speed","n")])+
                    [f"{fmt(m['ddr_v1_return'])}/{fmt(m['ddr_v2_return'])}",fmt(m["episode_cost"])])
    table("规划器原生遥测",["组别及模式","规划次数","接受 %","回退 %","Reward CI 下/上界均值","Cost CI 下/上界均值","数值失败目标数"])
    for g,modes in data["final_modes"].items():
        for track,short in zip(TRACKS,TRACK_LABELS):
            if track not in modes:
                continue
            d=modes[track]; p=d["planning"]
            row(f"{g} {short}",[fmt(p.get("choices"),"i"),fmt(p.get("plan_accepted"),"%"),fmt(p.get("policy_fallback"),"%"),
                                 f"{fmt(p.get('reward_ci_low'))}/{fmt(p.get('reward_ci_high'))}",
                                 f"{fmt(p.get('cost_ci_low'))}/{fmt(p.get('cost_ci_high'))}",str(d["numeric_failure_count"])])
    lines.extend(["","规划置信界取同一推理模式所有有效目标车规划调用所报告上下界的均值。Actor 和 Reward-only MPPI 均未运行 SPOWL 安全门控。"])
    return "\n".join(lines).strip()
