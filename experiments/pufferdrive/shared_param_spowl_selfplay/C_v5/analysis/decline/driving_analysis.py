"""Decompose already completed all-car default-Actor evaluations. No simulation or fitting."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
KEY = ["scenario_id", "track_id"]
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
TERMS = ("drive", "flow", "goal", "risk", "speed", "comfort", "collision_event", "offroad_event")
NAMES = {"success":"到达（含带事故）","clean_timeout":"无事故超时","incident_timeout":"事故超时"}
DT = 0.1


def completed():
    nodes = [("C_v4", ROOT.parent/"C_v4", ST) for ST in (50_000,100_000,200_000)]
    for branch, steps in (("prefix", STEPS[:2]), ("A", STEPS[2:]), ("B", STEPS[2:]), ("C", STEPS)):
        nodes.extend((branch, ROOT/branch, step) for step in steps)
    for branch, folder, step in nodes:
        src = folder/f"evaluations/{step}/default_actor_all_vehicles.csv"
        meta = folder/f"evaluations/{step}/default_actor.json"
        if src.exists() and meta.exists():
            data = json.loads(meta.read_text())
            if data["evaluation_seed"] != 20261119 or data["step"] != step or data["precision"]["seed"] != 20261119:
                raise ValueError(f"Protocol mismatch in {meta}")
            yield branch, step, src


def frac(n, d):
    return float(n)/float(d) if d else np.nan


def summarize(d):
    success = d.success
    incident = d.collision | d.offroad
    timeout = d.timeout
    outside = d[~d.starts_inside_goal_radius]
    target = outside[outside.is_target]
    frames = int(d.episode_length.sum())
    enter = d.entered_3m
    km = d.distance_m.sum()/1000
    if len(target)!=224 or len(d)!=1802 or len(d[d.is_target])!=256 or d.scenario_id.nunique()!=256:
        raise ValueError("Fixed set incomplete")
    if (success.eq(timeout).any() or not d.dnf.eq(timeout & ~incident).all()
            or not d.safe_success.eq(success & ~incident).all()):
        raise ValueError("First-life outcome partition changed")
    # Recalculate durations in integer frames so a float representation at exactly 3 seconds cannot change a group.
    run_frames = np.rint(d.longest_stationary_s / DT).astype(int)
    if not np.allclose(run_frames*DT, d.longest_stationary_s, rtol=0, atol=1.e-5) or not (run_frames.ge(30)==d.long_stationary).all():
        raise ValueError("Stationary run counter disagrees with evaluator")
    return dict(n=len(d),n_scenes=256,n_safe=int(d.safe_success.sum()),safe_rate=d.safe_success.mean(),
                n_success=int(success.sum()),success_rate=success.mean(),n_collision=int(d.collision.sum()),collision_rate=d.collision.mean(),
                n_offroad=int(d.offroad.sum()),offroad_rate=d.offroad.mean(),n_timeout=int(timeout.sum()),timeout_rate=timeout.mean(),
                n_dnf=int(d.dnf.sum()),dnf_rate=d.dnf.mean(),n_incident_timeout=int((timeout & incident).sum()),
                mean_speed_mps=d.average_speed.mean(),route_completion=d.route_completion.mean(),total_distance_km=km,
                end_goal_distance_m=d.end_goal_distance.mean(),n_enter_3m=int(enter.sum()),enter_3m_rate=enter.mean(),
                n_success_after_enter=int((success & enter).sum()),success_rate_given_enter=frac((success & enter).sum(), enter.sum()),
                n_outside_enter_3m=int(outside.entered_3m.sum()),outside_enter_3m_rate=outside.entered_3m.mean(),
                outside_reached_given_enter=frac((outside.entered_3m & outside.success).sum(),outside.entered_3m.sum()),
                n_timeout_2_3m=int(d.timeout_2_3m.sum()),n_stationary_ge_3s=int(run_frames.ge(30).sum()),stationary_ge_3s_rate=run_frames.ge(30).mean(),
                n_stationary_gt_3s=int(run_frames.gt(30).sum()),stationary_gt_3s_rate=run_frames.gt(30).mean(),
                stationary_frames=int(d.stationary_frames.sum()),observed_frames=frames,stationary_frame_rate=d.stationary_frames.sum()/frames,
                collision_events=int(d.collision_events.sum()),offroad_events=int(d.offroad_events.sum()),
                collisions_per_km=d.collision_events.sum()/km,offroads_per_km=d.offroad_events.sum()/km,
                ddr_v3_return=d.ddr_v3_return.mean(),native_return=d.native_return.mean(),
                outside_n=len(outside),outside_safe=int(outside.safe_success.sum()),outside_safe_rate=outside.safe_success.mean(),
                target_outside_n=len(target),target_outside_safe=int(target.safe_success.sum()),target_outside_safe_rate=target.safe_success.mean())


def rewards(d):
    buckets = {"success":d.success, "clean_timeout":d.dnf, "incident_timeout":d.timeout & (d.collision | d.offroad)}
    if sum(int(mask.sum()) for mask in buckets.values()) != len(d):
        raise ValueError("Unexpected incomplete first-life episodes")
    summed = d[["component_"+s for s in TERMS]].sum(axis=1)
    if not np.allclose(summed, d.ddr_v3_return, rtol=1.e-5, atol=2.e-5):
        raise ValueError("Logged reward components do not sum to episode return")
    result = []
    for label,mask in buckets.items():
        x = d[mask]
        progress = x.component_drive + x.component_flow
        no_goal = x.ddr_v3_return - x.component_goal
        if not len(x): continue
        result.append(dict(outcome=label,n=len(x),all_vehicle_rate=len(x)/len(d),
             sum_check_max_abs=(summed[mask]-x.ddr_v3_return).abs().max(),n_frames=int(x.episode_length.sum()),
             first_life_steps=x.episode_length.mean(),mean_speed_mps=x.average_speed.mean(),route_completion=x.route_completion.mean(),
             end_goal_distance_m=x.end_goal_distance.mean(),mean_ttc_risk=x.risk_sum.sum()/x.episode_length.sum(),
             mean_ttc_lt1_rate=x.ttc_under_1s_frames.sum()/x.episode_length.sum(),mean_comfort=x.comfort_sum.sum()/x.episode_length.sum(),
             mean_progress_flow=progress.mean(),positive_progress_flow_rate=progress.gt(0).mean(),
             mean_nongoal_reward=no_goal.mean(),positive_nongoal_rate=no_goal.gt(0).mean(),mean_ddr=x.ddr_v3_return.mean(),
             median_ddr=x.ddr_v3_return.median(),positive_ddr_rate=x.ddr_v3_return.gt(0).mean(),mean_native=x.native_return.mean(),
             **{s:x["component_"+s].mean() for s in TERMS},
             **{s+"_per_step":x["component_"+s].sum()/x.episode_length.sum() for s in TERMS}))
    return result


def behavior_proxies(d):
    """Indicators have no causal interpretation and need not partition the cohort."""
    start_speed = np.hypot(d.reset_vx_mps, d.reset_vy_mps)
    features = {
        "always_low_from_slow_start": (start_speed < .5) & d.episode_length.ge(30) & d.stationary_frames.eq(d.episode_length),
        "near_stationary_from_slow_start":(start_speed < .5) & d.episode_length.ge(30) & (d.stationary_frames>=.9*d.episode_length),
        "low_cruise_proxy":d.average_speed.ge(.5)&d.average_speed.lt(3)&(d.stationary_frames < .1*d.episode_length),
        "near_endpoint_stop_proxy":d.timeout_2_3m & d.near_low_speed_seconds.ge(1) & ~(d.starts_inside_goal_radius),
        "never_entered_3m":~d.entered_3m,
        "path_not_long_enough":d.distance_m+2 < d.start_goal_distance,
    }
    result=[]
    for label,mask in {"all":np.ones(len(d),bool),"timeout":d.timeout,"clean_timeout":d.dnf,"incident_timeout":d.timeout & ~d.dnf}.items():
        x=d.loc[mask]; frames=int(x.episode_length.sum())
        result.append(dict(cohort=label,n=len(x),n_frames=frames,abs_jerk_mps3=x.abs_jerk_sum.sum()/frames,
                           abs_delta_steer_rad=x.abs_steer_change_sum.sum()/frames,
                           avg_speed_mps=x.average_speed.mean(),mean_ttc_risk=x.risk_sum.sum()/frames,
                           ttc_lt1_frame_rate=x.ttc_under_1s_frames.sum()/frames,comfort=x.comfort_sum.sum()/frames,
                           **{f+"_n":int(a[mask].sum()) for f,a in features.items()},
                           **{f+"_rate":a[mask].mean() for f,a in features.items()}))
    return result


def table(data, columns):
    lines=["| "+" | ".join(x[0] for x in columns)+" |","|"+"|".join("---" for x in columns)+"|"]
    for r in data.to_dict("records"):
        vals=[]
        for _,name,fmt in columns:
            val=r[name]
            if fmt=="label": vals.append(val)
            elif fmt=="int": vals.append(str(int(val)))
            elif fmt=="pct": vals.append(f"{100*val:.1f}%")
            else: vals.append(format(val,fmt))
        lines.append("| "+" | ".join(vals)+" |")
    return lines


def paired_rewards(prefix, b):
    """Pair the same first-life identity to distinguish differing groups from genuine reward inversions."""
    x = prefix.set_index(KEY).sort_index()
    y = b.set_index(KEY).sort_index()
    if not x.index.equals(y.index):
        raise ValueError("Mismatched first-life identity in reward comparison")
    rows=[]
    masks={"safe_goal_to_clean_timeout":x.safe_success & y.dnf,
           "goal_to_clean_timeout":x.success & y.dnf,
           "clean_timeout_to_safe_goal":x.dnf & y.safe_success,
           "clean_timeout_both":x.dnf & y.dnf}
    for group,mask in masks.items():
        a=x[mask];b=y[mask]
        row={"group":group,"n":len(a),"reward_improved_n":int((b.ddr_v3_return>a.ddr_v3_return).sum())}
        for column in ["ddr_v3_return","native_return","average_speed","route_completion","episode_length",
                       *["component_"+k for k in TERMS]]:
            row[column+"_prefix100k"]=a[column].mean()
            row[column+"_B300k"]=b[column].mean()
            row[column+"_delta"]=(b[column]-a[column]).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def describe(d, r, p):
    base=r[(r.source=="prefix") & (r.step==100000)]
    b=r[(r.source=="B") & (r.step==300000)]
    summaries=[]
    if not base.empty and not b.empty:
        z=base.set_index("outcome"); w=b.set_index("outcome")
        delta=0.; mix=0.
        for g in NAMES:
            w0=z.loc[g,"all_vehicle_rate"]; w1=w.loc[g,"all_vehicle_rate"]
            m0=z.loc[g,"mean_ddr"]; m1=w.loc[g,"mean_ddr"]
            mix+=(w1-w0)*(m1+m0)/2; delta+=(m1-m0)*(w1+w0)/2
        summaries += [f"公共 100K 到 B 300K，每车 DDR-v3 平均回报变化 {mix+delta:+.3f}。精确代数拆分中，三类结局占比改变贡献 {mix:+.3f}，每类内部平均回报改变贡献 {delta:+.3f}。每项采用两端均值加权，拆分为描述性分解。",
                      f"B 300K 的无事故超时组中，{w.loc['clean_timeout','positive_ddr_rate']:.1%} 获得正的全程 DDR-v3，平均为 {w.loc['clean_timeout','mean_ddr']:.3f}；同期成功组平均 {w.loc['success','mean_ddr']:.3f}。前者的目标项均值 {w.loc['clean_timeout','goal']:.3f}，行驶与流动两项合计 {w.loc['clean_timeout','mean_progress_flow']:.3f}。失败仍可积累正回报。仅凭不同结局组的条件均值，无法判断同一物理状态下放慢速度的反事实回报或动作选择原因。"]
    return summaries


def main():
    reset=pd.read_csv(ROOT/"analysis/lifecycle/reset_fixed.csv",dtype={"scenario_id":str})
    driving=[];rewards_rows=[];proxies=[]; paired_inputs={}
    for name,step,path in completed():
        d=pd.read_csv(path,dtype={"scenario_id":str})
        d=d.merge(reset[KEY+["map_id","reset_vx_mps","reset_vy_mps"]],how="outer",on=KEY+["map_id"],validate="one_to_one",indicator=True)
        if not d._merge.eq("both").all(): raise ValueError(f"Unmatched initial identity {path}")
        ctx={"source":name,"step":step,"node":f"{name} {step//1000}K"}
        if (name,step) in (("prefix",100000),("B",300000)):
            paired_inputs[name]=d
        driving.append(dict(**ctx,**summarize(d)))
        rewards_rows.extend(dict(**ctx,**x) for x in rewards(d))
        proxies.extend(dict(**ctx,**x) for x in behavior_proxies(d))
    d=pd.DataFrame(driving);r=pd.DataFrame(rewards_rows);p=pd.DataFrame(proxies)
    d.to_csv(OUT/"driving_metrics.csv",index=False); p.to_csv(OUT/"driving_proxies.csv",index=False)
    r.to_csv(OUT/"rewards_by_outcome.csv",index=False)
    paired = paired_rewards(paired_inputs["prefix"],paired_inputs["B"]) if len(paired_inputs)==2 else None
    if paired is not None: paired.to_csv(OUT/"rewards_paired_100k_300k.csv",index=False)
    # Absolute rates in CSV are fractions. Display writes percentages only to Markdown.
    comparison=d[d.node.ne("C_v4 200K")];cols=[("模型与更新数","node","label")]
    lines=["## 首生驾驶行为与奖励分解", "",
      "仅用固定 256 图已完成的 default_actor 首生评估。按原生场景 ID、地图 ID、车辆 track ID 一对一匹配起点；各节点共 1,802 辆。prefix 为 A/B 共用。C_v4 的 200K 参考另外保存在 CSV。", "",
      "### 到达与事故", "", *table(comparison,cols+[
       ("无事故到达","safe_rate","pct"),("到达","success_rate","pct"),("碰撞","collision_rate","pct"),("出界","offroad_rate","pct"),
       ("超时","timeout_rate","pct"),("DNF","dnf_rate","pct"),("目标外指定车安全","target_outside_safe_rate","pct"),
       ("全车圈外安全","outside_safe_rate","pct")]),"",
      f"总表采用车辆分母。指定车圈外 224 辆，全车圈外 {d.outside_n.iloc[0]} 辆。事故率为回合出现过该事件的比例。DNF 是无碰撞、无出界的未到达；所有未到达首生均以超时结束。", "",
      "### 通行、接近和停车", "", *table(comparison,cols+[
       ("均速 m/s","mean_speed_mps",".2f"),("完成度","route_completion","pct"),("总路程 km","total_distance_km",".1f"),
       ("末端余距 m","end_goal_distance_m",".1f"),("进 3m","enter_3m_rate","pct"),("进入后到达","success_rate_given_enter","pct"),
       ("2–3m超时数","n_timeout_2_3m","int"),("静止>3s","stationary_gt_3s_rate","pct"),("静止≥3s","stationary_ge_3s_rate","pct"),
       ("静止帧比","stationary_frame_rate","pct")]),"",
      "均速先在车内按帧平均，再对车辆等权。进入 3 m 包括初始即在圈内；进入后到达的分母为各自策略曾在 3 m 内的车辆。CSV 另含圈外起步车辆的进入率和条件到达率。静止为速度低于 0.5 m/s，持续时间按连续帧计。静止帧比以全部实际首生帧为分母。", "",
      "### 单位里程事件及原生、DDR 回报", "", *table(comparison,cols+[
       ("碰撞事件/km","collisions_per_km",".2f"),("出界事件/km","offroads_per_km",".2f"),
       ("DDR-v3","ddr_v3_return",".3f"),("原生回报","native_return",".3f")]),"",
      "### 低速行为与控制代理", "",
      *table(p[(p.cohort=="timeout") & p.node.ne("C_v4 200K")],cols+[
       ("超时总数","n","int"),("低速起步全程静止","always_low_from_slow_start_n","int"),("低速起步≥90%静止","near_stationary_from_slow_start_n","int"),
       ("低速巡航代理","low_cruise_proxy_n","int"),("终点前停车代理","near_endpoint_stop_proxy_n","int"),
       ("始终未进3m","never_entered_3m_n","int"),("平均绝对纵向 jerk","abs_jerk_mps3",".2f"),
       ("平均绝对转角变化 rad","abs_delta_steer_rad",".3f")]),"",
      "上述计数是超时车中的非互斥子集。起步速度使用原生 reset 的 vx、vy；低速起步为 <0.5 m/s，全程静止要求全程每帧 <0.5 m/s。第二列宽松代理要求至少 90% 帧静止，两者均要求回合≥3秒。低速巡航代理要求本车全程均速 [0.5,3) m/s 且静止帧 <10%。终点前停车代理要求圈外起步、距目标 2–3 m 超时、曾在 3 m 内速度 <1 m/s 累计≥1s；未记录该 1s 是否连续或紧邻最后一帧。控制指标按实际车辆帧加权；累计量没有逐帧动作符号与顺序，无法直接确认油门/转向饱和、动作交替震荡或控制崩溃。", "",
      "### 每类结局的 DDR-v3 分量", "",
      "以完整首生为单位，表中每个数是原始带符号分量在车内逐帧求和后，对同一结局车辆等权平均。到达组包括带事故到达。无事故超时与事故超时互斥。CSV 另存每组每帧均值、正回报比例、无目标奖励的净回报，以及核对分量和的最大误差。", ""]
    rr=r[r.node.isin(["C_v4 100K","prefix 100K","B 300K"])].copy();rr["outcome_text"]=rr.outcome.map(NAMES)
    lines+=table(rr,cols+[("结局","outcome_text","label"),("车辆数","n","int"),("均速","mean_speed_mps",".2f"),
              ("drive","drive",".3f"),("flow","flow",".3f"),("goal","goal",".3f"),("risk","risk",".3f"),
              ("speed","speed",".3f"),("comfort","comfort",".3f"),("碰撞事件","collision_event",".3f"),
              ("出界事件","offroad_event",".3f"),("DDR-v3","mean_ddr",".3f")])
    lines+=["",*describe(d,r,p),"","结果只纳入已经写完逐车 CSV 和汇总 JSON 的节点。", ""]
    if paired is not None:
        lost=paired[paired.group.eq("safe_goal_to_clean_timeout")].iloc[0]
        lines+=["### 同车结局翻转", "",
            f"公共 100K 无事故到达、B 300K 无事故超时的同一批 {int(lost.n)} 辆车中，平均 DDR-v3 从 {lost.ddr_v3_return_prefix100k:.3f} 降至 {lost.ddr_v3_return_B300k:.3f}，仅 {int(lost.reward_improved_n)} 辆在退化后拿到更高回报。均速 {lost.average_speed_prefix100k:.2f} → {lost.average_speed_B300k:.2f} m/s，平均风险惩罚 {lost.component_risk_prefix100k:.3f} → {lost.component_risk_B300k:.3f}。该同车对照支持中间奖励会在未到达时累积，但不支持这批慢行超时车辆普遍靠规避风险获得更高累计奖励。两轮的同图交通由各自权重共同控制，未做单动作因果干预。",""]
    if "B 300K" in p.node.values:
        q=p[(p.node=="B 300K")&(p.cohort=="timeout")].iloc[0]
        lines += [f"B 300K 有 {int(q.n)} 辆超时，其中 {int(q.never_entered_3m_n)} 辆从未进入 3 m。仅 {int(q.always_low_from_slow_start_n)} 辆满足从低速起步且全程静止；{int(q.near_endpoint_stop_proxy_n)} 辆满足近终点低速超时代理。多数超时车辆未进入终点邻域，起点完全不动或只在终点前停住都解释不了大多数失败。",""]
    (OUT/"behavior.md").write_text("\n".join(lines))
    print("Complete nodes:",", ".join(d.node),flush=True)

if __name__ == "__main__":
    main()
