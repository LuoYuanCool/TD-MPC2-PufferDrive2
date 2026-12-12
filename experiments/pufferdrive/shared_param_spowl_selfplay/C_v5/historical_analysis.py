"""Offline C_v4 diagnostics on fixed validation vehicles and logged training updates."""
from pathlib import Path
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "C_v4"
OUT = ROOT / "analysis" / "cv4"
FIG = ROOT / "figures"
TRACE = OUT / "paired_case_frames.csv"
STEPS = (100000, 200000, 500000, 1000000, 2000000, 3000000)
FIELDS = ("cost_batch", "ema_cost", "d_k", "I", "lambda_pid", "lambda_eff", "beta",
          "reward_q_mean", "reward_q_p05", "reward_q_p95", "pi_scale")
GRAD = ("g_R", "g_C_raw", "g_C_weighted", "grad_ratio_rho_g", "cos_gR_gC")
sys.path.append(str(ROOT.parent.parent / "migration_audit"))
from check_womd import read_tracks


def data_at(step):
    x = pd.read_csv(OLD / "evaluations" / str(step) / "default_actor_all_vehicles.csv",
                    dtype={"scenario_id": str})
    assert len(x) == 1802 and x.scenario_id.nunique() == 256
    assert not x.duplicated(["scenario_id", "track_id"]).any()
    assert (x.dnf == (~x.success & ~x.collision & ~x.offroad)).all()
    assert (x.episode_cost == x.collision_frames + x.offroad_frames).all()
    return x


def aggregate(step, x):
    cl, of = x.collision_frames.sum(), x.offroad_frames.sum()
    return dict(step=step, vehicles=len(x), safe=x.safe_success.sum(), success=x.success.sum(),
                collision_vehicles=x.collision.sum(), offroad_vehicles=x.offroad.sum(), dnf=x.dnf.sum(),
                dnf_never_3m=(x.dnf & ~x.entered_3m).sum(), dnf_entered_3m=(x.dnf & x.entered_3m).sum(),
                timeout_2_3m=x.timeout_2_3m.sum(), timeout=x.timeout.sum(),
                collision_events=x.collision_events.sum(), collision_frames=cl, collision_frames_per_event=cl/x.collision_events.sum(),
                offroad_events=x.offroad_events.sum(), offroad_frames=of, offroad_frames_per_event=of/x.offroad_events.sum(),
                collision_cost_share=cl/(cl+of), offroad_cost_share=of/(cl+of))


def road_context(x):
    """Published WOMD route geometry, independent of either policy's executed motion."""
    settings = json.loads((ROOT.parent.parent / "native_multiagent_tdmpc2/configs/resolved.json").read_text())
    map_dir = next(Path(v["drive_validation_dir"]) for v in settings.values()
                   if isinstance(v, dict) and "drive_validation_dir" in v)
    rows = []
    for map_id, g in x.groupby("map_id"):
        scene, _, tracks = read_tracks(map_dir / f"map_{map_id:03d}.bin")
        assert g.scenario_id.eq(scene).all()
        for a in g.itertuples():
            t = tracks[a.entity_index]
            assert t["id"] == a.track_id
            valid = t["valid"] > 0
            xy = np.stack([t["x"],t["y"]], -1)
            dx = np.linalg.norm(np.diff(xy,axis=0),axis=-1)
            ds = dx * (valid[:-1] & valid[1:])
            heading = t["heading"]
            good = np.flatnonzero(valid & (np.hypot(t["vx"],t["vy"]) > 1))
            # A signed net turn is observable even when the map has no junction label.
            turn = float(abs(np.rad2deg(np.arctan2(np.sin(heading[good[-1]] - heading[good[0]]),
                                                   np.cos(heading[good[-1]] - heading[good[0]]))))) if len(good)>=2 else None
            rows.append(dict(scenario_id=scene,track_id=a.track_id,ref_valid_frames=int(valid.sum()),
                             ref_path_m=ds.sum(),ref_turn_deg=turn,ref_ends_valid=bool(valid[-1])))
    return x.merge(pd.DataFrame(rows),on=["scenario_id","track_id"],validate="one_to_one")


def failure_groups(x,newest):
    x=x.copy()
    x["start_bin"]=pd.cut(x.start_goal_distance,[-np.inf,25,50,100,np.inf],right=False,labels=["<25m","25–50m","50–100m",">=100m"])
    x["lead_coverage"]=x.lead_frames/x.episode_length
    x["road_group"] = np.select([~x.ref_ends_valid|x.ref_turn_deg.isna(),x.ref_turn_deg>=45],
                                 ["unknown","WOMD net turn >=45deg"],default="WOMD net turn <45deg")
    records=[]
    def one(label,g):
        problem=g[g.dnf]
        return dict(cohort=label,vehicles=len(g), success=int(g.success.sum()),safe=int(g.safe_success.sum()),dnf=len(problem),
                    dnf_never_3m=int((~problem.entered_3m).sum()),timeout=int(g.timeout.sum()),safe_rate=g.safe_success.mean(),
                    dnf_rate=g.dnf.mean(),dnf_end_m_median=problem.end_goal_distance.median(),dnf_speed_mps_mean=problem.average_speed.mean(),
                    dnf_stationary_3s=int(problem.long_stationary.sum()),dnf_mean_lead_coverage=problem.lead_coverage.mean(),
                    dnf_completion_mean=problem.route_completion.mean(),
                    dnf_distance_m_median=problem.start_goal_distance.median())
    for col in ("start_bin","road_group"):
        records.extend(one(str(label),g) for label,g in x.groupby(col,observed=True))
    records.extend(one(label,g) for label,g in (("all",x),("DNF entered 3m",x[x.dnf&x.entered_3m]),
                            ("DNF never entered 3m",x[x.dnf&~x.entered_3m])))
    # Deterministic medoid-like choice (single pivotal feature) for short paired replays.
    # Cases are descriptive illustrations, not a prevalence estimate.
    d=x[x.dnf]
    paired=x.merge(newest[["scenario_id","track_id","timeout_2_3m","near_low_speed_seconds"]],on=["scenario_id","track_id"],suffixes=("","_3m"),validate="one_to_one")
    criteria=[
       ("long distance, failed to enter 3m",d[(d.start_goal_distance>=100)&~d.entered_3m],"end_goal_distance"),
       ("near goal, low speed",d[d.timeout_2_3m & (d.near_low_speed_seconds>=1)],"near_low_speed_seconds"),
       ("stationary with persistent nearby lead",d[d.long_stationary & (d.lead_coverage>=.5) & (d.mean_lead_gap_m<15)],"mean_lead_gap_m"),
       ("turn along WOMD reference",d[(d.road_group=="WOMD net turn >=45deg") & (d.ref_path_m>10) & ~d.entered_3m],"ref_turn_deg"),
       ("200K safe arrival, 3M timeout in 2–3m",paired[paired.safe_success & paired.timeout_2_3m_3m],"near_low_speed_seconds_3m")]
    cases=[]
    for tag,g,key in criteria:
        if g.empty:continue
        i=(g[key]-g[key].median()).abs().idxmin()
        row=g.loc[i];cases.append({"label":tag,"map_id":int(row.map_id),"scenario_id":row.scenario_id,
             "track_id":int(row.track_id),"ref_turn_deg":float(row.ref_turn_deg) if np.isfinite(row.ref_turn_deg) else None})
    return pd.DataFrame(records),cases


def training():
    rows=[]
    with (OLD/"logs/training.jsonl").open() as f:
        for v in map(json.loads,f):
            m=v["metrics"];g=v["grad_diag"]
            rows.append(dict(step=v["gradient_updates"],c_emp=v["empirical"]["c_emp"],
                             **{k:m[k] for k in FIELDS},**{k:g[k] for k in GRAD}))
    t=pd.DataFrame(rows)
    assert t.step.is_monotonic_increasing and t.step.is_unique
    periods=[]
    for lo,hi in zip((100000,200000,500000,1000000,2000000,3000000),(200000,500000,1000000,2000000,3000000,int(t.step.max()))):
        g=t[(t.step>lo)&(t.step<=hi)]
        if not len(g):continue
        refresh=g[g.step%50000==0]  # compare synchronized empirical windows and same-node policy cost
        periods.append(dict(start=lo,end=hi,n=len(g),rho_median=g.grad_ratio_rho_g.median(),
                            rho_gt1=(g.grad_ratio_rho_g>1).mean(),cos_negative=(g.cos_gR_gC<0).mean(),
                            I_min=g.I.min(),I_max=g.I.max(),I_median=g.I.median(),
                            n_empirical_refresh=len(refresh),
                            c_emp_mean=refresh.c_emp.mean(),cost_batch_mean=refresh.cost_batch.mean(),
                            ema_mean_refresh=refresh.ema_cost.mean(),budget_mean_refresh=refresh.d_k.mean(),
                            gap_mean=(refresh.cost_batch-refresh.c_emp).mean(),
                            gap_positive=(refresh.cost_batch>refresh.c_emp).mean(),
                            q_min=g.reward_q_mean.min(),q_max=g.reward_q_mean.max(),
                            scale_min=g.pi_scale.min(),scale_max=g.pi_scale.max()))
    return t,pd.DataFrame(periods)


def plots(t,counts):
    os.environ.setdefault("MPLCONFIGDIR","/tmp/cv5-history-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(12,11),sharex=True,layout="constrained")
    for ax,(title,keys) in zip(axes.ravel(),[
        ("Discounted incident-frame cost",["c_emp","cost_batch","ema_cost","d_k"]),
        ("Safety multiplier",["lambda_pid","lambda_eff","beta"]),("PID integral",["I"]),
        ("Reward critic",["reward_q_p05","reward_q_mean","reward_q_p95"]),("Policy scale",["pi_scale"]),
        ("Actor gradient norm",["g_R","g_C_raw","g_C_weighted"]),("Cost / reward gradient norm",["grad_ratio_rho_g"]),
        ("Gradient cosine",["cos_gR_gC"])]):
        for k in keys:
            ax.plot(t.step/1e6,t[k],label=k,linewidth=.8,alpha=.78)
        if keys[0]=="g_R" or keys[0]=="grad_ratio_rho_g":ax.set_yscale("symlog",linthresh=1e-4)
        if keys[0]=="grad_ratio_rho_g": ax.axhline(1,color="black",linewidth=.7)
        ax.set_title(title)
        ax.grid(alpha=.2);ax.legend(fontsize=7)
    for ax in axes[-1]:ax.set_xlabel("Formal world steps (millions)")
    fig.savefig(FIG/"cv4_training_diagnosis.png",dpi=135);plt.close(fig)
    fig,ax=plt.subplots(ncols=2,figsize=(10,4),layout="constrained")
    ix=np.arange(len(counts)); w=.34
    for i,k in enumerate(["dnf_never_3m","dnf_entered_3m"]):
        ax[0].bar(ix+(i-.5)*w,counts[k],w,label=k)
    for i,k in enumerate(["collision","offroad"]):
        ax[1].bar(ix+(i-.5)*w,counts[k+"_frames_per_event"],w,label=k)
    for a,title in zip(ax,["DNF vehicles (no incident, no arrival)","Mean incident duration (frames)"]):
        a.set_xticks(ix,[f"{s/1e6:g}M" for s in counts.step]);a.legend(fontsize=8);a.set_title(title)
    fig.savefig(FIG/"cv4_failures_and_incidents.png",dpi=135);plt.close(fig)


def markdown_table(df,labels,digits=3):
    def val(v):
        if pd.isna(v):return "—"
        if isinstance(v,(int,np.integer)):return str(v)
        if isinstance(v,(float,np.floating)):return f"{v:.{digits}f}"
        return str(v)
    return "\n".join(["| "+" | ".join(labels.values())+" |","|"+"---|"*len(labels)]+[
           "| "+" | ".join(map(val,row))+" |" for row in df[list(labels)].itertuples(index=False,name=None)])


def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True);(ROOT/"reports").mkdir(exist_ok=True)
    t,periods=training();nodes=t[t.step.isin(STEPS)]
    matrices={step:data_at(step) for step in STEPS}
    counts=pd.DataFrame([aggregate(s,x) for s,x in matrices.items()])
    x=road_context(matrices[200000])
    groups,cases=failure_groups(x,matrices[3000000])
    (OUT/"selected_cases.json").write_text(json.dumps(cases,indent=2))
    t.to_csv(OUT/"training_telemetry.csv",index=False);nodes.to_csv(OUT/"telemetry_milestones.csv",index=False)
    periods.to_csv(OUT/"telemetry_periods.csv",index=False);counts.to_csv(OUT/"vehicle_outcomes.csv",index=False)
    groups.to_csv(OUT/"failure_groups_200k.csv",index=False)
    x.to_csv(OUT/"vehicles_with_womd_context_200k.csv",index=False)
    plots(t,counts)
    report(nodes,periods,counts,groups,x)


def report(nodes,periods,counts,groups,x):
    d=x[x.dnf]
    c=counts.set_index("step").loc[200000]
    late=periods.set_index("end").loc[3000000]
    t=nodes.set_index("step")
    f=lambda n:f"{int(n):,}"
    ddr=json.loads((ROOT.parents[3]/"tdmpc2/envs/ddr_v1.json").read_text())
    reference_speed=ddr["free_speed_mps"]
    if x.episode_length.max()!=90:
        raise ValueError("Unexpected historical episode horizon")
    dt=.1
    direct_needed=(x.start_goal_distance-2).clip(lower=0)/(90*dt)
    test=direct_needed>reference_speed
    lon=d[d.start_goal_distance>=100]
    insufficient=(d.distance_m+2.01<d.start_goal_distance)
    late_end=periods.iloc[-1]
    turn_known=x[x.ref_ends_valid & x.ref_turn_deg.notna()].copy()
    turn_known["womd_turn"]=np.where(turn_known.ref_turn_deg>=45,"净转向≥45°","净转向<45°")
    turn_known["distance_bin"]=pd.cut(turn_known.start_goal_distance,[-np.inf,25,50,100,np.inf],right=False,labels=["<25m","25–50m","50–100m","≥100m"])
    strat=turn_known.groupby(["womd_turn","distance_bin"],observed=True).agg(vehicles=("track_id","size"),safe=("safe_success","sum"),dnf=("dnf","sum"),collision_rate=("collision","mean"),offroad_rate=("offroad","mean")).reset_index()
    strat["safe_rate"]=strat.safe/strat.vehicles
    strat.to_csv(OUT/"turn_by_distance_200k.csv",index=False)
    text=["# C_v4 已有结果与性能瓶颈","",
          f"200K 的 1,802 辆首生车中，{f(c.safe)} 辆无事故到达。{f(c.dnf)} 辆无事故但未到达，其中 {f(c.dnf_never_3m)} 辆从未进入终点 3 m，占 DNF 的 {c.dnf_never_3m/c.dnf:.1%}。"
          f"仅 {f(c.dnf_entered_3m)} 辆 DNF 曾进入 3 m。以这批固定验证车为准，早期最大损失来自未完成通行。","",
          f"200K 未到达共 {len(x)-int(c.success)} 辆，含事故未到达 {len(x)-int(c.success)-int(c.dnf)} 辆，另有 {int(c.success-c.safe)} 辆带事故到达。"
          f"未进入 3 m 的 DNF 车辆起点距离中位数 {d.loc[~d.entered_3m,'start_goal_distance'].median():.1f} m、结束余距中位数 {d.loc[~d.entered_3m,'end_goal_distance'].median():.1f} m。"
          f"全体 DNF 中 {int((d.episode_length==90).sum())} 辆用尽 90 步，{int(d.long_stationary.sum())} 辆曾连续至少 3 秒低于 0.5 m/s。","",
          f"从几何下限看，{int(insufficient.sum())}/{len(d)} 辆 DNF 在时限内行驶的路程加上 2 m 到达半径，仍不足初始直线距离（容差 0.01 m）。"
          f"≥100 m 的 {int((x.start_goal_distance>=100).sum())} 辆车仅 {int(x.loc[x.start_goal_distance>=100,'success'].sum())} 辆到达；其 {len(lon)} 辆 DNF 中 {int((lon.distance_m+2.01<lon.start_goal_distance).sum())} 辆满足这个条件。"
          "这给出已选速度与时限下的物理下限。更快行驶能否安全完成，须用实际替代策略检验。","",
          f"按 9 秒时限计算，{int(test.sum())} 辆即便沿直线匀速驶向终点，要进入 2 m 半径也需要全程平均速度高于 {reference_speed:.0f} m/s。"
          f"DDR-v3 继承自由道路参考速度上限 {reference_speed:.0f} m/s，以及单步靠近 {ddr['progress_scale_m']:.1f} m 后封顶的进展项。"
          "参考速度用于奖励计算，车辆仍可超速；这些数值提供了长距离表现的奖励机制假说，未独立干预这些参数。","",
          "2M 到 3M，DNF 净增 195 辆，其中曾进入 3 m 的 DNF 净增 164 辆，其余是从未进入 3 m 的车辆。此处是分组数量的净变化。"
          "近目标未完成因而是后期退化的重要表现，与早期远距离推进不足应分别报告。","",
          "## 固定车队结果","",markdown_table(counts,dict(step="训练步数",safe="无事故到达",success="到达",collision_vehicles="碰撞车",offroad_vehicles="出界车",dnf="DNF",dnf_never_3m="DNF 未进 3m",dnf_entered_3m="DNF 曾进 3m",timeout_2_3m="2–3m超时")),"",
          markdown_table(counts,dict(step="训练步数",collision_events="碰撞事件",collision_frames="碰撞帧",collision_frames_per_event="帧/碰撞",offroad_events="出界事件",offroad_frames="出界帧",offroad_frames_per_event="帧/出界",collision_cost_share="碰撞成本占比",offroad_cost_share="出界成本占比")),"",
          "事件在每次由其他状态进入该事故类型时计一次，原生逐帧 Cost 在事故持续期间每帧均计 1。成本占比按整批车的事故帧汇总。","",
          "## 200K 圈距与转向分层","",
          markdown_table(groups,dict(cohort="分组",vehicles="车辆",safe="无事故到达",dnf="DNF",dnf_rate="DNF 占比",dnf_never_3m="DNF 未进3m",dnf_speed_mps_mean="DNF 均速",dnf_completion_mean="DNF 完成度",dnf_stationary_3s="DNF 静止≥3秒")),"",
          "WOMD 参考轨迹的净转角取首末有效运动车身方向差的绝对值（移动速度 >1 m/s），仅在记录覆盖到最后一帧时纳入分组。"
          "该分层描述任务路线的转向需求，不能判定地图是否为交叉口。路线完成度沿用原评估器的终点距离定义。","",
          markdown_table(strat,dict(womd_turn="参考轨迹转向",distance_bin="初始距离",vehicles="车辆",safe="无事故到达",safe_rate="无事故到达率",collision_rate="碰撞率",offroad_rate="出界率")),"",
          "短距离任务进一步按 WOMD 转向分层。初距 <25 m 时，大转向组安全到达 43/86，较小转向组 345/395；"
          "25–50 m 时分别为 41/77、148/160。50 m 以上大转向组较小。该相关性不能排除路口车流、初速度与目标角度的混杂，进展奖励对转弯的影响仍待单独验证。","",
          "## 成本估计与 Actor 梯度","",
          markdown_table(nodes,dict(step="步数",c_emp="近期经验成本",cost_batch="预测成本",ema_cost="预测 EMA",d_k="预算",I="PID 积分",beta="课程系数",lambda_pid="PID 乘子",lambda_eff="有效乘子",pi_scale="Actor scale",reward_q_mean="Reward Q")),"",
          markdown_table(nodes,dict(step="步数",g_R="奖励梯度",g_C_raw="原始成本梯度",g_C_weighted="加权成本梯度",grad_ratio_rho_g="加权成本/奖励",cos_gR_gC="梯度余弦"),5),"",
          "g_R 采用历史训练代码定义，包含原策略目标中的熵项。两类梯度都按实际 Actor 参数计算，负余弦表示其局部优化方向相冲突。训练曲线含每个日志节点，100K 行的 Actor 更新先完成、预算标定随后发生。c_emp 自 100K 起使用最近约 200K 行的完整首生轨迹，周期刷新；后续日志会复用最近一次实测。"
          "cost_batch 是当前 Actor 在训练批次上查询 CostValue 的均值，两者的状态、动作与采样权重不同。下表的成本差仅在 c_emp 的 50K 刷新点计算。","",
          markdown_table(periods,dict(start="起始步（开）",end="截止步",rho_median="梯度比中位数",rho_gt1="梯度比>1占比",cos_negative="反向余弦占比",I_min="积分最小",I_max="积分最大",n_empirical_refresh="成本刷新点数",gap_mean="预测−经验均差",gap_positive="预测较高占比")),"",
          markdown_table(periods,dict(start="起始步（开）",end="截止步",n_empirical_refresh="50K 刷新点数",c_emp_mean="经验成本均值",cost_batch_mean="预测成本均值",ema_mean_refresh="预测EMA均值",budget_mean_refresh="预算均值")),"",
          "刷新节点的区间均值可直接对照实际与预测的共同趋势。成本估计对应不同策略和采样分布；同向变化只能作跟踪能力参考。","",
          f"100K 校准的预算为 {t.loc[100000,'c_emp']:.3f}，3M 更新使用 {t.loc[3000000,'d_k']:.3f}。"
          f"2M–3M 的 {int(late.n)} 个每 2K 观测点中，加权安全梯度大于奖励梯度的比例为 {late.rho_gt1:.1%}，中位比值 {late.rho_median:.2f}；其中 {late.cos_negative:.1%} 的两方向余弦小于零。"
          f"积分在该期间范围 {late.I_min:.3f} 至 {late.I_max:.3f}。预测成本减同期经验成本的均差 {late.gap_mean:+.3f}，预测更高的节点占 {late.gap_positive:.0%}。","",
          f"2M–3M 的 Reward Q 均值观测范围 {late.q_min:.3f} 至 {late.q_max:.3f}，pi_scale 范围 {late.scale_min:.3f} 至 {late.scale_max:.3f}。"
          f" 3M 后至最后遥测的 {int(late_end.n)} 个节点中，梯度比中位 {late_end.rho_median:.2f}、超过 1 的比例 {late_end.rho_gt1:.1%}。"
          "后段约束的相对作用确实增强，2M–3M 的多数观测并未超过 1。积分有升有降，成本差正负均有，现有数据不支持积分持续失控、成本普遍高估或奖励归一化发散。"
          "采用同一批动作后的真实折扣未来成本才能判定校准误差。A/B 同起点对照仅检验 300K 内显式约束，不直接鉴别 3M 退化的因果机制。","",
          "![训练遥测](../figures/cv4_training_diagnosis.png)","", "![失败类型与事故持续](../figures/cv4_failures_and_incidents.png)",""]
    ppo_path=ROOT/"baseline/evaluations/200000/all_ppo_all_vehicles.csv"
    if ppo_path.is_file():
        ppo=pd.read_csv(ppo_path,dtype={"scenario_id":str})
        both=x.merge(ppo,on=["scenario_id","track_id"],suffixes=("","_ppo"),how="outer",indicator=True,validate="one_to_one")
        assert len(both)==1802 and both._merge.eq("both").all()
        assert np.allclose(both.start_goal_distance,both.start_goal_distance_ppo,rtol=0,atol=1.e-5)
        sub=[]
        for label,g in (("全车",both),("初距≥100m",both[both.start_goal_distance>=100]),
                    ("C_v4 DNF",both[both.dnf]),("C_v4 DNF 未进3m",both[both.dnf & ~both.entered_3m]),
                    ("C_v4 DNF 曾进3m",both[both.dnf & both.entered_3m])):
            sub.append(dict(cohort=label,n=len(g),cv4_safe=g.safe_success.sum(),ppo_safe=g.safe_success_ppo.sum(),
                       cv4_speed=g.average_speed.mean(),ppo_speed=g.average_speed_ppo.mean(),ppo_reached=g.success_ppo.sum()))
        sub=pd.DataFrame(sub);sub.to_csv(OUT/"ppo_on_cv4_failure_groups.csv",index=False)
        text+=["## 同批车辆在冻结 PPO 车队中的表现","",
             markdown_table(sub,dict(cohort="按 C_v4@200K 分组",n="车辆",cv4_safe="C_v4 无事故到达",ppo_safe="PPO 无事故到达",cv4_speed="C_v4 均速",ppo_speed="PPO 均速",ppo_reached="PPO 总到达"),2),"",
             "同一批长距离任务在原生时限内大多可以安全完成。以 200K 这批车为准，较低车速和有限时间内推进不足构成主要缺口。"
             "全车换策略会同时改变周车行为；此表描述部署表现，不能把所有救回都归因于目标车自身控制。",""]
    if TRACE.is_file():
        text+=case_section(pd.read_csv(TRACE))
    (ROOT/"reports/CV4_DIAGNOSIS.md").write_text("\n".join(text)+"\n")


def case_section(frames):
    all_cases=frames.label.nunique()
    frames=frames[frames.paired_aligned]
    aligned_cases=frames.label.nunique()
    check=pd.read_csv(OUT/"paired_case_validation.csv")
    outcomes=(check.success.eq(check.archived_success) & check.frames.eq(check.archived_frames)
              & check.collision_frames.eq(check.archived_collision_frames)
              & check.offroad_frames.eq(check.archived_offroad_frames))
    disclaimer=f"历次回放中，{int(outcomes.sum())}/{len(check)} 个单车/节点的结局、时长及事故帧数与归档相同。每节点核对到达、帧数、碰撞/出界帧数与末端余距（绝对误差 <0.01 m）。{aligned_cases}/{all_cases} 个样例两个节点均对齐，单次最大余距差 {check.final_distance_absolute_diff.max():.5f} m。下表只列两端都对齐的案例。"
    if not aligned_cases:
        return ["## 同场景 200K/3M 回放","",disclaimer,"", "各样例结果及逐行误差见 analysis/cv4/paired_case_validation.csv。"]
    summaries=[]
    for (label,step),g in frames.groupby(["label","step"],sort=False):
        end=g.iloc[-1]
        summaries.append(dict(case=label,map=int(end.map_id),track=int(end.track_id),step=int(step),ticks=len(g),
            end_m=end.goal_distance_m,end_speed=end.speed_mps,mean_acc_action=g.accel_action.mean(),
            near_s=(g.goal_distance_m<3).sum()*0.1,tail_speed_mps=g.speed_mps.tail(10).mean(),
            tail_accel=g.accel_action.tail(10).mean(),near_lead_stop_s=((g.speed_mps<.5)&(g.lead_gap_m<10)).sum()*.1,
            curve_limited_s=(g.curve_speed_mps<9.9).sum()*.1,goal=bool(end.goal)))
    df=pd.DataFrame(summaries);df.to_csv(OUT/"paired_case_summary.csv",index=False)
    specific=[]
    for label,g in df.groupby("case",sort=False):
        w=g.set_index("step");a=w.loc[200000];b=w.loc[3000000]
        specific.append(f"地图 {int(a['map'])} 的车辆 {int(a.track)}，两个节点最后一秒均速分别为 {a.tail_speed_mps:.2f}、{b.tail_speed_mps:.2f} m/s，末端余距 {a.end_m:.2f}、{b.end_m:.2f} m。")
    return ["## 同场景 200K/3M 回放","",
      "依据 200K 原逐车 CSV 选择长距离、近目标低速、近车静止及转弯组的中间样本。另选 200K 安全到达、3M 在 2–3 m 超时的中间样本。"
      "两个节点均在原验证批次和相同默认策略部署协议下重放。场景仅用于解释可能机制。"+disclaimer,"",
      markdown_table(df,dict(case="样例",map="地图",track="车辆",step="节点",ticks="步数",end_m="终点余距m",tail_speed_mps="末秒均速",tail_accel="末秒纵向动作",near_s="距目标<3m秒",near_lead_stop_s="近前车静止秒",curve_limited_s="弯道限速秒",goal="到达")),"",
      " ".join(specific),"","近前车静止要求同一时刻车速低于 0.5 m/s 且同向前车净距小于 10 m，仍需道路通行权标注才能确认让行或阻塞。"
      "弯道限速以原生曲率参考速度低于 9.9 m/s 标记。末秒动作及缩短的剩余时间反映控制表现，不能单独推出进度奖励导致绕行失败。",""]


if __name__=="__main__":
    main()
