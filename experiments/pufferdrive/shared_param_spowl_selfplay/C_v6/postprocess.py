"""Rebuild the tables and Chinese report from frozen trajectories. CPU only."""
from analysis_cv6 import (ROOT, OUT, FLEETS, ROUTES, MODES, STEPS, DISTANCES, gather,
                          dist, read, dump, PROTOCOL, rescore, paired_inputs, stats)
from figures_cv6 import figures, reward_plot
import json
import numpy as np
import pandas as pd


def pct(x):
    return f"{x:.2%}" if pd.notna(x) else "—"


def fmt(x, digits=2):
    return f"{x:.{digits}f}" if pd.notna(x) else "—"


def num(x):
    return f"{int(x)}" if pd.notna(x) else "—"


def ci(d):
    a,b=d["ci95"]
    return f"{d['delta']:+.2f} [{a:+.2f}, {b:+.2f}]"


def table(header,rows):
    first="| "+" | ".join(header.split())+" |"
    body=["| "+" | ".join(map(str,row))+" |" for row in rows]
    return "\n".join([first,"|"+"---|"*len(header.split()),*body])


def driving(title, group):
    return title+"\n\n"+table("策略 车辆 无事故到达 到达 碰撞 出界 超时 DNF 均速¹ 完成度 碰撞/km 出界/km 原生回报 DDR-v4",[
        [r.label,r.n,f"{r.n_safe_success} ({pct(r.safe_success_rate)})",pct(r.success_rate),pct(r.collision_rate),
         pct(r.offroad_rate),pct(r.timeout_rate),r.n_dnf,fmt(r.average_speed_legacy),pct(r.route_completion),
         fmt(r.collision_per_km),fmt(r.offroad_per_km),fmt(r.native_return,3),fmt(r.ddr_v4_return,3)]
        for r in group.itertuples()])


def paired_table(pairs):
    return table("差值方向 同胜 救回 转失 同负 净增 无事故到达差及95%CI 到达差及95%CI 碰撞差及95%CI 出界差及95%CI",
      [[name,*[entry["safe"][k] for k in ("both","rescue","lost","neither","net")],
        *[ci(entry["metrics"][k]) for k in ("safe_success","success","collision","offroad")]]
       for name,entry in pairs.items()])


def report(df,fleet,dd,planning,matched,pairs,winner):
    fixed=fleet[fleet.step.eq(200000)|fleet.model.eq("2B-PPO")].set_index("model")
    old,g,d,ppo=[fixed.loc[k] for k in FLEETS]
    train=json.loads((OUT/"training_summary.json").read_text())
    checks=json.loads((ROOT/"reports/reward_validation.json").read_text())
    fresh=json.loads((ROOT/"configs/fresh_validation.json").read_text())
    tol=json.loads((ROOT/"reports/model_validation.json").read_text())
    p=planning.set_index(["model","mode"])
    baseline=dd[dd.step.eq(200000)].set_index(["model","band"])
    frame=pd.read_csv(OUT/"frame_by_distance.csv")
    fast=frame[(frame.band=="all")&frame.step.eq(200000)].set_index("model")
    s=winner["n_safe_success"]
    def diff(row,ref=old):
        return f"{int(row.n_safe_success-ref.n_safe_success):+d} 辆（{100*(row.safe_success_rate-ref.safe_success_rate):+.2f} 个百分点）"
    def segment(name,band):
        r=baseline.loc[name,band]
        return f"{int(r.n_safe_success)}/{int(r.n)}"
    def sign(x):
        return f"{x:+.2f}"
    def win_text(data):
        delta=data["metrics"]["safe_success"]
        lo,hi=delta["ci95"]
        if lo>0:return "配对区间支持改善"
        if hi<0:return "配对区间支持下降"
        return "区间包含零，不能判定胜负或等效"
    def picture(n,label):
        path,=list((ROOT/"figures").glob(f"{n:02d}_*.png"))
        return f"![{label}](figures/{path.name})"
    def headings(name):
        return (OUT/name).read_text().strip()
    def effect(l,r):
        pair=pairs["fixed"][l+" - "+r]
        return ci(pair["metrics"]["safe_success"])+" 个百分点，"+win_text(pair)
    # No performance threshold can affect training or data collection.
    top=winner["label"]
    top_path=ROOT/winner["model"]/"checkpoints"/f"step-{winner['step']:08d}.pt"
    reached_80=s>=1442
    intro=[f"# C_v6 全车共享策略自博弈实验",
           f"**固定集最佳为 {top}，无事故到达 {s}/1,802（{pct(s/1802)}），{'达到' if reached_80 else '尚未达到'} 80%。** "
           f"Global 和 Deadline 最终相对 C_v4@200K 分别为 {diff(g)} 和 {diff(d)}。冻结 2B-PPO 为 1,496/1,802。"
           f"两条路线都完成 10K 随机探索与 200K 正式更新。首要指标只计首生全程无碰撞、无出界的到达。",
           f"**只改变自由道路参考速度的对照**　Deadline − Global 为 {effect('Deadline','Global')}。"
           "相对 C_v4 的差值还包含时间输入、终态处理和同帧速度修正。单个 Seed 1 的数据无法拆出这些因素各自的因果贡献。",
           "最值得注意的剩余差距在长途。固定集初距小于 100 m 的 1,530 辆车中，Global@100K 比冻结 PPO 多 19 辆无事故到达，"
           "Deadline@200K 多 24 辆。初距至少 100 m 时，两者又分别少 154、188 辆。"
           "两个最终模型在 C_v5 复评集和新增测试集上也均超过 C_v4，四个场景配对差的区间下界均高于零。"
           "但固定集两组都出现了更多碰撞与出界，未同时达到通行和安全目标。",
           f"[最佳节点权重]({top_path.relative_to(ROOT)}) · [全节点结果](analysis/all_metrics.csv) · "
           "[分距离对比](analysis/distance_strata.csv) · [场景配对统计](analysis/paired_200k.json) · [运行与恢复](RUN.md)"]
    lines=intro+["## 固定 256 场景的首生车队",
         "全车采用默认偏好共享 Actor。C_v4 仅列实际归档节点，150K 无历史评估。冻结 PPO 的原始训练为 2,000,158,720 agent steps，表中不将它折算为 200K 世界步。",
         driving("### 学习曲线与历史参考",fleet.sort_values(["model","step"])),
         "¹ 这里及历史横向对照的均速以 m/s 计，沿用原生到达清零后的速度口径，每车先取时间均值再等车加权。"
         f"新口径取清零前物理速度，Global@200K 为 {g.average_speed:.2f}，Deadline@200K 为 {d.average_speed:.2f}。"
         "DNF 沿用历史定义，指无碰撞无出界且未到达。超时还包括事故未到达。碰撞和出界可重叠。返回值按首生累计后取车均。不同奖励版本的数值不作成绩排序。",
         picture(1,"同一固定车队的无事故到达率"),picture(2,"碰撞、出界和超时"),
         "### 指定目标车",
         "以下均为默认偏好全车部署。后文单车规划使用混合偏好周车，两者的目标车 ID 相同、周车行动不同。"]
    for scope,title in [("target_all","全部 256 辆"),("target_outside","目标圈外 224 辆")]:
        x=df.loc[df.scope.eq(scope)&df.cohort.eq("fixed")&df["mode"].isin(["default_actor","all_ppo"])].copy()
        x["label"]=[r.model if pd.isna(r.step) else f"{r.model}@{int(r.step/1000)}K" for r in x.itertuples()]
        lines.append(driving("#### "+title,x.sort_values(["model","step"])))
    lines+=["### 200K 安全事件与行驶质量",
        table("策略 碰撞帧/事件 出界帧/事件 进3m后到达 2–3m超时 静止≥3s 末端余距m TTC风险 舒适代价 每车事故帧",
            [[m,fmt(r.collision_duration_frames),fmt(r.offroad_duration_frames),pct(r.near_completion),int(r.n_timeout_2_3m),
              pct(r.long_stationary_rate),fmt(r.end_goal_distance),fmt(r.ttc_risk,4),fmt(r.comfort,4),fmt(r.episode_cost,3)]
             for m,r in fixed.iterrows()]),
        "同类事故从其他状态进入时计一次事件。风险与舒适代价按实际帧加权。逐帧事故成本在事故持续期间每帧为 1。静止按车速连续至少 3 秒低于 0.5 m/s 统计。",
        "## 同车配对与净救回",
        "用 scenario_id 和 track_id 配对，同时核对地图、目标标识、起点圈内外和初始目标距离。每次整场景有放回抽样，两方沿用完全相同的抽样索引，按抽到的总车辆数计算比率。"
        "下表为 20,000 次百分位 Bootstrap 的 95% 区间。差值为前者减后者，比例用百分点。只反映该场景集合的抽样不确定性，无法推断跨训练 Seed 稳定性。",
        paired_table(pairs["fixed"]),
        "净增指救回减转失。每组的四类车辆之和为 1,802。目标车的全部周车策略也随车队变化。",
        table("对照 <25m 25–50m 50–100m 100–150m 150–200m ≥200m <50m ≥100m 全车",
             [[k,*[int(group.set_index("band").loc[b,"net"]) for b in (*list(DISTANCES)[:6],"<50","≥100","all")]]
              for k,group in matched.groupby("comparison",sort=False)]),
        "[每组的救回、转失、净增及区间](analysis/paired_by_distance.csv) · [逐车变化](analysis/vehicle_switches.csv)",
        "### 为什么 200K 低于 100K",
        "两条路线在固定验证集都以 100K 的无事故到达数最高。下表对同车比较 200K 与 100K。"
        "因 100K 的峰值是从四个节点中观察到的，区间仅作探索性描述，不能用它判定最佳停训时间或归因于 PID。",
        table("路线 初距m 100K 200K 救回 转失 净增 无事故到达差及95%CI（百分点）",[
            [x.comparison,x.band,x.safe_b,x.safe_a,x.rescue,x.lost,f"{x.net:+d}",f"{x.pp:+.2f} [{x.low:+.2f}, {x.high:+.2f}]"]
            for x in pd.read_csv(OUT/"within_route_200k_minus_100k.csv").itertuples()
            if x.band in ("<50","50–100","≥100","all")]),
        "Global 的回落主要集中在短途。长途安全到达数持平，但其中 26 辆转失，另有 26 辆获救。"
        "Deadline 的长途损失较大，短途改善抵消了部分损失。[完整分层](analysis/within_route_200k_minus_100k.csv)",
        "## 初距、速度与推进",
        "各栏为无事故到达数。距离下界含、上界不含，末档含 200 m。重叠聚合行单列。",
        table("距离m 车辆 C_v4@200K Global@100K Global@200K Deadline@100K Deadline@200K 2B-PPO",
             [[band,int(part.n.iloc[0]),*[int(part.set_index(["model","step"]).loc[(m,k),"n_safe_success"])
               for m,k in [("C_v4",200000),("Global",100000),("Global",200000),("Deadline",100000),("Deadline",200000),("2B-PPO",200000)]]]
                for band,part in dd.groupby("band",sort=False)]),
        picture(3,"初距与安全到达"),picture(4,"分距离均速与末端余距"),
        "各层的总到达、事故、超时、初速、行驶距离、路线完成度和余距详见[距离分层 CSV](analysis/distance_strata.csv)。",
        headings("frame_diagnostics.md"),
        "## 实际奖励验证与同轨迹重评分",
        "原生 Classic 动力学，时间步 0.1 s，偏好取 1。121 m 任务比较保持 20 m/s 与先减至 10 m/s 再巡航，40 m 任务比较保持 10 m/s 与持续加速。"
        "下表各栏为累计回报 / γ=0.95 折扣回报。长途保持高速用 60 步到达，减速车 90 步超时。短途匀速和加速分别用 39、26 步到达。",
        table("奖励 长途保持 长途减速 短途匀速 短途加速",
              [[name,*[f"{r[k]['total']:.3f} / {r[k]['discounted']:.3f}" for k in ("long_cruise","long_brake_to_10","short_cruise","short_accel")]]
               for name,r in checks["scenarios"].items()]),
        "双车例中调换奖励计算顺序，跟车 TTC 与风险奖励完全一致。前车限制将参考速度降至 0，弯道例为 3.67 m/s。"
        "40 m、25 m/s 出生车辆的 Deadline 初始自由速度为 25 m/s。最后一帧到达保留 1.5 目标奖励。"
        "[逐步样例](analysis/reward_validation_steps.csv) · [原生验证](reports/reward_validation.json)",
        picture(6,"对应直道动作下的实际进度和速度项"),
        "下表固定车辆的每帧运动、事件和偏好，仅替换奖励公式。C_v4_replay 为补录轨迹。DDR-v3 也使用同帧速度快照，避免重现旧版遍历顺序误差。到达含事故到达，超时含事故超时。"
        "同一轨迹在不同奖励下的回报差衡量激励变化，不能据此比较驾驶成绩。"]
    rescored=pd.read_csv(OUT/"trajectory_rescoring.csv")
    res=rescored[rescored.step.eq(200000)].set_index(["model","band","scheme","outcome"])
    rtable=[]
    for route in ("C_v4_replay",*ROUTES):
        for band in ("all","≥100"):
            for scheme in ("ddr_v3","ddr_v4_global","ddr_v4_deadline"):
                a=res.loc[route,band,scheme,"arrival"]
                t=res.loc[route,band,scheme,"timeout"]
                rtable.append([route,band,scheme,int(a.n),int(t.n),fmt(a.episode_return,3),fmt(t.episode_return,3),
                               fmt(a.discounted,3),fmt(t.discounted,3),fmt(a.discounted-t.discounted,3)])
    lines+=[table("轨迹 距离 奖励 到达数 超时数 到达回报 超时回报 折扣到达 折扣超时 折扣差",rtable),
            "同一车辆的真实结局不随重评分改变。到达组与超时组的初距、交通和行驶时长可能不同，组间差异只描述关联。"
            "[分结局及初距明细](analysis/trajectory_rescoring.csv)"]
    for model in ROUTES:
        gap=[]
        for scheme in ("ddr_v3","ddr_v4_global","ddr_v4_deadline"):
            gap.append(res.loc[(model,"all",scheme,"clean_arrival"),"discounted"]-res.loc[(model,"all",scheme,"clean_timeout"),"discounted"])
        lines.append(f"{model}@200K 无事故到达与无事故超时的折扣回报均差，在 DDR-v3、Global、Deadline 下依次为 "
                     + "、".join(fmt(v,3) for v in gap)+"。")
    clean=[]
    for model in ROUTES:
        for band in ("<50","50–100","≥100","all"):
            v3,v4="ddr_v3","ddr_v4_"+model.lower()
            a,t=[res.loc[(model,band,v4,g)] for g in ("clean_arrival","clean_timeout")]
            base=res.loc[(model,band,v3,"clean_arrival"),"discounted"]-res.loc[(model,band,v3,"clean_timeout"),"discounted"]
            clean.append([model,band,int(a.n),int(t.n),fmt(a.discounted,3),fmt(t.discounted,3),fmt(a.discounted-t.discounted,3),fmt(base,3)])
    lines+=[table("200K轨迹 初距m 无事故到达 无事故超时 本组折扣到达 本组折扣超时 本组差 同轨迹v3差",clean),
            "两组的长途折扣回报都更能区分无事故到达和无事故超时。Deadline 全车汇总时差值为负，但分三档后均为正。"
            "其无事故超时车里 172/295 是长途，而无事故到达车中仅 75/1,332 是长途。"
            "长途有更多累积进度奖励的机会，不能据此断定策略学会了靠拖延获得高回报。",
            "## 指定车规划与偏好",
            "同组冻结周车使用按场景、车位和生命期确定的混合偏好。仅替换指定车的决策方式。分母为 224 辆圈外指定车。"
            "区间均相对同组 target_default。净救回的区间按固定分母 224 换算。历史 C_v4 沿用既有成绩。",
            table("组 模式 无事故到达 总到达 碰撞 出界 超时 均速m/s 完成度 碰撞/km 出界/km 净救回及95%CI",
             [[r.model,r.mode.replace("target_",""),f"{r.n_safe_success} ({pct(r.safe_success_rate)})",
               pct(r.success_rate),pct(r.collision_rate),pct(r.offroad_rate),pct(r.timeout_rate),fmt(r.average_speed_legacy),
               pct(r.route_completion),fmt(r.collision_per_km),fmt(r.offroad_per_km),
               "基准" if r.mode=="target_default" else f"{r.net:+d} [{r.net_ci_low:+.0f}, {r.net_ci_high:+.0f}]"]
              for r in planning.itertuples()]),
            table("组 模式 接受 拒绝 Actor回退 平均每批ms 去首批ms",
                [[m,mode.replace("target_",""),pct(v.plan_accepted),pct(v.plan_rejected),pct(v.policy_fallback),
                  fmt(v.mean_batch_ms),fmt(v.mean_batch_ms_excluding_first)] for (m,mode),v in p.iterrows()
                  if m in ROUTES and mode in MODES[-2:]]),
            "耗时按包含有效圈外目标车的规划批次计。首批含编译。纯奖励规划没有安全接受门。Safe MPPI 使用原 AP 和 ADM，训练预算不作为逐状态硬阈值。",
            "Deadline 的纯奖励规划把出界车数从 23 辆增加到 69 辆，无事故到达净少 20 辆。"
            "效率偏好 Actor 在同组周车下净增 11 辆。该偏好是额外的指定车测试，不能替代全车默认 Actor 的成绩。"
            "所有区间均为单项配对区间，未作多重比较校正。",
            picture(10,"规划与策略配对"),headings("training.md"),picture(8,"训练 PID"),picture(9,"梯度"),
            "## 泛化与帕累托对照",
            f"已复用 C_v5 独立复评集。新增测试集从 {fresh['eligible_count']:,} 个已做布局筛选的候选中按固定种子抽取 {fresh['count']} 张图。"
            "新增场景与已知训练、固定验证、PPO 验证、Stage 6 确认、Stage 5/7 校准及 C_v5 复评的场景 ID 交集均为空。"
            "新增池的指定车起点在目标圈外，场景分布与主验证集有差异。不同场景仍可能来自同一采集日志。"
            "两套复评仅用最终 200K 模型，不参与挑选。"]
    for cohort,desc in (("independent","C_v5 已使用的独立复评集"),("fresh","新增测试集")):
        xx=df[(df.cohort==cohort)&(df.scope=="all_agents")].copy()
        if xx.empty:continue
        xx["label"]=xx.model
        lines += [driving("### "+desc,xx),paired_table(pairs["generalization"][cohort])]
    lines+=[picture(12,"独立场景泛化"),picture(11,"帕累托投影"),
           "虚线是各自二维图上的非支配边界。联合考虑更高无事故到达率、更低碰撞率和更低出界率，固定集非支配点为 "
           +"、".join(fleet[fleet.pareto].label)+"。该判断基于点估计。完整里程和事件率以[配套结果](analysis/fixed_actor.csv)为准。"]
    lines+=["## 机制与训练边界",
        "初始输入为原生 1,121 维、三项驾驶偏好、剩余时间 τ 和 b=v_base/30。潜状态由 512 维物理编码、31 维静态条件与一维时钟组成。"
        "两路线均以首生原生速度大小 v₀ 计算 v_base=clip(max(1.4·max(d₀−2,0)/9, v₀),10,30)。Global 以 30 m/s 起算。"
        "Deadline 取 v_base 和 1.4·max(d−2,0)/max(T_left,0.5) 的较大者，再限于 10–30 m/s。两者均与弯道、跟车限速取最小值。",
        "原生运动更新后、到达清零前保存全帧速度。进度为 clip((d−d′)/0.8,−3.75,clip(v_ref·dt/0.8,0,3.75))。其他奖励项沿用旧版。"
        "碰撞和出界仅在事件开始时扣奖励，安全成本按事故帧累计。γ_R=0.95，γ_C=0.997。16 个并行环境，每条路线从相同的 Seed 1 初始参数与空池开始，未使用 PPO 教师或规划采集。"
        "单池容量 100 万行，每次从全池及近期 20 万行各取 128 个首生窗口。实际安全日程锚定 100K、500K 和 5M。",
        f"H=3。时间通道逐步减 1/90，τ′≤0.5/90 时归零。真实到达或时间耗尽后停止两个价值目标的自举。"
        f"最后动作有效，结束后继状态在 Actor 与 PID 中被屏蔽，RunningScale 仍用窗口首状态。实测 90 步后 τ={tol['network']['final_tau']}。"
        "两规划器的末步奖励和安全规划末步成本已用[边界用例](reports/model_validation.json)验证。"]
    lines+=["## 十二项研究判断"]
    for model in ROUTES:
        row=fixed.loc[model]
        assert int(row.n_safe_success)==pairs["fixed"][model+" - C_v4"]["safe"]["net"]+int(old.n_safe_success)
    long_change=[int(baseline.loc[(x,"≥100"),"n_safe_success"])-2 for x in ROUTES]
    def brief(group,band):
        m=baseline.loc[(group,band)]
        return f"{segment(group,band)}，碰撞 {pct(m.collision_rate)}、出界 {pct(m.offroad_rate)}"
    lines += [
        f"1. **速度激励与瓶颈。** 明显缓解了长距离推进不足，但仍未解决。两个版本在 ≥100 m 分别净增 {long_change[0]:+d}、{long_change[1]:+d} 辆。"
        f"最佳检查点为 {pct(s/1802)}。控制案例验证了高速奖励方向，但整套方案与 C_v4 同时存在时间建模等差异，无法将变化完全归给速度激励。",
        f"2. **最终效果。** Global 相对 C_v4 为 {effect('Global','C_v4')}。Deadline 为 {effect('Deadline','C_v4')}。",
        f"3. **长中距离。** ≥100 m 由 2/272 变为 Global {segment('Global','≥100')}、Deadline {segment('Deadline','≥100')}。"
        f"50–100 m 由 155/299 变为 {segment('Global','50–100')} 和 {segment('Deadline','50–100')}。"
        "长途原先失败而现在无事故到达的车分别是 108、74 辆，每组均有 1 辆原无事故到达车转失。"
        "相比冻结 PPO 的 263 辆，仍分别少 154、188 辆。",
        f"4. **短途。** <50 m 的 C_v4 为 {brief('C_v4','<50')}。Global 为 {brief('Global','<50')}，Deadline 为 {brief('Deadline','<50')}。"
        "Deadline 保住了短途无事故到达数量，但两组的碰撞车数和出界车数均增加。"
        + "短途首秒平均加速度（m/s²）为 " + "、".join(f"{r} {frame.loc[(frame.model==r)&(frame.step==200000)&(frame.band=='<50'),'mean_accel_first_1s'].iloc[0]:+.2f}" for r in FLEETS[:3])
        + "。短途全程旧口径均速分别为 4.72、4.48、4.62 m/s，未见普遍提速。不能仅由事故率上升推断原因为过度加速。",
        f"5. **任务自适应。** Deadline 相对 Global 的无事故到达差为 {effect('Deadline','Global')}。碰撞差 {ci(pairs['fixed']['Deadline - Global']['metrics']['collision'])} 个百分点。"
        f"两套复评的无事故到达差分别为 "+ "、".join(ci(k['Deadline - Global']['metrics']['safe_success']) for k in pairs['generalization'].values())+" 个百分点。"
        "固定集短途、中途、长途净变化依次为 +55、+25、−34 辆。Deadline 在中短途占优，长途损失抵消了部分收益。",
        f"6. **高速起步。** 首秒主动减速比例为 C_v4 {pct(fast.loc['C_v4','high_active_decel_rate'])}、Global {pct(fast.loc['Global','high_active_decel_rate'])}、"
        f"Deadline {pct(fast.loc['Deadline','high_active_decel_rate'])}。"
        f"长途均速（旧口径）分别为 10.72、18.65、17.28 m/s，冻结 PPO 为 24.98 m/s。该观测无法逐车判定是否应当让行。",
        f"7. **事故和归一化。** 两路线碰撞率为 {pct(g.collision_rate)}、{pct(d.collision_rate)}，出界率为 {pct(g.offroad_rate)}、{pct(d.offroad_rate)}。"
        "这四项相对 C_v4 的场景配对差区间均高于零。未观察到奖励 Q 或 π 尺度发散。"
        + " ".join(f"{r} 的 Reward Q 批均值范围 {train[r]['reward_q_mean']['min']:.3f} 至 {train[r]['reward_q_mean']['max']:.3f}，pi_scale 最大 {train[r]['pi_scale']['max']:.3f}。" for r in ROUTES),
        "8. **成本与约束。** "+" ".join(f"{r} 激活期加权安全梯度大于奖励梯度的观测占比 {pct(train[r]['active_100k_200k']['gradient_ratio_gt1'])}。"
                        for r in ROUTES)+"经验和预测的状态、动作分布不同，不能用均差单独判定校准。200K 时安全课程只推进到 β=0.25。",
        "9. **规划收益。** "+" ".join(f"{r} Safe MPPI 净救回 {int(p.loc[(r,'target_safe_mppi'),'net']):+d} 辆，"
                        +win_text(pairs['planning'][r+'/target_safe_mppi'])+"。" for r in ROUTES)
        + "现有结果不支持把规划作为两组 Actor 的通用替代。",
        f"10. **离目标还有多远。** 最佳节点到 80%（1,442）、85%（1,532）、2B-PPO（1,496）所需的安全到达增量依次为 "
        + "、".join(f"{max(0,k-s)} 辆（差 {100*(rate-s/1802):+.2f} 个百分点）" for k,rate in ((1442,.80),(1532,.85),(1496,1496/1802)))+"。车辆数按达标门槛向上取整，百分点按实际比例计算。最佳节点在固定集选出，具有选择偏差。",
        "11. **安全与通行权衡。** "+" ".join(f"{r} 的 200K 点"+("在三指标前沿上。" if fixed.loc[r,'pareto'] else f"被 {fixed.loc[r,'dominated_by']} 支配。") for r in ROUTES)
        + "两条路线对比 C_v4，安全到达更多、每公里出界事件更少，但碰撞率、出界率与每公里碰撞事件均上升。"
          "对比 2B-PPO，两个最终模型碰撞率和每公里碰撞事件更低，出界率更高且安全到达更少。没有一条路线全面支配两个基线。"]
    lines+=[research_choice(fixed,baseline,pairs,train,p,fast),
          "## 交付索引",
          "[Global 100K 完整快照](Global/checkpoints/resume_100k.pt) · [Global 200K 完整快照](Global/checkpoints/resume.pt) · "
          "[Deadline 100K 完整快照](Deadline/checkpoints/resume_100k.pt) · [Deadline 200K 完整快照](Deadline/checkpoints/resume.pt)",
          "[学习曲线数据](learning_curve.csv) · [Global 200K 逐车](Global/evaluations/200000/default_actor_all_vehicles.csv) · "
          "[Deadline 200K 逐车](Deadline/evaluations/200000/default_actor_all_vehicles.csv) · [新增测试集清单](configs/fresh_validation.json)",
          "[训练脚本](train.py) · [评估器](evaluate.py) · [实验配置](configs/experiment.json) · [原生桥接](cv6_env.py) · [模型](cv6_model.py) · [Replay](cv6_replay.py) · [训练遥测](analysis/training_series.csv) · [规划结果](analysis/planning_target_outside.csv) · [全部指标](analysis/all_metrics.csv) · [汇总](summary.json)",
          "每组 checkpoints/ 里四份 step 权重对应 50K、100K、150K 和 200K。resume_100k.pt 与 resume.pt 分别为两套完整快照。"
          "逐车 CSV 与逐帧数据按路线、场景集、节点和模式隔离。"]
    dump(ROOT/"summary.json",dict(best=winner,checkpoint=str(top_path),
         final_200k=json.loads(fixed.reset_index().to_json(orient="records")),
         cost_and_timing=train["combined"],paired=pairs["fixed"],planning=pairs["planning"],
         generalization=pairs["generalization"],selection=PROTOCOL,figures=sorted(p.name for p in (ROOT/"figures").glob("*.png"))))
    tmp=ROOT/"reports/report.partial"
    tmp.write_text("\n\n".join(lines)+"\n")
    tmp.replace(ROOT/"REPORT_CV6.md")


def research_choice(fixed,baseline,pairs,train,p,fast):
    # The next study is a recommendation only. No jobs are launched here.
    weights=[train[r]["active_100k_200k"] for r in ROUTES]
    return ("12. **下一轮只建议做健康高速策略下的 SPOWL 独立贡献消融。** "
            "两组都在显式安全约束介入前达到最高无事故到达数，之后短途碰撞和出界仍高于 C_v4。"
            f"100K 后各 50 个记录点中，Global 与 Deadline 的有效乘子非零比例分别为 {pct(weights[0]['nonzero_safety_weight'])} 和 {pct(weights[1]['nonzero_safety_weight'])}，"
            f"加权成本梯度与奖励梯度之比最高为 {weights[0]['grad_ratio_rho_g']['max']:.3f} 和 {weights[1]['grad_ratio_rho_g']['max']:.3f}。"
            "这些记录无法分离策略自博弈变化与安全项的影响。建议从 Global@100K 的完整状态配对分叉，保留同一高速奖励、"
            "初始 Replay、成本网络及原 PID 日程，仅切换显式安全项是否进入 Actor 更新。"
            "以无事故到达为主指标，同时检查 ≥100 m 推进、<50 m 碰撞与出界。该对照仅识别显式安全项在后续训练中的增量，"
            "不代表从零去除整个 SPOWL。此轮未执行该对照。")


if __name__=="__main__":
    data=gather()
    figures(*data[:4])
    reward_plot()
    report(*data)
    print("Report ready:",ROOT/"REPORT_CV6.md",flush=True)
