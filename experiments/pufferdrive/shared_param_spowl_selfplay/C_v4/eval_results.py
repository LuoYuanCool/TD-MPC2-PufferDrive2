"""Build native learning curves, matched behavior comparisons, figures and the C_v4 report."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import MILESTONES, ROOT, SELFPLAY, milestone_modes

RATE = {"safe_success_rate", "reached_rate", "collision_rate", "offroad_rate", "timeout_rate", "dnf_rate",
        "route_completion", "long_stationary_rate", "near_goal_completion_rate", "threat_rate","lead_coverage"}


def load(path):
    return json.loads(path.read_text())


def rolling_write(path, data):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def index_vehicle(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(r['scenario_id'],int(r['track_id'])):r for r in rows}
    if len(rows)!=len(index):
        raise ValueError(f"Duplicate vehicle identity in {path}")
    return index


def paired_targets(step, a, b, sub):
    folder=ROOT/"evaluations"/str(step)
    x,y=[index_vehicle(folder/f"{m}_all_vehicles.csv") for m in (a,b)]
    if set(x)!=set(y):
        raise ValueError("Deployment modes did not run on the same vehicles")
    for k,row in x.items():
        other=y[k]
        for v in ("map_id","entity_index","start_goal_distance","is_target"):
            if row[v]!=other[v]:
                raise ValueError(f"Unmatched initial condition {k} {v}")
        if row["is_target"]=="False":
            if any(row[c]!=other[c] for c in ("w_progress","w_comfort","w_risk")):
                raise ValueError(f"Background preference mismatch {k}")
    keys=sorted(k for k, r in x.items() if r["is_target"]=="True" and (not sub or r["starts_inside_goal_radius"]=="False"))
    if len(keys)!=(224 if sub else 256) or len({k[0] for k in keys})!=len(keys):
        raise ValueError("Target-scene pair denominator mismatch")
    opts={"safe_success_rate":("safe_success",None,100.),"reached_rate":("success",None,100.),
          "collision_rate":("collision",None,100.),"offroad_rate":("offroad",None,100.),
          "route_completion":("route_completion",None,100.),"average_speed":("average_speed",None,1.),
          "mean_lead_gap_m":("lead_gap_sum_m","lead_frames",1.),"mean_comfort_cost":("comfort_sum","episode_length",1.),
          "threat_rate":("threat_frames","episode_length",100.),"long_stationary_rate":("long_stationary",None,100.),
          "collisions_per_km":("collision_events","distance_m",1000.),"offroads_per_km":("offroad_events","distance_m",1000.)}
    def number(v):
        return 1. if v=="True" else 0. if v=="False" else float(v)
    fields=[]
    for k,den,_ in opts.values():
        if k not in fields: fields.append(k)
        if den and den not in fields: fields.append(den)
    fields.append(None)
    def matrix(rows):
        return np.array([[number(rows[k][f]) if f is not None else 1. for f in fields] for k in keys])
    n=len(keys)
    table=np.stack([matrix(x),matrix(y)],axis=1)
    r=np.random.default_rng(20261119)
    totals=table.sum(0)
    replicates=np.empty((20_000,2,len(fields)))
    for s in range(0,20_000,500):
        draws=r.multinomial(n,np.full(n,1/n),500)
        replicates[s:s+500]=np.einsum("bs,sij->bij",draws,table)
    out={}
    for name,(key,den,scale) in opts.items():
        i,j=fields.index(key),fields.index(den)
        good=(replicates[:,:,j]>0).all(1)
        u=replicates[good]
        bs=(u[:,0,i]/u[:,0,j]-u[:,1,i]/u[:,1,j])*scale
        if (totals[:,j]>0).all():
            eff=(totals[0,i]/totals[0,j]-totals[1,i]/totals[1,j])*scale
        else: eff=None
        out[name]=dict(difference=eff,ci95=np.quantile(bs,[.025,.975]).tolist() if len(bs) else None,
                       valid_draws=int(good.sum()))
    return dict(scenes=n,metrics=out)


def plot_grid(path, panels, horizontal="World steps / million"):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels=[(title,values) for title,values in panels if any(s[1] for s in values)]
    if not panels: return False
    cols=min(3,len(panels))
    rows=(len(panels)+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(4.05*cols,2.7*rows),squeeze=False,layout="constrained")
    for ax,(title,lines) in zip(axes.flat,panels):
        for name,x,y in lines:
            if x:
                ax.plot(x,y,".-",label=name,linewidth=1.5)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel(horizontal)
        ax.grid(alpha=.22)
        ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    fig.savefig(path,dpi=150)
    plt.close(fig)
    return True


def evaluation_figures(results, destination):
    data=results['nodes']
    steps=sorted(int(k) for k in data)
    def seq(key, scope="all_agents",mode="default_actor"):
        pairs=[(s/1e6, data[str(s)][mode][scope][key]) for s in steps if mode in data[str(s)] and data[str(s)][mode][scope][key] is not None]
        return (key,[x for x,_ in pairs],[y*(100 if key in RATE else 1) for _,y in pairs])
    panels=[("Goal outcomes (%)",[seq("safe_success_rate"),seq("reached_rate")]),
            ("Vehicle incident rates (%)",[seq("collision_rate"),seq("offroad_rate")]),
            ("Timeout and DNF (%)",[seq("timeout_rate"),seq("dnf_rate")]),("Mean speed (m/s)",[seq("average_speed")]),
            ("Independent incidents per km",[seq("collisions_per_km"),seq("offroads_per_km")]),
            ("Reward per first life",[seq("ddr_v3_return"),seq("ddr_v2_return"),seq("ddr_v1_return")]),
            ("Native incident frames per vehicle",[seq("episode_cost")]),("Stationary 3 s (%)",[seq("long_stationary_rate")]),
            ("Reach after entering 3 m (%)",[seq("near_goal_completion_rate","all_outside")])]
    plot_grid(destination/"driving_learning_curves.png",panels)
    panels=[]
    for key,title in (("average_speed","Speed (m/s)"),("route_completion","Route completed (%)"),("mean_lead_gap_m","Lead gap (m)"),
                      ("mean_comfort_cost","Normalized discomfort"),("threat_rate","Predicted conflict exposure (%)"),
                      ("safe_success_rate","Safe arrivals (%)")):
        lines=[(m,*seq(key,"target_outside",m)[1:]) for m in ("target_efficiency","target_default","target_conservative")]
        panels.append((title,lines))
    return plot_grid(destination/"conditioned_driving.png",panels)


def _flatten(row):
    flat={}
    def visit(prefix,value):
        if isinstance(value,dict):
            for k,v in value.items(): visit(f"{prefix}.{k}" if prefix else k,v)
        elif isinstance(value,(int,float)) and np.isfinite(value): flat[prefix]=value
    visit("",row)
    return flat


def telemetry_figures(rows,destination):
    records=[_flatten(r) for r in rows]
    def get(r,keys):
        for k in keys:
            if k in r: return r[k]
            match=[v for n,v in r.items() if n.endswith("."+k)]
            if len(match)==1: return match[0]
        return None
    def seq(label,*keys):
        vals=[]
        for r in records:
            x=get(r,("updates","gradient_updates","train_world_steps","step"))
            y=get(r,keys)
            if x is not None and y is not None:
                vals.append((x/1e6,y))
        return label,[t[0] for t in vals],[t[1] for t in vals]
    panels=[
        ("Safety budget and costs",[seq("budget","d_k","budget"),seq("estimated cost","policy_predicted_cost","predicted_cost","c_hat","cost_mean"),
                                    seq("observed cost","empirical.c_emp","empirical_cost","c_emp_100k")]),
        ("Safety curriculum",[seq("PID","lambda_PID","lambda_pid"),seq("effective multiplier","lambda_eff"),seq("beta","beta")]),
        ("RunningScale",[seq("Scale","pi_scale","running_scale","scale")]),
        ("Actor and value losses",[seq("Actor","actor_loss","pi_loss","policy_loss"),seq("Q","value_loss","q_loss"),
                                    seq("CostValue","cost_value_loss","costvalue_loss")]),
        ("World model losses",[seq("Reward","reward_loss"),seq("Consistency","consistency_loss"),seq("Cost","cost_loss"),
                               seq("Termination","termination_loss")]),
        ("Coverage",[seq("Native maps","unique_maps","unique_train_maps","unique_map_count","maps_seen")]),
        ("Replay sample age (world steps)",[seq("Global","replay_age.global.mean","global_age_mean","global_mean_age","global_age_mean_steps"),
                                          seq("Recent","replay_age.recent.mean","recent_age_mean","recent_mean_age","recent_age_mean_steps")]),
        ("Gradients",[seq("Reward","g_R"),seq("Unweighted cost","g_C_raw"),seq("Weighted cost","g_C_weighted")])]
    return plot_grid(destination/"training_telemetry.png",panels)


def history():
    old=SELFPLAY/"C_v3_b_event_reward"
    files={"A 10M (单目标训练，评估全车 Actor)":old/"reference_evaluations/A10M/homo_actor.json",
           "B 200K (A 热启动)":old/"reference_evaluations/B200K/homo_actor.json",
           "C_v1 200K (A 热启动)":old/"reference_evaluations/C1_200K/homo_actor.json",
           "C_v2 200K (A 热启动)":SELFPLAY/"C_v3_a_first_life/evaluations/C_v2_200000/homo_actor.json",
           "C_v3-A 200K (A 热启动)":SELFPLAY/"C_v3_a_first_life/evaluations/C_v3_200000/homo_actor.json",
           "C_v3-B1 200K (A 热启动)":old/"B1_event_pid/evaluations/200000/homo_actor.json"}
    b2=old/"B2_event_no_actor_cost/evaluations"
    available=[p for p in b2.glob("*/homo_actor.json") if p.parent.name.isdigit()]
    if available:
        p=max(available,key=lambda f:int(f.parent.name))
        files[f"C_v3-B2 {int(p.parent.name)//1000}K（最近已评）"]=p
    return {k:load(p)["all_agents"] for k,p in files.items() if p.is_file()}


def render(summary):
    lines=["# C_v4 全车自博弈实验结果","",
           "C_v4 以 Seed 1 从随机初始化开始，在原生 WOMD 多智能体场景中用同一策略控制每辆可控车。各车只接收局部观测和自己的偏好。首生轨迹同时用于 TD-MPC2 世界模型、SPOWL 事故成本与 Actor。DDR-v3 按驾驶偏好调节进度、舒适和连续风险，独立事故按事件罚分，Cost 按事故帧计数。",
           "","共享局部策略、逐车奖励条件和通行激励借鉴 GigaFlow；本项目使用原生地图和预设交通布局。Foerster 等研究了过时多智能体经验；每批全池与近期经验各 128 条是本项目的采样设计。TD-MPC2 提供隐空间模型和规划，PID 控制借鉴 Stooke 等的方法。[GigaFlow](https://arxiv.org/html/2502.03349v1) · [多智能体经验回放](https://proceedings.mlr.press/v70/foerster17b.html) · [PID-Lagrangian](https://proceedings.mlr.press/v119/stooke20a.html) · [TD-MPC2](https://arxiv.org/abs/2310.16828)",
           "","## 默认 Actor 学习曲线","","每行是固定 256 个场景中 1,802 辆车的首个生命周期，进入 3 m 后到达率仅在目标外起步车辆中计算。",
           "","| World steps | 无事故到达 % | 总到达 % | 碰撞 % | 出界 % | 超时 % | DNF % | 完成度 % | m/s | 碰撞/km | 出界/km | 末端余距 m | 入3m后到达 % | 2–3m超时 | 静止≥3s % | 总 km |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def f(v,p=2): return "—" if v is None else f"{v:.{p}f}"
    def pct(v): return f(None if v is None else 100*v)
    def md(values): return "| "+" | ".join(str(x) for x in values)+" |"
    for s,modes in summary["nodes"].items():
        d=modes["default_actor"]
        a=d["all_agents"]; o=d["all_outside"]
        lines.append(md([s,*[pct(a[k]) for k in ("safe_success_rate","reached_rate","collision_rate","offroad_rate","timeout_rate","dnf_rate","route_completion")],
                         f(a["average_speed"]),f(a["collisions_per_km"]),f(a["offroads_per_km"]),f(a["end_goal_distance"]),
                         pct(o["near_goal_completion_rate"]),o["n_timeout_2_3m"],pct(a["long_stationary_rate"]),f(a["distance_km"])]))
    lines.extend(["","","![闭环表现](figures/driving_learning_curves.png)","","## 同一验证车队的历史对照","",
                  "| 模型与预算 | 无事故到达 % | 总到达 % | 碰撞 % | 出界 % | DNF % | m/s | 碰撞/km | 出界/km |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    baselines=dict(summary["history"])
    for s,label in (("200000","C_v4 200K（从零）"),("5000000","C_v4 5M（从零）")):
        if s in summary["nodes"]: baselines[label]=summary["nodes"][s]["default_actor"]["all_agents"]
    for model,m in baselines.items():
        lines.append(md([model,*[pct(m.get(k)) for k in ("safe_success_rate","reached_rate","collision_rate","offroad_rate","dnf_rate")],
                         f(m.get("average_speed")),f(m.get("collisions_per_km")),f(m.get("offroads_per_km"))]))
    lines.extend(["","历史 C 系列继承已有训练权重。200K 在各模型中仅对齐本阶段 World Steps。","","## 驾驶偏好与部署模式","",
                  "指定车使用相同初始条件和混合偏好背景。全混合与全默认车队用于比较部署分布。跟车距离按确有有效前车的观测帧平均，同时报告前车覆盖率。舒适代价和 TTC 风险按帧统计。",
                  "","| 节点/模式 | 车队无事故 % | 目标无事故 /256 | 圈外无事故 /224 | 圈外车速 m/s | 圈外完成度 % | 前车间距 m | 前车覆盖 % | 舒适代价 | TTC威胁帧 % |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for s,modes in summary["nodes"].items():
        if len(modes)<2: continue
        for name,d in modes.items():
            m=d["target_outside"]
            lines.append(md([f"{s} {name}",pct(d["all_agents"]["safe_success_rate"]),d["target_all"]["n_safe_success"],m["n_safe_success"],
                             f(m["average_speed"]),pct(m["route_completion"]),f(m["mean_lead_gap_m"]),pct(m["lead_coverage"]),
                             f(m["mean_comfort_cost"],4),pct(m["threat_rate"])]))
    if summary["paired"]:
        lines.extend(["","![驾驶偏好](figures/conditioned_driving.png)","","## 圈外目标车配对结果","",
                      "按相同场景与车辆配对重采样 20,000 次。比率差为百分点，跟车距离按每次重采样的有效前车帧重算。区间仅描述这批固定验证场景。","","| 节点/对照 | 无事故到达差 [95% CI] | 车速差 m/s | 跟距差 m | TTC 威胁帧差 pp |","|---|---:|---:|---:|---:|"])
        for s,ct in summary["paired"].items():
            for label,scopes in ct.items():
                rec=scopes["target_outside"]["metrics"]
                def cell(key):
                    r=rec[key]
                    return "—" if r["ci95"] is None else f"{f(r['difference'])} [{f(r['ci95'][0])}, {f(r['ci95'][1])}]"
                lines.append(md([f"{s} {label}",cell("safe_success_rate"),cell("average_speed"),cell("mean_lead_gap_m"),cell("threat_rate")]))
    lines.extend(["","## 训练与解释",""])
    meta=summary.get("training",{})
    if meta:
        lines.append(f"单 GPU，Seed 1，16 场景。正式训练记录 {meta.get('gradient_updates',0):,} 次梯度更新、{meta.get('training_world_steps',0):,} 个场景 World Steps，含热身共 {meta.get('total_world_steps',0):,} 个 World Steps、{meta.get('agent_transitions',0):,} 个全车转移；累计向 Replay 提交 {meta.get('replay_committed_transitions',0):,} 个首生有效转移。训练 {f(meta.get('train_seconds',0)/3600)} 小时，独立评估 {f(meta.get('eval_seconds',0)/3600)} 小时。")
        maps=meta.get("map_sampling",{})
        lines.append(f"实际使用 {maps.get('unique_maps','—')} 张训练地图，共开启 {maps.get('scene_starts','—')} 个场景，平均每场景 {f(maps.get('mean_controlled_vehicles'))} 辆可控车。")
        lines.append("固定初始驾驶偏好保持至该车生命周期结束。1,000,000 容量 Replay 只收首生轨迹，每个 256 序列批次来自全池与最近约 200,000 有效行各半。安全成本以 0.997 折扣，奖励以 0.95 折扣，规划视野 3 步。100K 后重新标定预算，100K～500K 线性增加 Actor 安全权重。")
    if summary["has_telemetry_plot"]: lines.extend(["","![训练遥测](figures/training_telemetry.png)",""])
    if "5000000" in summary["nodes"]:
        a=summary["nodes"]["0"]["default_actor"]["all_agents"]; b=summary["nodes"]["5000000"]["default_actor"]["all_agents"]
        safes=[(int(s),m["default_actor"]["all_agents"]["safe_success_rate"]) for s,m in summary["nodes"].items()]
        peak=max(safes,key=lambda v:v[1]); rises=sum(q[1]>p[1] for p,q in zip(safes,safes[1:]))
        lines.extend([f"1. 从零到 5M，无事故到达由 {a['n_safe_success']}/1,802 变为 {b['n_safe_success']}/1,802，变化 {100*(b['safe_success_rate']-a['safe_success_rate']):+.2f} 个百分点。峰值 {pct(peak[1])}% 出现在 {peak[0]:,} 步；10 个区间中有 {rises} 个上升。",
                    f"2. 长时间静止比例由 {pct(a['long_stationary_rate'])}% 变为 {pct(b['long_stationary_rate'])}%，全车均速由 {f(a['average_speed'])} 变为 {f(b['average_speed'])} m/s。停车可包含正常让行；这些统计无法单独识别路权僵局。",
                    f"3. 在 100K 与 500K 安全课程节点，无事故到达分别为 {pct(summary['nodes']['100000']['default_actor']['all_agents']['safe_success_rate'])}% 和 {pct(summary['nodes']['500000']['default_actor']['all_agents']['safe_success_rate'])}%。策略、世界模型、Replay 和乘子同步变化，单条轨迹无法分离课程的因果贡献。"])
        ct=summary["paired"]["5000000"]
        for lbl,statement in (("target_efficiency-target_conservative","效率偏好相对保守偏好"),("target_safe_mppi-target_default","Safe MPPI 相对同背景 Actor")):
            info=ct[lbl]["target_outside"]["metrics"]
            r=info["safe_success_rate"]; speed=info["average_speed"]
            lines.append(f"- {statement}，圈外目标车无事故到达差 {f(r['difference'])} pp（95% CI {f(r['ci95'][0])}～{f(r['ci95'][1])}），速度差 {f(speed['difference'])} m/s（95% CI {f(speed['ci95'][0])}～{f(speed['ci95'][1])}）。")
        lines.extend(["","世界模型各项训练损失与部署规划结果共同描述当前模拟器上的使用效果。单 Seed 训练缺少冻结的真实下一状态预测测试，无法由此确认模型在变化交通分布上的预测精度或跨 Seed 泛化。",
                      "","后续优先保留同一训练预算、条件接口与验证场景，单独对照 Global-only 与目前 50/50 混合回放；按采集年代分层报告世界模型和安全价值在真实转移上的误差。该实验可检验近期数据是否改善交通分布变化下的适应能力。现有闭环结果可供后续 SuperMimic 使用，物理梯度可信度和其驾驶增益仍须独立验证。"])
    else: lines.append("本表记录已落盘节点。5M 完成后生成最终训练判断。")
    return "\n".join(lines)+"\n"


def run(final):
    figures=ROOT/"figures"; figures.mkdir(exist_ok=True)
    summary=dict(nodes={},history=history(),paired={},pending=[])
    for step in MILESTONES:
        for mode in milestone_modes(step):
            p=ROOT/"evaluations"/str(step)/f"{mode}.json"
            if not p.exists():
                summary["pending"].append(f"{step}/{mode}")
                continue
            d=load(p)
            summary["nodes"].setdefault(str(step),{})[mode]=d
    if final and summary["pending"]:
        raise RuntimeError(f"Missing final reports: {summary['pending']}")
    if not summary["nodes"]:
        raise RuntimeError("No completed native evaluations")
    for s,modes in summary["nodes"].items():
        for a,b in (("target_efficiency","target_conservative"),("target_efficiency","target_default"),("target_conservative","target_default"),
                    ("target_reward_mppi","target_default"),("target_safe_mppi","target_reward_mppi"),("target_safe_mppi","target_default")):
            if a in modes and b in modes:
                summary["paired"].setdefault(s,{})[f"{a}-{b}"]={("target_outside" if sub else "target_all"):
                            paired_targets(s,a,b,sub) for sub in (False,True)}
    evaluation_figures(summary,figures)
    telemetry=ROOT/"logs/training.jsonl"
    tr=[json.loads(x) for x in telemetry.read_text().splitlines() if x.strip()] if telemetry.exists() else []
    summary["has_telemetry_plot"]=telemetry_figures(tr,figures)
    complete=ROOT/"logs/complete.json"
    summary["training"]=load(complete) if complete.exists() else (
        {k:v for k,v in tr[-1].items() if k in ("gradient_updates","training_world_steps","total_world_steps","vector_steps",
         "agent_transitions","replay_committed_transitions","train_seconds","eval_seconds","map_sampling","replay_age")} if tr else {})
    with (ROOT/"learning_curve.csv.tmp").open("w",newline="") as stream:
        rows=[dict(step=int(s),mode=mode,scope=scope,**{k:v for k,v in d[scope].items() if not isinstance(v,dict)})
              for s,modes in summary["nodes"].items() for mode,d in modes.items()
              for scope in ("all_agents","all_outside","target_all","target_outside")]
        output=csv.DictWriter(stream,fieldnames=list(rows[0])); output.writeheader(); output.writerows(rows)
    (ROOT/"learning_curve.csv.tmp").replace(ROOT/"learning_curve.csv")
    rolling_write(ROOT/"summary.json",json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    rolling_write(ROOT/("REPORT_CV4.md" if final else "PROGRESS_CV4.md"),render(summary))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--progress",action="store_true")
    run(not parser.parse_args().progress)
