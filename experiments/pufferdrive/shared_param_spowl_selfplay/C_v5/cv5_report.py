"""Process recorded C_v5 runs. Selection and comparisons use fixed, paired protocols."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_results import PROTOCOL, ROOT, compare, num, read_vehicles, write_json, write_rows

CV4 = ROOT.parent / "C_v4"
HIST = ROOT / "baseline/evaluations/200000"
FIG = ROOT / "figures"
OUT = ROOT / "reports"
STEPS = (50000, 100000, 150000, 200000, 250000, 300000)
SCOPES = ("all_agents", "target_all", "target_outside")
MODES = ("target_default", "target_efficiency", "target_conservative", "target_reward_mppi", "target_safe_mppi", "target_ppo")
def arm_for(branch, step):
    return "prefix" if branch in ("A","B") and step<=100000 else branch

def folder(branch, step):
    return ROOT/arm_for(branch,step)/"evaluations"/str(step)

def read(folder, mode="default_actor"):
    return json.loads((folder/f"{mode}.json").read_text())

def vehicle_path(folder,mode="default_actor"):
    return folder/f"{mode}_all_vehicles.csv"

def stats(raw, scope):
    row={k:v for k,v in raw[scope].items() if not isinstance(v,dict)}
    for event in ("collision","offroad"):
        n=row[f"{event}_events"]
        row[f"mean_{event}_duration_frames"]=row[f"{event}_frames"]/n if n else None
    return row

def curves():
    rows=[]
    for branch in ("A","B","C"):
        for step in STEPS:
            raw=read(folder(branch,step))
            if raw["checkpoint_updates"]!=step: raise ValueError(f"Checkpoint step mismatch at {branch}, {step}")
            for scope in SCOPES:
                vals=stats(raw,scope)
                if vals["n_vehicles"]!={"all_agents":1802,"target_all":256,"target_outside":224}[scope]:
                    raise ValueError(f"Missing evaluation vehicles: {branch}, {step}, {scope}")
                rows.append(dict(branch=branch,source=arm_for(branch,step),step=step,scope=scope,**vals))
    write_rows(ROOT/"learning_curve.csv",rows)
    return rows

def select(rows):
    candidates=[r for r in rows if r["scope"]=="all_agents" and not (r["source"]=="prefix" and r["branch"]=="A")]
    rank=lambda r:(-r["n_safe_success"],r["n_collision"],r["n_offroad"],r["collisions_per_km"]+r["offroads_per_km"],r["step"])
    best=min(candidates,key=rank)
    def dominated(a):
        for b in candidates:
            if (b["n_safe_success"]>=a["n_safe_success"] and b["n_collision"]<=a["n_collision"] and b["n_offroad"]<=a["n_offroad"] and
               (b["n_safe_success"]>a["n_safe_success"] or b["n_collision"]<a["n_collision"] or b["n_offroad"]<a["n_offroad"])):
                return True
        return False
    out=dict(rule=PROTOCOL["selection"],branch=best["source"],step=best["step"],
             checkpoint=str(ROOT/best["source"]/"checkpoints"/f'step-{best["step"]:08d}.pt'),
             best=best,pareto=[dict(branch=r["source"],step=r["step"]) for r in candidates if not dominated(r)])
    write_json(OUT/"best_actor.json",out)
    return out

def telemetry():
    rows=[]
    for branch in ("prefix","B","A","C"):
        with (ROOT/branch/"logs/training.jsonl").open() as f:
            for line in f:
                entry=json.loads(line)
                rows.append(dict(branch=branch,step=entry["gradient_updates"],c_emp=(entry.get("empirical") or {}).get("c_emp"),
                                 **{k:entry["metrics"].get(k) for k in ("d_k","cost_batch","ema_cost","I","lambda_pid","lambda_eff","beta","reward_q_mean","pi_scale")},
                                 **entry["grad_diag"]))
    write_rows(OUT/"training_telemetry.csv",rows)
    return rows

def panels(filename, rows, panels, xlabel="World steps (thousands)", x="step"):
    ncols=min(3,len(panels)); nrows=(len(panels)+ncols-1)//ncols
    fig,axes=plt.subplots(nrows,ncols,squeeze=False,figsize=(4.4*ncols,3.2*nrows),layout="constrained")
    for ax,(key,title,factor) in zip(axes.flat,panels):
        for group in dict.fromkeys(r["branch"] for r in rows):
            arr=[r for r in rows if r["branch"]==group and r.get(key) is not None]
            if arr: ax.plot([r[x]/1000 if x=="step" else r[x] for r in arr],[factor*r[key] for r in arr],
                            marker="." if len(arr)<20 else None,label=group,alpha=.85)
        ax.set(title=title,xlabel=xlabel);ax.grid(alpha=.2);ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(panels):]:ax.set_visible(False)
    fig.savefig(FIG/filename,dpi=145);plt.close(fig)

def outcome_groups(branch,step,path):
    rows=list(read_vehicles(path).values())
    records=[]
    for cost_type in ("incident_frames","incident_onsets"):
        amounts=np.array([sum(int(r[k]) for k in (("collision_frames","offroad_frames") if cost_type=="incident_frames" else ("collision_events","offroad_events"))) for r in rows])
        for label,mask in (("0",amounts==0),("1",amounts==1),("2-4",(amounts>=2)&(amounts<=4)),("5+",amounts>=5)):
            records.append(dict(branch=branch,step=step,cost_type=cost_type,bin=label,count=int(mask.sum()),fraction=float(mask.mean()),
                                mean=float(amounts.mean()),p95=float(np.percentile(amounts,95))))
    edges=PROTOCOL["distance_bins_m"]+[np.inf]
    distance=[]
    for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        group=[r for r in rows if lo<=float(r["start_goal_distance"])<hi]
        if group:distance.append(dict(branch=branch,step=step,bin=i,group=f"[{lo},{hi})",n=len(group),
                                   safe_success_rate=sum(num(r["safe_success"]) for r in group)/len(group)))
    return records,distance

def benchmark_pairs(base, label, best=False):
    modes=MODES if best else ("target_default","target_reward_mppi","target_safe_mppi","target_ppo")
    pairs={}
    for mode in modes:
        if mode=="target_default":continue
        pairs[f"{label}/{mode}-target_default"]=compare(vehicle_path(base,mode),vehicle_path(base,"target_default"),"target_outside",matched_background=True)
    pairs[f"{label}/target_safe_mppi-target_reward_mppi"]=compare(vehicle_path(base,"target_safe_mppi"),vehicle_path(base,"target_reward_mppi"),"target_outside",matched_background=True)
    if not best:
        pairs["historical/all_ppo-default_actor"]=compare(vehicle_path(base,"all_ppo"),vehicle_path(base),"all_agents")
    return pairs

def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+ "|".join(["---"]*len(headers))+"|",*["| "+" | ".join(str(x) for x in r)+" |" for r in rows]])

def driving_table(items,scope):
    records=[]
    for name,f,m in items:
        a=stats(read(f,m),scope)
        records.append([name,f'{a["n_safe_success"]}/{a["n_vehicles"]}',*[f'{100*a[k]:.2f}' for k in ("reached_rate","collision_rate","offroad_rate","timeout_rate")],
                        f'{100*a["route_completion"]:.2f}',f'{a["average_speed"]:.2f}',f'{a["collisions_per_km"]:.2f}',f'{a["offroads_per_km"]:.2f}'])
    return table(["策略","无事故到达","总到达 %","碰撞 %","出界 %","超时 %","完成度 %","m/s","碰撞/km","出界/km"],records)

def paired_table(pairs):
    data=[]
    for name,p in pairs.items():
        m=p["metrics"]["safe_success_rate"]; win=p["safe_arrivals"]
        data.append([name,win["rescued"],win["lost"],win["net"],f'{m["delta"]:+.2f} [{m["ci95"][0]:+.2f}, {m["ci95"][1]:+.2f}]'])
    return table(["候选 − 基准","救回","原成功转失败","净增","无事故到达差 pp [95% CI]"],data)

def effect(p,m):
    v=p["metrics"][m]
    return f'{v["delta"]:+.2f} [{v["ci95"][0]:+.2f}, {v["ci95"][1]:+.2f}]'

def save_pairs(pairs):
    write_json(OUT/"paired_comparisons.json",pairs)
    write_rows(OUT/"paired_comparisons.csv",[dict(comparison=n,scope=p["scope"],n=p["vehicles"],metric=k,
        candidate=v["candidate"],baseline=v["baseline"],difference=v["delta"],ci_low=v["ci95"][0],ci_high=v["ci95"][1],
        **p["safe_arrivals"]) for n,p in pairs.items() for k,v in p["metrics"].items()])

def historical_benchmark():
    p=benchmark_pairs(HIST,"historical")
    items=[("C_v4@200K",HIST,"default_actor"),("2B-PPO",HIST,"all_ppo")]
    targets=[(m,HIST,m) for m in ("target_default","target_reward_mppi","target_safe_mppi","target_ppo")]
    lines=["# C_v4 200K 配对部署评估","",driving_table(items,"all_agents"),"",driving_table(targets,"target_outside"),"",paired_table(p)]
    (OUT/"BENCHMARK_200K.md").write_text("\n".join(lines)+"\n")
    write_json(OUT/"baseline_pairs.json",p)
    return p

def assessment(pair, metric="safe_success_rate"):
    m=pair["metrics"][metric];lo,hi=m["ci95"]
    return "配对区间整体高于零" if lo>0 else "配对区间整体低于零" if hi<0 else "配对区间跨零"

def full_report():
    from evaluation_evidence import collect
    lc=curves();best=select(lc)
    evidence, historical_costs = collect(complete=True)
    name=f'{best["branch"]}@{best["step"]//1000}K';step=best["step"]
    bench=ROOT/"best/evaluations"/str(step)
    pairs=historical_benchmark()
    pairs.update(benchmark_pairs(bench,"best",best=True))
    finals=[(br,folder(br,300000),"default_actor") for br in ("A","B","C")]
    for s in (100000,200000):
        pairs[f"gamma/{s}"]=compare(vehicle_path(folder("B",s)),vehicle_path(CV4/"evaluations"/str(s)),"all_agents")
    for s in (150000,200000,250000,300000):
        for cand,base in (("B","A"),("C","B")):
            pairs[f"{cand}-{base}/{s}"]=compare(vehicle_path(folder(cand,s)),vehicle_path(folder(base,s)),"all_agents")
    independent=json.loads((ROOT/"configs/independent_validation.json").read_text())
    independent_dir=ROOT/"independent"
    independent_table=""
    if independent.get("available"):
        items=[(name,independent_dir/"best"/str(step),"default_actor"),("C_v4@200K",independent_dir/"C_v4"/"200000","default_actor"),("2B-PPO",independent_dir/"C_v4"/"200000","all_ppo")]
        holdout=read(items[0][1],"default_actor")
        independent_table=(f"清单在选型前冻结，含 {holdout['all_agents']['n_scenes']} 个场景、{holdout['all_agents']['n_vehicles']} 辆首生车、{holdout['target_outside']['n_vehicles']} 辆圈外指定车。候选池预筛过具备目标外可控车的场景。训练图、选型图、早期 512 确认集、PPO 的 894 评估图均按原生场景 ID 去重。\n\n"+driving_table(items,"all_agents")+"\n\n圈外目标车\n\n"+driving_table(items,"target_outside"))
        for nm,f,m in items[1:]:
            pairs[f"independent/best-{nm}"]=compare(vehicle_path(items[0][1]),vehicle_path(f,m),"all_agents",fixed=False)
    else:
        independent_table=str(independent.get("reason","无足够独立场景"))
    save_pairs(pairs)
    prep={"best_actor":best,"total_formal_updates":800000,
          "branch_finals":{n:stats(read(d,m),"all_agents") for n,d,m in finals},
          "benchmark_ppo":stats(read(HIST,"all_ppo"),"all_agents"),
          "holdout_manifest":str(ROOT/"configs/independent_validation.json")}
    write_json(ROOT/"summary.json",prep)
    summaries=[]
    for label,f,m in [*finals,*[(f"C_v4@200K/{mode}",HIST,mode) for mode in ("default_actor","target_default","target_reward_mppi","target_safe_mppi","target_ppo","all_ppo")],
                       *[(f"{name}/{mode}",bench,mode) for mode in MODES],(name,folder(best["branch"],step),"default_actor")]:
        r=read(f,m)
        for scope in SCOPES:summaries.append(dict(deployment=label,mode=m,scope=scope,**stats(r,scope)))
    write_rows(OUT/"deployments.csv",summaries)
    tele=telemetry()
    distributions=[]
    elapsed={}
    for br in ("prefix","B","A","C"):
        comp=json.loads((ROOT/br/"logs/complete.json").read_text())
        elapsed[br]=comp["train_seconds"]
        if br in ("A","B","C"):
            for kind,histogram in comp["episode_cost_histograms"].items():
                total=sum(histogram.values())
                for amount,count in sorted(histogram.items(),key=lambda t:int(t[0])):
                    distributions.append(dict(branch=br,training_cost_kind=("event" if br=="C" else "frame"),measure=kind,accidents=int(amount),episodes=count,fraction=count/total))
    write_rows(OUT/"training_cost_distributions.csv",distributions)
    fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout="constrained")
    for measure,ax in zip(("frame_cost","event_cost"),axes):
        for i,br in enumerate(("A","B","C")):
            bucket=np.zeros(4)
            for rec in distributions:
                if rec["branch"]==br and rec["measure"]==measure:
                    v=rec["accidents"];j=0 if v==0 else 1 if v==1 else 2 if v<5 else 3
                    bucket[j]+=rec["fraction"]*100
            ax.bar(np.arange(4)+(i-1)*.24,bucket,width=.24,label=br)
        ax.set(xticks=range(4),xticklabels=["0","1","2–4","5+"],xlabel="Accident cost per first life",ylabel="Training episodes (%)",title=measure.replace("_"," "))
        ax.legend()
    fig.savefig(FIG/"training_cost_distributions.png",dpi=145);plt.close(fig)
    # A/B fork restores prefix training time as part of their counters.
    exclusive={br:(v-elapsed["prefix"] if br in ("A","B") else v) for br,v in elapsed.items()}
    write_json(OUT/"compute.json",dict(training_seconds_by_unique_segment=exclusive,total_training_hours=sum(exclusive.values())/3600,
                  unique_gradient_updates=800000,bootstrap_draws=PROTOCOL["bootstrap_replicates"]))

    old=[]
    with (CV4/"learning_curve.csv").open() as f:
        import csv
        for r in csv.DictReader(f):
            if r["mode"]=="default_actor" and r["scope"]=="all_agents" and 0<int(r["step"])<=300000:
                old.append({**{k:float(r[k]) for k in ("safe_success_rate","collision_rate","offroad_rate","collisions_per_km","offroads_per_km","average_speed","route_completion","timeout_rate","step")},"branch":"C_v4"})
    groups=old+[r for r in lc if r["scope"]=="all_agents"]
    panels("safe_arrival_curve.png",groups,[("safe_success_rate","Accident-free arrival (%)",100)])
    panels("incident_curves.png",groups,[(k,k.replace("_"," "),fac) for k,fac in (("collision_rate",100),("offroad_rate",100),("collisions_per_km",1),("offroads_per_km",1))])
    panels("safety_and_progress.png",groups,[(k,k.replace("_"," "),fac) for k,fac in (("safe_success_rate",100),("timeout_rate",100),("route_completion",100),("average_speed",1))])
    display_tele=[row for row in tele if row['branch']!="prefix"]+[dict(row,branch=br) for row in tele if row['branch']=="prefix" for br in ("A","B")]
    display_tele.sort(key=lambda r:r["step"])
    panels("budget_and_pid.png",display_tele,[(k,k,1) for k in ("c_emp","cost_batch","ema_cost","d_k","I","lambda_pid","lambda_eff","beta")])
    panels("actor_gradients.png",display_tele,[(k,k,1) for k in ("g_R","g_C_raw","g_C_weighted","grad_ratio_rho_g","cos_gR_gC")])
    bins=[];dist=[]
    for n,d,m in [*finals,("C_v4@200K",HIST,"default_actor"),("2B-PPO",HIST,"all_ppo")]:
        costs,distances=outcome_groups(n,read(d,m)["step"],vehicle_path(d,m));bins+=costs;dist+=distances
    write_rows(OUT/"cost_distribution.csv",bins);write_rows(OUT/"start_distance.csv",dist)
    fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout="constrained")
    for typ,ax in zip(("incident_frames","incident_onsets"),axes):
        for i,n in enumerate(("A","B","C")):
            sub=[r for r in bins if r["branch"]==n and r["cost_type"]==typ]
            ax.bar(np.arange(4)+(i-1)*.24,[r["fraction"]*100 for r in sub],width=.24,label=n)
        ax.set(ylabel="Vehicles (%)",xlabel="Count per first life",title=typ.replace("_"," "),xticks=range(4),xticklabels=["0","1","2–4","5+"]);ax.legend()
    fig.savefig(FIG/"cost_distributions.png",dpi=150);plt.close(fig)
    labels=[r['group'] for r in dist if r['branch']=='A']
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for n in dict.fromkeys(r['branch'] for r in dist):
        d=[r for r in dist if r['branch']==n];ax.plot([r['bin'] for r in d],[100*r['safe_success_rate'] for r in d],'.-',label=n)
    ax.set(xlabel="Start distance (m)",ylabel="Accident-free arrival (%)",xticks=[r['bin'] for r in dist if r['branch']=='A'],xticklabels=labels);ax.legend();fig.savefig(FIG/"distance_safe_arrival.png",dpi=150);plt.close(fig)
    rescue=[(k,p["safe_arrivals"]) for k,p in pairs.items() if k.startswith(("best/","historical/"))]
    fig,ax=plt.subplots(figsize=(9,5.6),layout="constrained")
    ids=np.arange(len(rescue));ax.barh(ids,[p["rescued"] for _,p in rescue],label="Rescued");ax.barh(ids,[-p["lost"] for _,p in rescue],label="Lost")
    ax.set(yticks=ids,yticklabels=[k for k,_ in rescue],xlabel="Vehicles (lost shown to the left)");ax.legend();fig.savefig(FIG/"matched_rescues.png",dpi=150);plt.close(fig)
    data=best["best"]; lines=["# C_v5 全车共享策略自博弈", "",
        f"Seed 1，从随机初始化开始。公共前缀 100K，B、A 各续训 200K，C 独立训练 300K，合计 800K 正式梯度更新。按预先固定的规则，固定 256 场景中无事故到达表现最佳的 Actor 为 {name}，共 {data['n_safe_success']}/1802（{100*data['safe_success_rate']:.2f}%），距离 80% 的有符号差值为 {80-100*data['safe_success_rate']:+.2f} 个百分点（正数表示尚差）。",
        "","各组最终 300K 的全车表现","",driving_table(finals,"all_agents"),"",
        "关键配对比较的差值均为候选减基准，比例差按百分点。每次 Bootstrap 抽取整张场景并保留该场景内全部配对车辆。20,000 次重采样描述固定验证场景的不确定性；训练仅使用 Seed 1。",""]
    pp=pairs["historical/all_ppo-default_actor"]
    lines.extend([f"同一验证车队下，2B-PPO 相对 C_v4@200K 无事故到达率差 {effect(pp,'safe_success_rate')} pp。PPO 救回 {pp['safe_arrivals']['rescued']} 辆，同时有 {pp['safe_arrivals']['lost']} 辆原先可安全到达的车改为失败。两者训练预算、训练算法和交通闭环均不同；该对照衡量部署结果及通行可行性。",""])
    for s in (100000,200000):
        p=pairs[f"gamma/{s}"]
        lines.append(f"- {s//1000}K，B 的奖励折扣 0.99 相对 C_v4 的 0.95，无事故到达差 {effect(p,'safe_success_rate')}，碰撞差 {effect(p,'collision_rate')}，出界差 {effect(p,'offroad_rate')}。")
    lines.extend(["","固定 256 场景的全车 Actor 学习曲线。单元格为无事故到达 / 碰撞 / 出界百分比。","",
          table(["正式步数","A 无显式约束","B 逐帧成本","C 事件成本"],[
               [s]+[" / ".join(f'{r[k]*100:.2f}' for k in ("safe_success_rate","collision_rate","offroad_rate"))
                     for br in ("A","B","C") for r in lc if r["branch"]==br and r["scope"]=="all_agents" and r["step"]==s] for s in STEPS]),""])
    for key,title in (("B-A/300000","逐帧成本下开启 Actor 显式安全约束，B − A"),("C-B/300000","事件成本替换逐帧成本的端到端效果，C − B")):
        p=pairs[key]
        lines.append(f"- {title}。无事故到达 {effect(p,'safe_success_rate')}（{assessment(p)}），总到达 {effect(p,'reached_rate')}，碰撞 {effect(p,'collision_rate')}，出界 {effect(p,'offroad_rate')}，碰撞/km {effect(p,'collisions_per_km')}，出界/km {effect(p,'offroads_per_km')}。")
    eps=pairs["C-B/300000"];ab=pairs["B-A/300000"]
    c_primary=eps["metrics"]["safe_success_rate"]["ci95"]
    if c_primary[0]>0 or c_primary[1]<0:
        winner="事件" if c_primary[0]>0 else "逐帧"
        lines.append(f"按预先指定的无事故到达率，300K 固定车队支持{winner}成本；安全代价需与上述两项事故率及单位里程差同时权衡。")
    else:
        lines.append("300K 固定车队的无事故到达率区间跨零。仅凭该端到端对照，证据不足以认定其中一种成本定义更适合任务。")
    for metric,display in (("collision_rate","碰撞"),("offroad_rate","出界")):
        lo,hi=ab["metrics"][metric]["ci95"]
        verdict="支持降低" if hi<0 else "支持升高" if lo>0 else "方向仍不确定"
        lines.append(f"对逐帧成本下的 Actor 显式约束，{display}率的同场比较{verdict}。")
    lines.extend(["","这些结果覆盖到 300K，此时 B/C 的安全权重系数为 0.5。C 的成本网络从第一个样本起就采用事件标签，B/C 差值包括价值学习、PID 标定及随后的数据分布变化。",
                  "","## 历史与最佳检查点的规划和 PPO 对照","",(OUT/"BENCHMARK_200K.md").read_text().partition("\n")[2],"",
                  f"{name} 的 224 辆圈外指定目标车，同一混合背景：","",driving_table([(m,bench,m) for m in MODES],"target_outside"),"",
                  paired_table({k:v for k,v in pairs.items() if k.startswith("best/")}),""])
    for label,d in (("C_v4@200K",HIST),(name,bench)):
        lines.append(f"- {label} Safe MPPI 原生门控记录见 planning_stats.json。实际接受、回退和规划调用时延如下。")
        stat=read(d,"target_safe_mppi")["planning"]
        lines.append("  "+", ".join(f"{k}={v:.4g}" for k,v in stat.items() if isinstance(v,(int,float)) and any(x in k for x in ("accept","reject","fallback","mean_batch_ms","elapsed_seconds"))))
    write_json(OUT/"planning_stats.json",{label:{m:read(d,m)["planning"] for m in ("target_safe_mppi","target_reward_mppi")} for label,d in (("C_v4@200K",HIST),(name,bench))})
    for label,d in (("historical",HIST),("best",bench)):
        for m in ("target_reward_mppi","target_safe_mppi","target_ppo"):
            comparison=pairs[f"{label}/{m}-target_default"]
            lines.append(f"- {label}，{m} 相对 Actor 的无事故到达差为 {effect(comparison,'safe_success_rate')} pp，{assessment(comparison)}；碰撞差 {effect(comparison,'collision_rate')} pp，出界差 {effect(comparison,'offroad_rate')} pp。")
        gate_path=d/"target_safe_mppi_gate_probe.json"
        if gate_path.is_file():
            gp=json.loads(gate_path.read_text())
            lines.append(f"- {label} 前 16 个预定场景的首个合格拒绝动作有 {gp['n']} 例，放行后折扣 DDR 更高 {gp['n_higher_ddr']} 例，其中未增加事故事件 {gp['n_higher_ddr_no_added_incident']} 例；无事故到达救回 {gp['safe_rescued']}、损失 {gp['safe_lost']}。")
            lines.append(f"- 被拒动作的同快照首步干预见 [{label} 门控分支实测]({gate_path.relative_to(ROOT)})。")
    lines.extend(["","整回合评估给出部署效果。对单个被拒动作的判断限于同快照、同续跑策略的分支样本。","",
                  "## 独立场景复评","",independent_table,"","## 历史平台与退化","",(OUT/"CV4_DIAGNOSIS.md").read_text().replace("](../figures/","](figures/").replace("](../analysis/","](analysis/"),"",
                  "## 下一轮优先方向",""])
    policy_gain=pairs["best/target_reward_mppi-target_default"]
    fleet_gap=pairs["historical/all_ppo-default_actor"]
    if policy_gain["metrics"]["safe_success_rate"]["ci95"][0]>0:
        lines.append(f"优先验证以 Reward MPPI 为教师的策略蒸馏。在相同圈外目标车上，规划相对 Actor 的无事故到达差为 {effect(policy_gain,'safe_success_rate')} pp。下一轮可直接对照等预算、等数据条件下是否蒸馏，检查 Actor 能否保留规划救回的车辆。")
    else:
        lines.append(f"优先验证有限时域价值学习，给 Actor 与价值网络同步提供剩余时间。在同一条件下，最佳 Actor 的 Reward MPPI 无事故到达优势为 {effect(policy_gain,'safe_success_rate')} pp；历史全车 PPO 与 C_v4 的同场差为 {effect(fleet_gap,'safe_success_rate')} pp。结合历史未到达和超时分层，这可单独检验策略是否能在有限时间内兼顾推进和最后几米到达。该方向属于待验证假设。")
    lines+=["",f"去除 A/B 重复计入的 100K 公共前缀耗时，800K 唯一正式更新的训练用时 {sum(exclusive.values())/3600:.2f} 小时。各分支可恢复存档位于各自 checkpoints/resume.pt，最佳轻量权重为 {best['checkpoint']}。","",
            "训练首生轨迹同时保留事故帧数分布和事件次数分布，见 reports/training_cost_distributions.csv。图 cost_distributions 使用固定评估车队，避免比较训练场景抽样构成不同的分支。","",
            "## 曲线和数据",""]
    for f in ("safe_arrival_curve","incident_curves","safety_and_progress","cost_distributions","training_cost_distributions","budget_and_pid","actor_gradients","matched_rescues","distance_safe_arrival"):
        lines.append(f"![{f}](figures/{f}.png)\n")
    lines+=["完整固定评估、逐组 256 目标与圈外 224 目标指标见 learning_curve.csv、reports/deployments.csv。配对差、单位里程事故数及场景 Bootstrap 区间见 reports/paired_comparisons.csv。",""]
    import subprocess
    import sys
    subprocess.run([sys.executable, "-B", "-u", str(ROOT/"verify_runtime.py")], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-B", "-u", str(ROOT/"diagnose_initial.py")], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-B", str(ROOT/"decline_telemetry_pairs.py")], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-B", str(ROOT/"analysis/decline/driving_analysis.py")], cwd=ROOT, check=True)
    probe_snapshots = [
        ("cv4_stop", CV4/"checkpoints/resume.pt"),
        ("prefix_100k", ROOT/"prefix/checkpoints/resume_100k.pt"),
        *((f"{br}_300k", ROOT/br/"checkpoints/resume.pt") for br in ("A","B","C"))]
    input_probes = {}
    for label,checkpoint in probe_snapshots:
        subprocess.run([sys.executable, "-B", "-u", str(ROOT/"diagnose_actor_inputs.py"),
                        "--checkpoint", str(checkpoint), "--label", label], cwd=ROOT, check=True)
        input_probes[label] = json.loads((ROOT/f"analysis/actor_inputs/{label}.json").read_text())
    verified = json.loads((OUT/"verified_training_runtime.json").read_text())
    trace = verified["C"]["event_cost_to_pid"]
    observed = {row["updates"]: row for row in historical_costs}
    lines.extend(["## 运行口径与诊断", "",
                  f"逐个核对了 {len(evidence)} 个独立部署结果的权重路径、步数、模式、场景编号与分母。A/B 分叉前共用一个已标明来源的公共评估。历史 200K 六种模式均收录于 reports/deployments.csv。逐项来源见 [evaluation_sources.csv](analysis/run_identity/evaluation_sources.csv)。",
                  "", "C_v4 历史实际经验成本与 PID 的 100K 标定值", "",
                  table(["正式步数","动态经验成本","日志中的 PID 固定标定值","当批预测成本"],
                        [[k, f'{observed[k]["dynamic_c_emp"]:.5f}', f'{observed[k]["pid_anchor_in_metrics"]:.5f}', f'{observed[k]["cost_batch"]:.5f}'] for k in (100000,200000,500000,1000000,2000000,3000000,3252000) if k in observed]),
                  "", "动态列读取每行的 empirical.c_emp；两次实际 Replay 统计间的日志保留最近一次结果。metrics.empirical_cost 是标定传给 PID 的固定量，100K 更新当行的末次迭代指标可能在标定写入前记录。成本曲线使用动态列。",
                  ""])
    a_logs = [row for row in tele if row["branch"] == "A"]
    a_max_lambda = max(abs(row["lambda_eff"]) for row in a_logs)
    a_max_weighted = max(abs(row["g_C_weighted"]) for row in a_logs)
    if a_max_lambda != 0 or a_max_weighted != 0:
        raise ValueError("Unexpected explicit actor safety gradient in A")
    lines.append(f"A 分叉后的 {len(a_logs)} 个实测日志点中，|lambda_eff| 和 |g_C_weighted| 的最大值均为 0。各组仍联合更新即时成本网络与累计成本价值网络。")
    lines.extend(["训练和权重恢复的实测折扣与 Replay 容量", "",
                  table(["分支","核对存档步数","恢复后奖励折扣","恢复后成本折扣","训练 Replay 实际容量"],
                        [[br, val["updates"], val["reloaded_policy_actual"]["reward"], val["reloaded_policy_actual"]["cost"], val["actual_replay_capacity_training"]] for br,val in verified.items()]),
                  "", "Reward Q 的 TD 目标与 Reward MPPI 的估值读取 agent.discount；Safe MPPI 的想象轨迹分别使用奖励和成本折扣。",
                  "", f"C 组真实 Replay 首生轨迹 {trace['actual_chosen_trajectory']}。类别 0 是正常，1 是碰撞，2 是出界。首行是初始占位。",
                  "", f"原生类别序列 `{trace['native_event']}`", "", f"进入训练的成本标签 `{trace['stored_training_cost']}`",
                  "", f"完整近期池按原生事件起点重算经验成本 {trace['empirical_full_recent_pool']['c_emp_from_native_onsets']:.6f}，存档记录 {trace['empirical_logged']['c_emp']:.6f}。100K 标定值 {trace['calibration_100k_actual']['c_emp']:.6f}，最终调度预算 {trace['actor_pid_at_final_update']['d_k']:.6f}。即时网络、折扣累积价值及 PID 的实际输入与窗口证据见 [verified_training_runtime.json](reports/verified_training_runtime.json)。", ""])
    if (ROOT/"analysis/run_identity/C_event_100k.json").exists():
        lines.extend(["另存的 C 组 100K 整条 90 步首生轨迹为地图 1628、车辆 2419。第 27–38 步和第 78–89 步连续出界，两个区间分别只有首步训练成本为 1。见 [100K 原始类别与 Replay 标签](analysis/run_identity/C_event_100k.json)。", ""])
    import csv
    with (ROOT/"analysis/lifecycle/initial_incident_outcomes.csv").open(newline="") as f:
        lifecycle = [r for r in csv.DictReader(f) if r["scope"] == "all_agents" and r["scene_set"] == "fixed"
                     and r["mode"] == "default_actor" and r["source"] in ("A","B","C") and int(r["step"]) == 300000]
    if len(lifecycle) != 3:
        raise ValueError("Expected all three 300K fleets in lifecycle statistics")
    lines.extend(["在本次使用的原生 C 奖励循环中，首生到达的受控车在自己的 DDR 计算后立即清零 vx/vy。随后槽位若在 DDR 交通计算中选中该车，会读取清零后的速度。现有逐车数据不足以估算这个顺序对成绩的净影响。", "",
                  table(["固定 256 场景，300K","首动作前碰撞车","首动作前出界车","初始有事故、随后全程无事故且到达 / 1802"],
                        [[r["source"],r["init_collision"],r["init_offroad"],r["init_incident_then_safe_goal"]] for r in lifecycle]),
                  "", "源码行号、原生 reset 定义及各节点计数见 [NATIVE_LIFECYCLE.md](reports/NATIVE_LIFECYCLE.md)。", ""])
    values = []
    conditional = []
    start_costs = []
    for label, data in input_probes.items():
        p = data["sample_terminal_incidence"]
        terminal = data["by_outcome"]["arrival_actual_final_inputs"]
        values.append([label, f'{p["arrival_end_inputs"]}/{p["n_actor_inputs"]}',
                       f'{100*p["fraction"]:.3f}', f'{100*data["theoretical_terminal_incidence"]["mixture_arrival_actor_input_probability"]:.3f}',
                       f'{terminal["reward_q"]:.4f}', f'{terminal["cost_value"]:.4f}'])
        for outcome,desc in (("arrival","到达"),("timeout","超时")):
            life = data["complete_episode_starts"][outcome]
            start_costs.append([label, desc, *[f'{life[col]:.4f}' for col in ("finite","boot","cost_value")]])
            prediction = data["by_outcome"][outcome+"_all_actor_inputs"]
            conditional.append([label,desc,prediction["n"],*[f'{prediction[col]:.4f}' for col in ("finite","boot","cost_value","real_state_cost_value_matched")]])
    lines.extend(["### Actor 的 H+1 个输入与到达终态", "",
                  "用每个完整存档的 32 个批次、每批 256 个窗口重采样，另按存档全池与近期池中的合法起点计算精确采样概率。历史优化批的逐条索引未记录。实际到达位置来自真实轨迹，Actor 对应的潜状态由起点编码和三个真实动作的模型展开得到。", "",
                  table(["存档","对齐到达终态 / Actor 输入","抽样占比 %","该存档采样分布占比 %","终态 Reward Q","终态 CostValue"], values), "",
                  "同批状态按首生完整结局分层。有限经验成本计算从查询状态到记录终点的折扣成本。超时自举额外计入以真实最终观测估计的后续 Target CostValue；自然到达后的剩余成本为零。", "",
                  table(["存档","结局","状态数","有限经验成本","包含超时自举","Actor 输入 CostValue","对应真实编码 CostValue"], conditional), "",
                  "完整首生轨迹从起点起算，每种结局在该存档均匀无放回抽样最多 2,048 个回合。", "",
                  table(["存档","结局","整段有限折扣成本","含超时自举的成本","起点预测 CostValue"], start_costs), "",
                  "逐存档抽样口径与分层结果见 [Actor 输入诊断](analysis/actor_inputs)。", ""])
    lines.extend(["## 退化诊断", "", "逐节点对照已包含 C 按计划完成的全部固定评估；每 20K 的遥测、旧车队的成功翻转、同轨迹两种奖励折扣与近终点动作干预分别保留。", "",
                  "[全车驾驶与奖励组成](analysis/decline/behavior.md) · [训练遥测](analysis/decline/telemetry.md) · [配对翻转](analysis/decline/pairs.md) · [同轨迹折扣与 Q](analysis/decline/discount.md) · [阶段性解释](analysis/decline/SUMMARY.md)", ""])
    prep.update(training_runtime_evidence="reports/verified_training_runtime.json",
                evaluation_provenance="analysis/run_identity/evaluation_sources.csv",
                cv4_dynamic_empirical_cost="analysis/run_identity/cv4_empirical_cost.csv",
                actor_input_diagnostics={label:f"analysis/actor_inputs/{label}.json" for label in input_probes},
                initial_incidents="analysis/lifecycle/initial_incident_outcomes.csv",
                native_reward_order="reports/NATIVE_LIFECYCLE.md")
    write_json(ROOT/"summary.json",prep)
    report = ROOT/"REPORT_CV5.md"
    temporary = report.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(report)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("baseline","select","final"))
    args=cli.parse_args()
    if args.stage=="baseline":historical_benchmark()
    elif args.stage=="select":select(curves())
    else:full_report()
