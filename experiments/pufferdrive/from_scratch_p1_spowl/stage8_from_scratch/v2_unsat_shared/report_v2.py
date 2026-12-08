"""Common-scene inference for C minus B and for the v2 bundle against old C."""
import argparse
import json
from unittest.mock import patch
from pathlib import Path

import numpy as np

from common_v2 import ROOT,OLD,DIRS,REPORTS,SHARED,EVAL_SEED,text,write_json
import stage8_report
from evaluate_stage8 import METRICS

MODES=("actor_only","p1_reward_mppi","p1_safe_mppi")
BY_ARM={**{a:ROOT/p for a,p in DIRS.items()},"old_C":OLD}
LABELS={"C":"C_v2_unsat","B":"B_v2_unsat","old_C":"旧 C_p1_bptt"}
FIELDS=("safe_success","success","collision_rate","offroad_rate","timeout_rate","clean_timeout",
        "route_completion","average_speed","episode_cost","ddr_episode_return")


def rd(p): return json.loads(p.read_text())


def join(path,seed=EVAL_SEED):
    x=rd(path)
    if "seed" in x:assert x["seed"]==seed
    if "evaluation_seed" in x:assert x["evaluation_seed"]==seed
    rows=[]
    for s in x["scenarios"]:
        m=s.copy()
        accident=bool(m["collision_rate"] or m["offroad_rate"])
        m["safe_success"]=bool(m["success"] and not accident)
        m["clean_timeout"]=bool(m["timeout_rate"] and not accident)
        if "episode_cost" not in m:m["episode_cost"]=m["collision_steps"]+m["offroad_steps"]
        if "discounted_episode_cost" not in m and "initial_discounted_cost" in m:m["discounted_episode_cost"]=m["initial_discounted_cost"]
        rows.append(m)
    assert len(rows)==256 and sum(not r["starts_inside_goal_radius"] for r in rows)==224
    return dict(scenarios=rows,source=str(path))


def estimate(rows,pop):
    rows=[r for r in rows if pop=="all" or not r["starts_inside_goal_radius"]]
    return dict(scenes=len(rows),clean_timeout_count=sum(r["clean_timeout"] for r in rows),
                safe_count=sum(r["safe_success"] for r in rows),
                values={key:float(np.mean([r[key] for r in rows])) for key in FIELDS if all(key in r for r in rows)})


def values(rows):
    for name,s in rows:
        for pop,p in s["groups"].items():
            m=p["values"]; n=p["scenes"]
            fields=[f"{p['safe_count']}/{n} ({100*m['safe_success']:.2f}%)",
                    *[f"{m[key]:.2%}" for key in ("success","collision_rate","offroad_rate","timeout_rate")],
                    str(p["clean_timeout_count"]),f"{m['route_completion']:.2%}",f"{m['average_speed']:.2f}",
                    f"{m['episode_cost']:.2f}", f"{m['ddr_episode_return']:.2f}" if "ddr_episode_return" in m else "—"]
            yield f"| {s['step']:,} | {name} | {s['mode']} | {n} | "+" | ".join(fields)+" |"


def report(end):
    pts=(100000,200000) if end==200000 else (100000,)
    full={}
    named=[]
    all_pairs=[]
    def pair(step,mode,label,a,b):
        with patch.object(stage8_report,"METRICS",(*METRICS,"clean_timeout")),patch.object(stage8_report,"FRAC",stage8_report.FRAC|{"clean_timeout","route_completion"}):
            for pop in ("all","outside"):
                rows=stage8_report.compare(a,b,pop,EVAL_SEED)
                all_pairs.extend(dict(step=step,mode=mode,comparison=label,population=pop,**row) for row in rows)

    refs=(("扁平 DDR-v1 · 隐式 MPPI","native_multiagent_ddr_v1/evaluations/mppi-00100000.json"),
          ("PPR-v1 · 隐式 MPPI","ppr_v1/evaluations/step-00100000.json"))
    for step in pts:
        for mode in MODES:
            for name,parent in BY_ARM.items():
                if name=="old_C" and mode=="p1_reward_mppi":
                    continue
                p=parent/"evaluations"/f"{step:08d}"/mode/"summary.json"
                j=join(p)
                full[step,name,mode]=j
                named.append((LABELS[name],dict(step=step,mode=mode,source=str(p),
                                               groups={pop:estimate(j["scenarios"],pop) for pop in ("all","outside")})))
            for base,label in (("B","C_v2 − B_v2"),("old_C","C_v2 − old C")):
                if (step,base,mode) in full:
                    pair(step,mode,label,full[step,"C",mode],full[step,base,mode])
        for arm in ("B","C"):
            for left,right,label in (
                ("p1_reward_mppi","actor_only","Reward-only − Actor-only"),
                ("p1_safe_mppi","p1_reward_mppi","Safe − Reward-only"),
            ):
                pair(step,left,f"{LABELS[arm]} · {label}",full[step,arm,left],full[step,arm,right])
        if step==100000:
            for name,rel in refs:
                p=ROOT.parents[1]/rel
                if p.exists():
                    j=join(p)
                    named.append((name,dict(step=step,mode="历史隐式 MPPI",source=str(p),
                                          groups={pop:estimate(j["scenarios"],pop) for pop in ("all","outside")})))
    historical=REPORTS/"historical_spowl_actor_only_ref.json"
    if historical.exists():
        d=rd(historical)
        for n,ref in d.items():
            if ref["status"]!="complete":continue
            rows=ref["scenarios"]
            for row in rows:
                row["clean_timeout"]=bool(row["timeout_rate"] and not (row["collision_rate"] or row["offroad_rate"]))
            named.append(("历史 Structured SPOWL · 不同步数",
                          dict(step=int(n),mode="Actor-only",source=str(historical),
                               groups={pop:estimate(rows,pop) for pop in ("all","outside")})))
    timeline={}
    for arm in ("B","C"):
        observations=[json.loads(line) for line in (BY_ARM[arm]/"logs/telemetry.jsonl").open()]
        timeline[arm]=[d for d in observations if d["type"]=="mechanism" and d["step"]<=end]
    stem="REPORT_STAGE8_V2_100K" if end==100000 else "REPORT_STAGE8_V2_150K_200K"
    meta=SHARED/"C_150K_promotion.json"
    result=dict(end=end,paired=all_pairs,metrics=named,telemetry=timeline,
                promotion=rd(meta) if meta.exists() else None,unit="scene-cluster draws within Seed 1")
    write_json(REPORTS/(stem+".json"),result)
    main_metrics=("safe_success","success","collision_rate","offroad_rate","route_completion","episode_cost")
    comparison_rows={}
    for row in all_pairs:
        key=(row["step"],row["mode"],row["comparison"],row["population"])
        comparison_rows.setdefault(key,{})[row["metric"]]=row
    def comparison_table(scope):
        lines=["| 步数 | 模式 | 对比 | 无事故到达 | 总到达 | 碰撞 | 出界 | 路线完成度 | Episode Cost |",
               "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for (step,mode,label,population),metrics in comparison_rows.items():
            if population!=scope:
                continue
            cells=[f"{a['difference']:+.2f} [{a['ci95_lower']:+.2f}, {a['ci95_upper']:+.2f}]"
                   for a in (metrics[k] for k in main_metrics)]
            lines.append(f"| {step:,} | {mode} | {label} | "+" | ".join(cells)+" |")
        return lines
    lines=[f"# P1-SPOWL v2 单因素对照 · {end:,} 目标车环境步","",
           "C_v2 与 B_v2 共用初始化、初始探索 Replay、标准差边界和同一 λ_sat。两组的差值对应是否保留物理跨步梯度。新旧 C 的差值对应标准差收紧和均值正则组成的干预包。",
           "若封顶于 150K，完整闭环对比来自 100K，150K 只包含机制诊断。",
           "", "| 步数 | 模型 | 规划模式 | 场景 | 无事故到达 | 总到达 | 碰撞 | 出界 | 超时 | 无事故超时数 | 路线完成度 | 车速 | 事件 Cost | DDR |",
           "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
           *values(named),"",
           "Reward-only 与 Safe 使用相同的 P1 物理滚推、Reward Head 和末端 Reward Q。Reward-only 按奖励选精英，直接执行规划动作。",
           "", "## 224 目标外场景配对差", "", *comparison_table("outside"),
           "", "## 256 全部场景配对差", "", *comparison_table("all"), "",
           "比例和路线完成度的差值用百分点表示，Episode Cost 保留原单位。",
           "所有配对区间使用 20,000 次场景聚类 Bootstrap。配对按场景与目标车，统计结论限于 Seed 1 的场景变化。",
           "", "## 动作与梯度轨迹", "",
           "| 组 | 步数 | J=0 | J<0.001 | J P5/P50/P95 | 绝对均值 P50/P95/Max | 绝对采样 P50/P95/Max | 加速 / 制动 / 转向饱和 | ρ_presat / ρ_presat,total | cos 窗口局部/跨步 | cos 窗口/末端 |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    fmt=lambda x:f"{x:.3f}" if x is not None else "—"
    for arm,x in timeline.items():
        for d in x:
            if (d["step"]%50000) and not d.get("initial_only"):continue
            a=d["trajectory_actual_sampling"];j=a["jacobian"]["all"];m=d["mean"]
            rates=" / ".join(f"{a['saturated'][k]:.2%}" for k in ("accel","brake","steering"))
            spread=lambda x,keys:" / ".join(fmt(x[k]) for k in keys)
            lines.append(f"| {arm} | {d['step']:,} | {j['exact_zero']:.3%} | {j['lt_1e3']:.3%} | "
                         f"{spread(j,('P5','P50','P95'))} | {spread(a['mu_raw_abs']['all'],('P50','P95','max'))} | "
                         f"{spread(a['u_raw_abs']['all'],('P50','P95','max'))} | {rates} | "
                         f"{fmt(m['rho_presat'])} / {fmt(m['rho_presat_total'])} | {fmt(m['cos_win_local_temporal'])} | {fmt(m['cos_window_terminal'])} |")
    lines += ["", "## 物理梯度分解", "",
              "B 的跨步分量来自同一权重和样本上打开跨步梯度的只读反事实探针。B 实际更新只使用局部分量。",
              "",
              "| 组 | 步数 | 窗口局部 | 窗口跨步 | 末端局部 | 末端跨步 | ρ_AL | Reward / Geo / AL / Entropy / Presat 梯度范数 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm,observations in timeline.items():
        for d in observations:
            if d["step"] not in (1000,50000,100000,150000,200000):
                continue
            names=("G_win_local","G_win_temporal","G_term_local","G_term_temporal","rho_AL")
            channels=" / ".join(f"{np.mean([q['channel_norms'][k] for q in d['details']]):.3g}"
                                for k in ("reward","geo","AL","entropy","presat"))
            lines.append(f"| {arm} | {d['step']:,} | "+" | ".join(fmt(d["mean"][k]) for k in names)+f" | {channels} |")
    lines += ["",f"各 OOD 特征块、完整分位数、实际采样与梯度明细见 [{stem}.json]({stem}.json)。"]
    text(REPORTS/(stem+".md"),"\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("end",type=int,choices=(100000,150000,200000))
    report(p.parse_args().end)
