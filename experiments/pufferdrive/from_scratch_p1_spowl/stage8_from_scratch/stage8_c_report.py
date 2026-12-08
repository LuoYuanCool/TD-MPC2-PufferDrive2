"""Single-arm milestone metrics, scene-cluster intervals, and telemetry curves."""
import argparse
import json
import os

import numpy as np

from evaluate_stage8 import METRICS, frozen_cohort
from runtime import ARMS, HERE, MILESTONES, PROTOCOL, assets, atomic, write_json
from stage8_report import FRAC, csv_file


C=HERE/ARMS["C"]
SCALES={k:100. if k in FRAC else 1. for k in METRICS}
MODES={"actor_only":"Actor-only","p1_safe_mppi":"H=5 P1 Safe MPPI"}
LABELS={200000:"200K",500000:"500K",1000000:"1M"}
METRIC_LABELS={"safe_success":"无事故到达 %","success":"总到达 %","collision_rate":"碰撞 %","offroad_rate":"出界 %",
               "episode_cost":"事件 Cost","discounted_episode_cost":"折扣 Cost","route_completion":"路线完成度",
               "average_speed":"车速 m/s","ddr_episode_return":"DDR 回报","native_episode_return":"原生回报","timeout_rate":"超时 %"}


def read(path):
    return json.loads(path.read_text())


def aligned(rows,cohort):
    def key(r):
        return r["scenario_id"],int(r["target_track_id"])
    seen={key(r):r for r in rows}
    assert len(seen)==len(rows)==len(cohort)==256 and set(seen)==set(map(key,cohort))
    out=[]
    for reference in cohort:
        row=seen[key(reference)]
        assert row["map_id"]==reference["map_id"]
        assert abs(row["start_goal_distance"]-reference["start_goal_distance"])<1e-4
        assert bool(row["starts_inside_goal_radius"])==(reference["start_goal_distance"]<2)
        out.append(row)
    assert sum(not r["starts_inside_goal_radius"] for r in out)==224
    return out


def bootstrap(rows,scope):
    selected=[r for r in rows if scope=="all" or not r["starts_inside_goal_radius"]]
    n=256 if scope=="all" else 224
    assert len(selected)==n
    metrics=[k for k in METRICS if all(r.get(k) is not None for r in selected)]
    x=np.asarray([[float(r[k])*SCALES[k] for k in metrics] for r in selected],dtype=np.float64)
    assert np.isfinite(x).all()
    _,map_ix,counts=np.unique([r["map_id"] for r in selected],return_inverse=True,return_counts=True)
    m=len(counts)
    total=PROTOCOL["evaluation"]["bootstrap_draws"]
    rng=np.random.default_rng(PROTOCOL["evaluation"]["seed"])
    draws=np.empty((total,len(metrics)))
    for j in range(0,total,500):
        sample=rng.multinomial(m,np.full(m,1./m),size=min(500,total-j))
        draws[j:j+len(sample)]=sample[:,map_ix] @ x / (sample@counts)[:,None]
    lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
    result={k:dict(mean=float(v),lo=float(l),hi=float(h)) for k,v,l,h in zip(metrics,x.mean(0),lo,hi,strict=True)}
    return dict(n=n,map_clusters=m,bootstrap_draws=total,success_count=sum(r["success"] for r in selected),
                safe_count=sum(r["safe_success"] for r in selected),metrics=result)


def history(end,cohort):
    struct=assets.EXPERIMENTS/"native_multiagent_ddr_v1_struct_enc_10m/evaluations"
    choices=[(f"Structured TD-MPC2 MPPI {LABELS[step]}",step,"MPPI",struct/f"mppi-{step:08d}.json")
             for step in (500000,1000000) if step<=end]
    choices += [(f"Structured SPOWL 10M {label}",10_000_000,label,assets.SPOWL/"evaluations"/mode/"step-10000000.json")
                for mode,label in (("actor_only","Actor-only"),("full_spowl","隐式 H=3 MPPI"))]
    out,unavailable=[],[]
    for name,step,mode,path in choices:
        if not path.exists():
            unavailable.append(dict(reference=name,reason="缺少已存档逐场景结果",path=str(path)))
            continue
        source=read(path)
        try:
            assert source["evaluation_seed"]==PROTOCOL["evaluation"]["seed"]
            rows=aligned(source["scenarios"],cohort)
        except (AssertionError,KeyError,ValueError):
            unavailable.append(dict(reference=name,reason="场景、目标车、初始距离或评估种子未能完全对齐",path=str(path)))
            continue
        common=[]
        for r in rows:
            item=dict(r)
            item["safe_success"]=bool(r["success"] and not (r["collision_rate"] or r["offroad_rate"]))
            item["episode_cost"]=r.get("episode_cost",r["collision_steps"]+r["offroad_steps"])
            item["discounted_episode_cost"]=r.get("initial_discounted_cost")
            common.append(item)
        out.append(dict(label=name,step=step,mode=mode,source=str(path),
                        populations={p:bootstrap(common,p) for p in ("all","outside")}))
    return out,unavailable


def telemetry(end):
    path=C/"logs/telemetry.jsonl"
    values={}
    with path.open() as f:
        for line in f:
            r=json.loads(line)
            t=r["step"]
            if t>end:
                continue
            row=values.setdefault(t,dict(step=t))
            kind=r["type"]
            if kind=="training_10k":
                row.update(sps=r["sps"],actor_loss=r["means"]["pi_loss"],critic_loss=r["means"]["total_loss"])
                for label,g in r["gradients"].items():
                    row.update({f"{label}_{k}":v for k,v in g.items()})
            elif kind=="action_distribution":
                for k in ("pre_tanh_abs_mean","pre_tanh_abs_p95","action_std_mean","throttle_saturation","steering_saturation","saturation"):
                    row[k]=r[k]
            elif kind=="ood_and_attribution":
                for time,blocks in r["ood"].items():
                    for name,item in blocks.items():
                        for key in ("mahalanobis_over_p99","knn_over_p99"):
                            row[f"{time}_{name}_{key}"]=item.get(key)
                for k in ("rho_AL","rho_geo","g","frac_psi_active","lambda_","mu"):
                    row[k]=r[k]
                for k,v in r["channel_means"].items():
                    row[f"G_{k}"]=v
                for key in ("cos_win_local_temporal","cos_total_local_temporal","cos_window_terminal"):
                    items=[b["temporal"][key] for b in r["batches"] if b["temporal"][key] is not None]
                    row[key]=float(np.mean(items)) if items else None
                for key in ("win_local","win_temporal","term_local","term_temporal"):
                    row[key]=float(np.mean([b["temporal"][key] for b in r["batches"]]))
    return [values[k] for k in sorted(values)]


def draw(path,rows):
    os.environ.setdefault("MPLCONFIGDIR","/tmp/from_scratch_p1_spowl_cache/mpl")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    f,axs=plt.subplots(3,2,figsize=(12.5,10),layout="constrained")
    colors=plt.rcParams["axes.prop_cycle"].by_key()["color"]

    def trend(ax,fields,title,fraction=False):
        for i,(key,label) in enumerate(fields):
            pts=[(r["step"]/1000.,r[key]) for r in rows if r.get(key) is not None]
            if pts:
                x,y=zip(*pts)
                ax.plot(x,np.array(y)*(100 if fraction else 1),marker="o",ms=3,
                        color=colors[i%len(colors)],label=label)
        ax.set_title(title,loc="left")
        ax.set_xlabel("Target-car environment steps (thousands)")
        ax.grid(alpha=.22)
        if ax.lines:
            ax.legend(fontsize=8,loc="best")

    for ax,metric,title in zip(axs[0],("mahalanobis_over_p99","knn_over_p99"),("Mahalanobis > Stage 1 P99 (%)","5NN > Stage 1 P99 (%)")):
        keys=[(f"{time}_{block}_{metric}",f"{mode} {name}") for time,mode in (("real/H0","Replay t=0"),("imagined/H5","P1 H=5"))
              for block,name in (("partner_interaction","partner"),("ego_nearest","nearest"))]
        trend(ax,keys,title,True)
    trend(axs[1,0],[(k+"_saturation",k) for k in ("throttle","steering")]+[("saturation","combined")],"Action saturation |a| > 0.95 (%)",True)
    trend(axs[1,1],[(k,v) for k,v in (("cos_win_local_temporal","window local/temporal"),("cos_total_local_temporal","total local/temporal"),("cos_window_terminal","window/terminal"))],"Gradient cosine")
    axs[1,1].set_ylim(-1.03,1.03)
    trend(axs[2,0],[("frac_psi_active","AL active")],"Augmented Lagrangian activation (%)",True)
    trend(axs[2,1],[(k,v) for k,v in (("lambda_","lambda"),("mu","mu"),("g","constraint gap"),("rho_AL","AL/reward gradient norm"))],"Constraint state")
    f.suptitle("C · P1 Phys-BPTT · H=5 · Seed 1")
    atomic(path,lambda stream:f.savefig(stream,format="png",dpi=150))
    plt.close(f)


def table_rows(blocks):
    labels=[k for k in METRIC_LABELS if k not in ("timeout_rate","native_episode_return")]
    lines=["| 模型 | 目标车步 | 评估 | 场景 | " + " | ".join(METRIC_LABELS[k] for k in labels) + " |",
           "| --- | ---: | --- | ---: | " + " | ".join("---:" for _ in labels) + " |"]
    for b in blocks:
        for scope,a in b["populations"].items():
            cells=[]
            for k in labels:
                v=a["metrics"].get(k)
                if v is None:
                    cells.append("缺失")
                    continue
                count=f"{a['safe_count']}/{a['n']}，" if k=="safe_success" else ""
                cells.append(f"{count}{v['mean']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]")
            lines.append(f"| {b['label']} | {b['step']:,} | {b['mode']} | {a['n']} | " + " | ".join(cells) + " |")
    return lines


def report(end):
    out=HERE/"reports"
    label=LABELS[end]
    cohort=frozen_cohort()
    measurements=[]
    for step in MILESTONES:
        if step>end:
            break
        for key,mode in MODES.items():
            path=C/"evaluations"/f"{step:08d}"/key/"summary.json"
            file=read(path)
            assert (file["arm"],file["step"],file["mode"],file["seed"])==("C",step,key,PROTOCOL["evaluation"]["seed"])
            rows=aligned(file["scenarios"],cohort)
            measurements.append(dict(label="C",step=step,mode=mode,source=str(path),
                                     populations={s:bootstrap(rows,s) for s in ("all","outside")}))
    baselines,unavailable=history(end,cohort)
    raw=[]
    for b in measurements+baselines:
        for scope,a in b["populations"].items():
            for k,v in a["metrics"].items():
                raw.append(dict(model=b["label"],step=b["step"],mode=b["mode"],population=scope,n=a["n"],
                                map_clusters=a["map_clusters"],bootstrap_draws=a["bootstrap_draws"],metric=k,**v))
    csv_file(out/f"stage8_c_only_{label}_metrics.csv",raw)
    curves=telemetry(end)
    curve_name=f"stage8_c_only_{label}_curves"
    csv_file(out/(curve_name+".csv"),curves)
    draw(out/(curve_name+".png"),curves)
    training=read(C/"logs"/f"at-{end:08d}.json")
    write_json(out/f"stage8_c_only_{label}_summary.json",dict(step=end,seed=1,horizon=5,training=training,
               measurements=measurements,archived_references=baselines,unavailable_references=unavailable))
    lines=[f"# Stage 8 C-only · {label} · H=5 · Seed 1","",
           f"C 组累计 {end:,} 个目标车环境步、{training['updates']:,} 次优化器更新，训练用时 {training['training_seconds']/3600:.2f} 小时。",
           "训练使用隐式 H=3 Safe MPPI 采集器。固定开发验证集共 256 个场景，其中 224 个目标外起点。每个区间采用 20,000 次场景聚类 Bootstrap，反映 Seed 1 的场景变化。",
           "", "## C 组闭环演进", "", *table_rows(measurements), "",
           "事件 Cost 为碰撞或出界步数，折扣 Cost 使用 γ=0.997。DDR 为原生仿真中逐步累计的 DDR-v1 回报。",
           "", "## 历史参考", "",
           "以下已存结果具有相同场景、目标车、初始目标距离和评估种子。策略、规划器和训练预算见各行。",
           "",*table_rows(baselines)]
    if unavailable:
        lines += [""]+[f"- {x['reference']}。{x['reason']}。" for x in unavailable]
    lines += ["","## 训练遥测","",f"![C 组训练遥测]({curve_name}.png)","",
              f"[遥测数值]({curve_name}.csv) · [置信区间明细](stage8_c_only_{label}_metrics.csv)",
              "","梯度余弦以同一批 C 模型参数和 Replay 为基准，比较局部 detach 与跨步反传。OOD 和余弦用于记录训练过程。"]
    atomic(out/f"REPORT_STAGE8_C_ONLY_{label}.md",lambda f:f.write(("\n".join(lines)+"\n").encode()))
    print("C-only report committed",out/f"REPORT_STAGE8_C_ONLY_{label}.md",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",type=int,choices=tuple(LABELS))
    report(p.parse_args().step)
