"""Produce checkpoint tables and 20,000 paired scene resamples."""
import argparse
import csv
from io import StringIO
import json
from itertools import product

import numpy as np

from runtime import HERE, ARMS, MILESTONES, PROTOCOL, atomic, write_json
from evaluate_stage8 import METRICS


MODES=("actor_only","p1_safe_mppi")
FRAC=set(METRICS[:5])
LABELS={200000:"REPORT_STAGE8_0_SMOKE_200K.md",500000:"REPORT_STAGE8_1_PILOT_500K.md",
        1000000:"REPORT_STAGE8_1_PILOT_1M_SEED1.md"}


def csv_file(path,rows):
    f=StringIO()
    fields=list(dict.fromkeys(k for row in rows for k in row))
    w=csv.DictWriter(f,fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    atomic(path,lambda o:o.write(f.getvalue().encode()))


def compare(a,b,scope,seed):
    def keyed(x):
        keep=[r for r in x["scenarios"] if scope=="all" or not r["starts_inside_goal_radius"]]
        out={(r["scenario_id"],r["target_track_id"]):r for r in keep}
        assert len(out)==len(keep)
        return out
    aa,bb=keyed(a),keyed(b)
    assert aa.keys()==bb.keys() and len(aa)==(256 if scope=="all" else 224)
    idents=sorted(aa)
    assert [aa[k]["map_id"] for k in idents]==[bb[k]["map_id"] for k in idents]
    assert [aa[k]["starts_inside_goal_radius"] for k in idents]==[bb[k]["starts_inside_goal_radius"] for k in idents]
    scaling=np.array([100 if k in FRAC else 1 for k in METRICS])
    delta=np.array([[float(aa[k][f])-float(bb[k][f]) for f in METRICS] for k in idents])*scaling
    _,group,n=np.unique([aa[k]["map_id"] for k in idents],return_inverse=True,return_counts=True)
    rng=np.random.default_rng(seed)
    size=len(n)
    draws=PROTOCOL["evaluation"]["bootstrap_draws"]
    stat=np.zeros((draws,len(METRICS)))
    for lo in range(0,draws,500):
        counts=rng.multinomial(size,np.full(size,1./size),size=min(500,draws-lo))
        row_weight=counts[:,group]/(counts@n)[:,None]
        stat[lo:lo+len(counts)]=row_weight@delta
    lower,upper=np.percentile(stat,[2.5,97.5],axis=0)
    return [dict(metric=k,difference=float(d),ci95_lower=float(l),ci95_upper=float(u),unit="pp" if k in FRAC else "original",
                 pairs=len(aa),map_clusters=size,draws=draws) for k,d,l,u in zip(METRICS,delta.mean(0),lower,upper,strict=True)]


def report(end):
    out=HERE/"reports"
    data={}
    lines=[f"# From-Scratch P1-SPOWL · Seed 1 · H=5 · {end:,} 目标车步","",
           "训练期间使用冻结背景 PPO，在线采集三组皆为隐式 H=3 Safe MPPI。固定 256 开发场景含 224 个目标外起点。所有训练来自同一份 1,000 步随机探索存档。","",
           "| 步数 | 组 | 评估 | 256 无事故到达 | 224 无事故到达 | 256 到达率 | 碰撞率 | 出界率 | 原生事件 Cost | 折扣 Cost | 路线完成度 | 车速 m/s | DDR 回报 |",
           "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    overall,paired=[],[]
    for step in [x for x in MILESTONES if x<=end]:
        for arm in ARMS:
            for mode in (*MODES,"implicit_h3") if arm=="A" else MODES:
                dest=HERE/ARMS[arm]/"evaluations"/f"{step:08d}"/mode/"summary.json"
                a=json.loads(dest.read_text())
                data[step,arm,mode]=a
                for pop in ("all","outside"):
                    overall.append(dict(step=step,arm=arm,mode=mode,population=pop,**a[pop]))
                all_,out_=a["all"],a["outside"]
                lines.append(f"| {step:,} | {arm} | {mode} | {all_['n_safe_success']}/256 | {out_['n_safe_success']}/224 | "
                             f"{all_['success']:.2%} | {all_['collision_rate']:.2%} | {all_['offroad_rate']:.2%} | "
                             f"{all_['episode_cost']:.4f} | {all_['discounted_episode_cost']:.4f} | {all_['route_completion']:.3f} | "
                             f"{all_['average_speed']:.2f} | {all_['ddr_episode_return']:.4f} |")
        for mode,pop,(cand,base) in product(MODES,("all","outside"),(("C","B"),("B","A"),("C","A"))):
            stats=compare(data[step,cand,mode],data[step,base,mode],pop,PROTOCOL["evaluation"]["seed"])
            paired.extend(dict(step=step,mode=mode,population=pop,contrast=cand+"-"+base,**row) for row in stats)
    lines += ["","| 步数 | 评估 | 对比 | 224 目标外无事故到达差 pp [95% CI] |",
              "| ---: | --- | --- | ---: |"]
    for row in paired:
        if row["metric"]=="safe_success" and row["population"]=="outside":
            lines.append(f"| {row['step']:,} | {row['mode']} | {row['contrast']} | {row['difference']:+.2f} [{row['ci95_lower']:+.2f}, {row['ci95_upper']:+.2f}] |")
    lines += ["","区间使用单 Seed 1 的场景配对重采样。事件 Cost 为原生碰撞或出界步计数，折扣 Cost 采用 γ=0.997。DDR 为现有原生 C DDR-v1 每回合累计回报。",
              "", "各组训练日志记录了最近窗口的速度、动作饱和、OOD、梯度方向与 AL 项。以下是各组该节点累计训练耗时。",""]
    timings={}
    for arm in ARMS:
        path=HERE/ARMS[arm]/"logs"/f"at-{end:08d}.json"
        if path.exists():
            t=json.loads(path.read_text())
            timings[arm]=t
            lines.append(f"- {arm} 共 {t['training_seconds']/3600:.2f} 小时，梯度更新 {t['updates']:,} 次。")
    k=f"{end:08d}"
    csv_file(out/f"learning_curves_{k}.csv",overall)
    csv_file(out/f"paired_metrics_{k}.csv",paired)
    write_json(out/f"stage8_summary_{k}.json",dict(step=end,metrics=overall,paired=paired,training=timings))
    atomic(out/LABELS[end],lambda f:f.write(("\n".join(lines)+"\n").encode()))
    print("Stage report committed",out/LABELS[end],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",type=int,choices=tuple(LABELS))
    report(p.parse_args().step)
