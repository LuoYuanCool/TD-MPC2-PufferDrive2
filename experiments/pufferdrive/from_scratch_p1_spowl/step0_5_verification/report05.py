"""Finalize the Step 0.5 report and machine-readable gate status."""
import csv
from datetime import datetime
from io import StringIO

import numpy as np

from io05 import HERE, MASTER, PROTOCOL, atomic, dump
from assets import read


def stat(data):
    return dict(median=float(np.median(data)), p95=float(np.quantile(data,.95)))


def summary_grad(data):
    out = {}
    for h in ("1","3","5"):
        rows=[r[h] for r in data["batches"]]
        out[h]={}
        for arm in ("B","C"):
            win=[r[arm]["window"] for r in rows]
            out[h][arm]=dict(window_norm=stat([r["sum_norm"] for r in win]),
                             window_mass=stat([r["norm_sum"] for r in win]),
                             window_coherence=stat([r["coherence"] for r in win]),
                             window_step_p95=np.quantile([r["step_norm"] for r in win],.95,axis=0).tolist(),
                             terminal_channel_medians=np.median([r[arm]["terminal_channel_norm"] for r in rows],axis=0).tolist(),
                             gradient_reconstruction_worst=max(r[arm]["reconstruction_max_abs"] for r in rows))
        out[h]["time"] = dict(B_window_dots=float(np.median([r["B"]["window"]["cross_products"] for r in rows])),
                            delta_norm=float(np.median([r["temporal"] for r in rows])),
                            delta_cross=float(np.median([r["B_and_temporal_cross"] for r in rows])),
                            squared_error=max(r["C_squared_identity_error"] for r in rows))
    factors=[]
    for row in data["batches"]:
        r1,r5 = row["1"],row["5"]
        b1,b5=r1["B"]["whole"],r5["B"]["whole"]
        f=(b5["norm_sum"]/b1["norm_sum"], b5["coherence"]/b1["coherence"],
           (r5["C_total"]/r5["B_total"])/(r1["C_total"]/r1["B_total"]))
        ratio=r5["C_total"]/r1["C_total"]
        assert abs(np.prod(f)-ratio)<1e-6
        factors.append(f)
    return out,dict(zip(("mass","coherence","temporal"),(stat(v) for v in np.asarray(factors).T)))


def get(name):
    p=HERE/name
    return read(p) if p.exists() else None


def verdict(growth_h5,growth_h3,h5,h3,two,eng):
    gmax=PROTOCOL["growth_upper95_max"]
    groups = {}
    for h,g,p in ((5,growth_h5,h5),(3,growth_h3,h3)):
        m = g["C"]["ci95"][1] if g else None
        groups[h]=dict(growth_ci_upper=m,growth_status="PASS" if m is not None and m<=gmax else "FAIL" if m is not None else "PENDING",
                       physical_status=p["gates"][str(h)] if p else "PENDING")
    selected = next((h for h,row in groups.items() if row["growth_status"]==row["physical_status"]=="PASS"),None)
    if "PENDING" in {x for r in groups.values() for x in (r["growth_status"],r["physical_status"])} or not two:
        return "PENDING",None,groups
    if selected is None or two["status"]!="PASS":
        return "STOP",None,groups
    if eng is None:
        return "ENGINEERING_PENDING",selected,groups
    if eng["status"]!="PASS":
        return "STOP",None,groups
    return ("PASS_H5" if selected==5 else "ADJUST_TO_H3"),selected,groups


def formatted(v):
    return f"{v:.4f}" if v is not None else "缺失"


def main():
    grad=get("gradients.json")
    h3g=get("growth_exact_h3.json")
    h5=get("physical_h5_pure.json")
    h3=get("physical_h3_dev.json")
    two=get("two_hot.json")
    eng=get("engineering.json")
    state,h,groups=verdict(grad["growth"]["5"] if grad else None,h3g["growth"] if h3g else None,h5,h3,two,eng)
    now=datetime.now().astimezone().isoformat(timespec="seconds")
    dump("phase_status.json",dict(time=now,step0_5=state,selected_h=h,
                                 training_authorized=state in ("PASS_H5","ADJUST_TO_H3"),
                                 stage8_0="NOT_STARTED",stage8_1_500k="NOT_STARTED",stage8_1_1m="NOT_STARTED",
                                 formal_optimizer_steps=0,formal_trained_checkpoint_writes=0,
                                 isolated_initialization_exists=MASTER.exists(),gate=groups))
    if state in ("PENDING","ENGINEERING_PENDING"):
        print(now,state,groups,flush=True)
        return
    ledger,factors=summary_grad(grad)
    phys={"h5_unseen":h5,"h3_dev":h3}
    out=dict(status=state,selected_h=h,gate=groups,master=str(MASTER),master_seed=1,
             formal_optimizer_steps=0,formal_trained_checkpoint_writes=0,prior_checkpoint_writes=0,
             gradient_summary=ledger,matched_factors=factors,physical=phys,two_hot=two,engineering=eng,
             scene_growth_H5=grad["growth"]["5"],scene_growth_H3=h3g["growth"],
             exact_replay_gradient_N_scenes=grad["N_scenes"],
             provenance=dict(original_step0_initial_weights_saved=False,worktree_branch="main"))
    dump("step0_5_metrics.json",out)
    lines=["# From-Scratch P1-SPOWL v2.2 · Step 0.5", "",
           f"**裁决 {state}**", "",
           "原始 Step 0 的报告与 STOP 裁决保留。正式优化器更新 0 次，训练 checkpoint 写入 0 次。新写入一份冻结的未训练 Seed 1 初始化，供本轮复核使用。",
           "原始 Step 0 未存档其初始化权重。本轮复用原 32×256 锚点和共用噪声协议，以新的 Seed 1 初始化独立复核。指定运行目录实际位于 main 工作树，新增文件位于独立实验目录。",
           "",
           "| 视野 | C 逐步增长上限（95% CI 上端） | 物理门控 | 梯度增长门控 |",
           "| --- | ---: | --- | --- |"]
    for k,row in groups.items():
        lines.append(f"| H={k} | {formatted(row['growth_ci_upper'])} | {row['physical_status']} | {row['growth_status']} |")
    lines += ["", "逐时间步增长门槛在运行前冻结为 2.0。增长使用 96 个独立 Replay 场景的逐步 P95、对数线性趋势及 20,000 次场景重采样。H=3 使用自己的熵归一化重做同场景、同噪声估计。", "",
              f"C 组逐步增长因子在 H=5 为 {grad['growth']['5']['C']['factor']:.3f}，"
              f"95% CI [{grad['growth']['5']['C']['ci95'][0]:.3f}, {grad['growth']['5']['C']['ci95'][1]:.3f}]。"
              f"H=3 为 {h3g['growth']['C']['factor']:.3f}，"
              f"95% CI [{h3g['growth']['C']['ci95'][0]:.3f}, {h3g['growth']['C']['ci95'][1]:.3f}]。"
              "H=5 的逐步 P95 在第三步后回落。当前样本下，增长区间未能落入预定上限。", "",
              "## 梯度拆解", "",
              "| H | 分支 | 总梯度 P95 | 窗口范数和（中位） | 窗口合成范数（中位） | 相干比（中位） | 窗口逐步 P95 |",
              "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for index,(k,arms) in enumerate(ledger.items()):
        for arm in "BC":
            r=arms[arm]
            steps=", ".join(f"{v:.4f}" for v in r["window_step_p95"])
            lines.append(f"| {k} | {arm} | {grad['ratios'][arm]['p95'][index]:.5f} | {r['window_mass']['median']:.5f} | {r['window_norm']['median']:.5f} | {r['window_coherence']['median']:.4f} | {steps} |")
    maximum=max(ledger[k][a]["gradient_reconstruction_worst"] for k in ledger for a in "BC")
    lines += ["", f"全目标向量重构最大绝对差 {maximum:.2e}。Seed 1 的 H=5/H=1 总梯度 P95 比为 B {grad['ratios']['B']['H5_over_H1']:.4f} 倍、C {grad['ratios']['C']['H5_over_H1']:.4f} 倍。",
              "逐批乘法账本含末端项与熵项。以下各因子分别取中位数，完整逐批乘积可由原始账本复算。",
              "", "| 因子 | 中位数 |", "| --- | ---: |",
              f"| B 的梯度向量范数和增长 | {factors['mass']['median']:.4f} |",
              f"| B 的方向相干比变化 | {factors['coherence']['median']:.4f} |",
              f"| H=5 相对 H=1 的额外 BPTT 合成增益 | {factors['temporal']['median']:.4f} |",
              "", "32 批逐通道账本保留窗口 Reward、Geo、AL、Entropy 及末端 Q、Cost Value 与熵。共享 AL 链系数从总约束求得。当前未训练权重下 AL 未激活。",
              "", "## 物理独立性与 H=3 开发复核", "",
              "| 样本 | H | 位置误差 Δ m（95% CI） | 速度误差 Δ m/s（95% CI） |",
              "| --- | ---: | --- | --- |"]
    stream=StringIO()
    writer=csv.writer(stream)
    writer.writerow(("dataset","horizon","delta","signal","cosine_n","cosine_mean","cosine_ci_lo","cosine_ci_hi","agreement_n",
                     "agreement_mean","agreement_ci_lo","agreement_ci_hi","agreement_one_sided95_lower","cell_status"))
    for name,d in phys.items():
        for k,metrics in d["forecast_errors"].items():
            fields=[]
            for key in ("partner_position_m","partner_speed_mps"):
                a=metrics[key]["P1_minus_P0"]
                lo,hi=a["ci95"]
                fields.append(f"{a['mean']:.4f} [{lo:.4f}, {hi:.4f}]，N={a['N_scenes']}")
            lines.append(f"| {name}（{d['N_scenes']} 场景） | {k} | {fields[0]} | {fields[1]} |")
        for key,cell in d["directions"].items():
            horizon,delta=key.split("/")
            for quantity,r in cell.items():
                cos,ag=r["P1"]["cosine"],r["P1"]["agreement"]
                writer.writerow((name,horizon,delta,quantity,cos["N_scenes"],cos["mean"],*cos["ci95"],
                                 ag["N_scenes"],ag["mean"],*ag["ci95"],r["P1"]["agreement_lower_one_sided95"],r["status"]))
    lines += ["", "H=5 复用原 CRN 分支数据，剔除 3 个 P1 训练场景。H=3 的 96 个场景来自固定 256 开发集，场景清单与 P1 训练集零交集。区间均按场景配对。", "",
              "| 样本 | δ | 连续物理量 | 余弦均值 | 同向率单侧 95% 下界 | N | 门控 |",
              "| --- | ---: | --- | ---: | ---: | ---: | --- |"]
    for d,k in ((h5,5),(h3,3)):
        for key,cell in d["directions"].items():
            if not key.startswith(str(k)+"/"):
                continue
            for quantity,r in cell.items():
                a=r["P1"]
                lines.append(f"| H={k} | {key.split('/')[1]} | {quantity} | {formatted(a['cosine']['mean'])} | {formatted(a['agreement_lower_one_sided95'])} | {a['agreement']['N_scenes']} | {r['status']} |")
    lines += ["","## 工程门控与执行边界","",
              f"安全 two-hot 为 {two['status']}。1,024 个合法输入的三路最大前向差及 Logits 梯度差均为 {max(max(v.values()) for v in two['tolerances'].values()):.2e}。独立进程用 NaN 复现原版索引越界，安全编译版明确触发有限值断言。历史故障的原始输入未保存。",
              "","完整工程状态见 step0_5_metrics.json。" if eng else "视野门控已经触发硬停，编译完整更新、生命周期、吞吐与恢复的集成验证未执行。",
              "", "Stage 8.0 和 Stage 8.1 均未启动。" if state=="STOP" else "Step 0.5 已放行，Stage 8 正式结果独立落盘。"]
    atomic(HERE/"REPORT_STAGE8_STEP0_5.md",lambda f:f.write(("\n".join(lines)+"\n").encode()))
    atomic(HERE/"step0_5_physical_tables.csv",lambda f:f.write(stream.getvalue().encode()))
    print(now,state,groups,flush=True)


if __name__=="__main__":
    main()
