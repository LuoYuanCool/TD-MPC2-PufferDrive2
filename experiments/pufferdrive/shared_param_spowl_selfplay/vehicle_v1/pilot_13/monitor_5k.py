"""Read-only Pilot13 log consumer. Outputs only the local monitoring report."""
import argparse
import csv
import fcntl
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
BASE = RUNS / "s1"
LOGS = BASE / "C/logs"
REF = ROOT.parent / "pilot_12/runs/s1"
REPORT = ROOT / "MONITOR_5K.md"
CFG = json.loads((ROOT / "experiment.json").read_text())
START, WARM = CFG["start_updates"], CFG["warmup_world_steps"]
N, PERIOD = CFG["parallel_envs"], 5000


def read(path):
    with path.open() as src:
        return list(csv.DictReader(src))


def records(name):
    with (LOGS / (name + ".jsonl")).open("rb") as src:
        for line in src:
            if line.endswith(b"\n"):
                yield json.loads(line)


def roster():
    return {(int(r["map_id"]), int(r["track_id"])):
            (int(r["slot"]), r["is_sdc"] == "True" and float(r["initial_distance"]) >= 2)
            for r in read(ROOT.parent / "manifests/train.csv")}


def summarize(samples, vehicles):
    if not samples:
        return []
    limit = samples[-1]["step"]
    events = ((e["step"], code) for e in records("events") if e["step"] <= limit for code in e["codes"])
    lives = (e for e in records("episodes") if e["world_steps"] - WARM <= limit)
    by_step = defaultdict(list)
    for e, (step, code) in zip(lives, events, strict=True):
        assert step == e["world_steps"] - WARM
        assert (e["episode_cost"] > 0) == (code in (1, 2))
        assert (code == 0) == (e["success"] and not e["episode_cost"])
        if step - e["episode_length"] * N < START:
            continue
        slot, ego = vehicles[e["map_id"], e["track_id"]]
        assert slot == e["agent_slot"]
        by_step[(step-1)//PERIOD].append((code, ego, e["ddr_v4_return"]))
    ref = {int(r["step"]):float(r["safe_pct"]) for r in read(REF/"windows5k.csv") if r["group"]=="D"}
    rows, last = [], 0
    for i, w in enumerate(samples, 1):
        k, m = w["step"], w["metrics"]
        assert k == START + i * PERIOD
        group = by_step[k//PERIOD-1]
        all_codes = [c for c, _, _ in group]
        ego_codes = [c for c, ego, _ in group if ego]
        a, b = [[codes.count(j) for j in range(4)] for codes in (all_codes, ego_codes)]
        rows.append(dict(step=k, counts=a, ego=b, raw=mean(r for _, _, r in group),
                         ref=ref[k], speed=PERIOD/(w["seconds"]-last), peak=w["peak_gib"],
                         rolling=m["p_obs"], budget=m["d_k"]*CFG["safety"]["b_P"],
                         lam=m["lambda_eff"], loss=m["total_loss"], grad=m["pi_grad_norm"]))
        last = w["seconds"]
    return rows


def fraction(c):
    return f"{c[0]/sum(c):.2%} ({c[0]}/{sum(c)})" if sum(c) else "—"


def online(r):
    a, b = r["counts"], r["ego"]
    delta = 100*a[0]/sum(a)-r["ref"]
    return (f"| {r['step']//1000}k | {fraction(a)} | {delta:+.2f} | {fraction(b)} "
            f"| {(a[1]+a[2])/sum(a):.2%} | {a[1]}/{a[2]}/{a[3]} | {b[1]}/{b[2]}/{b[3]} "
            f"| {r['raw']:.3f} | {r['rolling']:.2%} | {r['budget']:.2%} | {r['lam']:.4f} "
            f"| {r['loss']:.4f} | {r['grad']:.4f} | {r['speed']:.1f} |")


def evaluations(path):
    data = read(path)
    for r in data:
        if r["subset"] != "all":
            continue
        score = float(r["C_safe_pct"])
        comparison = "— | — | —"
        if r.get("D_safe_pct"):
            comparison = (f"{float(r['D_safe_pct']):.2f}% | {float(r['delta_pp']):+.2f} | "
                          f"[{float(r['low95_pp']):+.2f}, {float(r['high95_pp']):+.2f}]")
        yield (f"| {int(r['step'])//1000}k | {r['split']} | {r['C_safe']}/{r['n']} | "
               f"{score:.2f}% | {comparison} |")
    final = {(r["split"], r["subset"]): r for r in data if int(r["step"]) == CFG["route_end"]}
    if ("test", "all") not in final:
        return
    yield ""
    yield "### 300k 失败原因和长路线表现"
    yield ""
    yield ("失败数按碰撞、越界、超时排列，统计各集合全部样本。长路线按初始距离至少 100 米划分。"
           "区间只反映场景抽样的不确定性，本次仅训练了一个随机种子。")
    yield ""
    yield "| 集合 | C 失败数 | D 失败数 | 长路线数 | 长路线 C | 长路线 D | 长路线差值（百分点） |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for split, label in [("test", "WOMD 测试"), ("replication", "WOMD 复验"),
                         ("self", "自博弈主车"), ("self_all", "自博弈全车")]:
        a, b = final[split, "all"], final[split, "long"]
        counts = ["/".join(a[f"{arm}_{reason}"] for reason in ("collision", "offroad", "timeout"))
                  for arm in ("C", "D")]
        yield (f"| {label} | {counts[0]} | {counts[1]} | {b['n']} | {float(b['C_safe_pct']):.2f}% "
               f"| {float(b['D_safe_pct']):.2f}% | {float(b['delta_pp']):+.2f} |")


def publish(rows, scores, phase):
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    totals = [list(map(sum, zip(*(r[key] for r in rows)))) for key in ("counts", "ego")]
    overall = (f"已完成 {len(rows)} 个窗口。按车辆累计，全车安全到达 **{fraction(totals[0])}**，"
               f"主车 **{fraction(totals[1])}**。这里汇总了训练期间持续变化的策略，固定场景评估使用指定步数的模型。")
    lines = ["# Pilot13 · C 组每 5k 步报告", "", f"北京时间 {now} 更新 · 种子 1 · {phase}", "",
             "## 固定场景评估", "", "C 为 Pilot13，D 为 Pilot12 对照。仅比较同一步数和相同车辆。差值及场景配对 95% 区间以百分点计。", "",
             "| 步数 | 集合 | C 安全到达 | C 到达率 | D 到达率 | C − D | 95% 区间 |",
             "|---:|---|---:|---:|---:|---:|---:|", *scores, "",
             "## 在线自博弈", "",
             overall, "",
             "从 200k 分支到 300k。按首条轨迹结束时间分窗，剔除跨过 200k 的轨迹。主车仅含初距至少 2 米的 SDC。安全到达要求无碰撞、无越界。",
             "全车和主车的失败数依次为首次碰撞、首次越界、无事故超时。较 D 为同期全车安全到达率差，单位为百分点。在线车辆构成不同，差值仅供观察。",
             "滚动事故率为控制器最近 2,048 辆车的反馈。回报为每车平均 DDR-v4 回报。损失与策略梯度在每个 5k 节点采样。", "",
             "| 步数 | 全车安全到达 | 较 D | 主车安全到达 | 全车事故率 | 全车失败数 | 主车失败数 | 回报 | 滚动事故率 | 预算 | λ | 总损失 | 策略梯度 | 步/秒 |",
             "|" + "---:|"*14, *(online(r) for r in reversed(rows))]
    temp = REPORT.with_suffix(".tmp")
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(REPORT)
    print(now, phase, flush=True)


def status():
    recent = [(RUNS / f"{name}.log") for name in ("train", "eval", "mechanism")]
    logs = [p.read_text(errors="replace")[-3000:] if p.exists() else "" for p in recent]
    if "Diagnostics ready" in logs[1]:
        return "训练、评估和诊断已完成", True
    # The standalone diagnostic retry writes its own log and final paired CSV.
    retry = RUNS / "mechanism48.log"
    paired = RUNS / "mechanism_paired.csv"
    if "Scores ready" in logs[1] and retry.exists():
        if "Traceback (" in retry.read_text(errors="replace")[-3000:]:
            return "训练和评估完成，机制诊断重跑异常", False
        if paired.exists() and paired.stat().st_mtime >= retry.stat().st_mtime and read(paired):
            return "训练、评估和诊断已完成（机制诊断按每批 48 个场景重跑）", True
        return "训练和评估完成，机制诊断按每批 48 个场景重跑中", False
    if "Scores ready" in logs[1] and "Traceback (" in logs[2]:
        return "训练和评估完成，机制诊断异常", False
    if any("Traceback (" in s or "Error:" in s or "Paused C" in s for s in logs):
        return "日志出现异常或暂停，请核查", False
    if "Scores ready" in logs[1]:
        return "评估完成，等待机制诊断", False
    if (LOGS/"complete.json").exists():
        return "训练完成，等待终点评估", False
    if time.time()-max(recent[0].stat().st_mtime,(LOGS/"episodes.jsonl").stat().st_mtime)>600:
        return "训练日志超过 10 分钟未更新", False
    return "训练中", False


def main(watch):
    vehicles = roster()
    previous = None
    while True:
        try:
            samples = list(records("windows"))
            scores = BASE / "scores.csv"
            phase, done = status()
            signature = len(samples), scores.stat().st_mtime_ns if scores.exists() else None, phase
            if signature != previous:
                rows = summarize(samples, vehicles)
                for r in rows[previous[0] if previous else 0:]:
                    print(online(r), flush=True)
                publish(rows, evaluations(scores) if scores.exists() else [], phase)
                previous = signature
            if not watch or done:
                break
        except (AssertionError, ValueError, KeyError, OSError) as error:
            if not watch:
                raise
            print("日志校验或更新失败，稍后重试", repr(error), flush=True)
        time.sleep(8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    with Path(__file__).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(parser.parse_args().watch)
