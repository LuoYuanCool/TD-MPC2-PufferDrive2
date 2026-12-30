"""Read Pilot11 logs without importing the trainer. Run with --watch for live reports."""
import argparse
import csv
import fcntl
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
PLAN = json.loads((ROOT / "experiment.json").read_text())
WARM, ENVS, END = (PLAN[k] for k in ("warmup_world_steps", "parallel_envs", "route_end"))
INTERVAL = 5000
REPORT = ROOT / "MONITOR_5K.md"
HANDOFF = ROOT.parent / "pilot_12/runs/pilot11-A-evaluated"


def records(path):
    if path.is_file():
        with path.open("rb") as data:
            for line in data:
                if line.endswith(b"\n"):
                    yield json.loads(line)


def last(path):
    if not path.is_file():
        return {}
    with path.open("rb") as data:
        data.seek(max(0, path.stat().st_size - 65536))
        lines = data.read().split(b"\n")
        return json.loads(lines[-2]) if len(lines) > 1 else {}


def windows(logs, step):
    # Count each finished first life once. Exclude lives crossing the warmup boundary.
    batches = defaultdict(list)
    for e in records(logs / "episodes.jsonl"):
        finish = e["world_steps"] - WARM
        if ENVS * e["episode_length"] <= finish <= step:
            batches[(finish - 1) // INTERVAL].append(e)
    train = {r["training_world_steps"]: r for r in records(logs / "training.jsonl")}
    feedback = iter(records(logs / "feedback.jsonl"))
    current, pending = {}, next(feedback, None)
    result = []
    previous = None
    for end in range(INTERVAL, step + 1, INTERVAL):
        # Feedback "at" is the first update of the vector tick that ended these lives.
        while pending and pending["at"] + ENVS - 1 <= end:
            current, pending = pending, next(feedback, None)
        rows = batches[end // INTERVAL - 1]
        n = len(rows)
        safe = sum(r["success"] and not r["episode_cost"] for r in rows)
        incident = sum(r["episode_cost"] > 0 for r in rows)
        rate = 100 * safe / n if n else None
        delta = "—" if previous is None or not n else f"{rate-previous:+.2f}"
        previous = rate
        sample = max((k for k in train if k <= end), default=0)
        m = train[sample]["metrics"] if sample else {}
        result.append([
            f"{end//1000}k", str(n), f"{rate:.2f}%" if n else "—", delta,
            f"{100*incident/n:.2f}%" if n else "—",
            f"{100*(n-safe-incident)/n:.2f}%" if n else "—",
            f"{sum(r['ddr_v4_return'] for r in rows)/n:.3f}" if n else "—",
            f"{sample//1000}k" if sample else "—",
            *(f"{m[key]:.4f}" if key in m else "—" for key in ("total_loss", "pi_grad_norm")),
            f"{current['lambda_eff']:.4f}" if current else "—",
            f"{current['p_obs']:.2%}" if current else "—",
            f"{current['d_k']*PLAN['safety']['b_P']:.2%}" if current else "—",
        ])
    return result


def status():
    groups = sorted(RUNS.glob("s[123]/[ABCD]/logs"))
    finished = (RUNS / "paired_effect_pp.csv").is_file()
    files = [RUNS / "replications.log", *RUNS.glob("s[123].log")]
    states = {}
    for logs in groups:
        # The first update of a vector tick is logged as "at" before its execution.
        sampled = last(logs / "training.jsonl").get("training_world_steps", 0)
        step = max(sampled,
                   last(logs / "safety_grad.jsonl").get("step", 0),
                   last(logs / "feedback.jsonl").get("at", 0) - 1)
        boundary = step // INTERVAL * INTERVAL
        # At a shared 2k/5k boundary wait for the matching loss sample to flush.
        if boundary and sampled < boundary - boundary % 2000:
            boundary -= INTERVAL
        summary = logs.parents[1] / "summary.csv"
        states[logs] = (boundary, (logs / "complete.json").exists(),
                        summary.stat().st_mtime_ns if summary.exists() else None)
        files.extend(logs.parent.glob("eval/*/*"))
        files.extend(logs.glob("*.jsonl"))
    newest = max((p.stat().st_mtime for p in files if p.is_file()), default=time.time())
    phase = "训练中" if groups else "等待训练日志"
    failed = False
    for path in files:
        if path.suffix == ".log" and path.is_file():
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 4096))
                tail = stream.read().splitlines()[-12:]
                failed |= any(b"Traceback (" in line or b"Error:" in line for line in tail)
    if finished:
        phase = "三个种子的配对汇总已完成"
    elif failed:
        phase = "批处理日志中出现异常，请检查 runs 下的日志"
    elif (groups == [RUNS / "s1/A/logs"] and states[groups[0]][1]
          and HANDOFF.is_file() and HANDOFF.stat().st_size):
        paused_at = datetime.fromisoformat(HANDOFF.read_text().strip()).astimezone(ZoneInfo("Asia/Shanghai"))
        phase = f"Pilot11 于 {paused_at:%Y-%m-%d %H:%M:%S} 暂停。种子 1 的 A 组完成训练和评估，其余组尚未启动。"
    elif time.time() - newest > 600:
        phase = "请检查进程，日志或评估文件已超过 10 分钟没有更新"
    elif groups and states[groups[-1]][1]:
        phase = "本组训练完成，等待评估或下一组"
    return states, phase, finished


def evaluation(logs):
    summary = logs.parents[1] / "summary.csv"
    if not summary.exists():
        return []
    with summary.open() as src:
        rows = [r for r in csv.DictReader(src) if r["subset"] == "all"]
    group = [r for r in rows if r["group"] == logs.parent.name]
    if not group:
        return []
    baseline = {r["split"]: float(r["safe_pct"]) for r in rows if r["group"] == "350K"}
    dev = " → ".join(f"{int(r['step'])//1000}k {float(r['safe_pct']):.2f}%"
                     for r in group if r["split"] == "dev")
    labels = {"dev": "开发集", "test": "WOMD 测试集", "replication": "WOMD 复验集",
              "self": "自博弈主车", "self_all": "自博弈全部车辆"}
    lines = ["### 300k 独立评估", "", f"开发集安全到达率随训练步数的变化为 {dev}。", "",
             "| 评估集 | 安全到达 | 安全到达率 | 相对历史 350k（百分点） | 碰撞 | 越界 | 超时 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in group:
        if int(r["step"]) != END:
            continue
        split = r["split"]
        safe = float(r["safe_pct"])
        delta = f"{safe - baseline[split]:+.2f}" if split in baseline else "—"
        lines.append(f"| {labels.get(split, split)} | {r['safe']}/{r['n']} | {safe:.2f}% | {delta} "
                     f"| {r['collision']} | {r['offroad']} | {r['timeout']} |")
    return lines + [""]


def publish(tables, phase):
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    lines = ["# Pilot11 每 5k 步训练报告", "", f"北京时间 {now} 更新 · {phase}", "",
             "各组独立计步，目标 300k。每行统计截至该步的最近 5k 步，按车辆首条轨迹结束时刻分窗，剔除 10k 预热及跨预热轨迹。",
             "安全到达指全程无碰撞或越界且到达目标。事故按车辆去重。其余为无事故但未到达。变化为相邻窗口安全到达率之差。",
             "回报为每车平均 DDR-v4 回报。总损失和策略梯度范数取截至窗口末的最新 2k 采样点。",
             "滚动事故率统计最近至多 2,048 辆车。滚动事故率、预算和安全系数 λ 取截至窗口末的最新完整反馈。100k 后开始施加安全约束。", ""]
    for logs, rows in reversed(list(tables.items())):
        label = logs.parent.relative_to(RUNS)
        lines += [f"## {label}", "", *evaluation(logs), "### 在线训练", "",
                  "| 步数 | 车辆数 | 安全到达 | 变化（百分点） | 事故 | 其余 | 回报 | 采样步 | 总损失 | 策略梯度 | λ | 滚动事故率 | 预算 |",
                  "|" + "---:|" * 13]
        lines += ["| " + " | ".join(row) + " |" for row in reversed(rows)]
        lines.append("")
    tmp = REPORT.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(REPORT)
    print(now, phase, flush=True)


def monitor(watch):
    previous, tables = {}, {}
    previous_phase = None
    while True:
        try:
            states, phase, finished = status()
            for logs, (step, _, _) in states.items():
                if logs in previous and previous[logs][0] == step:
                    continue
                rows = windows(logs, step)
                for row in rows[len(tables.get(logs, [])):]:
                    print(logs.parent.relative_to(RUNS), row[0], f"车辆 {row[1]}，安全到达 {row[2]}，"
                          f"变化 {row[3]} 个百分点，事故 {row[4]}，平均回报 {row[6]}，"
                          f"{row[7]} 采样总损失 {row[8]}，策略梯度 {row[9]}，"
                          f"滚动事故率 {row[11]}，预算 {row[12]}，λ {row[10]}", flush=True)
                tables[logs] = rows
            if states != previous or phase != previous_phase:
                publish(tables, phase)
                previous, previous_phase = states, phase
            if finished or not watch:
                return
        except (OSError, ValueError, KeyError) as exc:
            if not watch:
                raise
            print("读取日志失败，稍后重试", exc, flush=True)
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    with Path(__file__).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor(args.watch)
