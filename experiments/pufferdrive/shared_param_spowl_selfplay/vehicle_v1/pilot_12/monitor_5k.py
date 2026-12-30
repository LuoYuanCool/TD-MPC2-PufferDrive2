"""Read Pilot12's live seed-1 logs. Never modify the batch's result files."""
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
REPORT = ROOT / "MONITOR_5K.md"
CFG = json.loads((ROOT / "experiment.json").read_text())
FORK, END = CFG["start_updates"], CFG["route_end"]
WARM, N = CFG["warmup_world_steps"], CFG["parallel_envs"]
WINDOW = 5000
ORDER = "ACBD"


def records(path):
    if path.is_file():
        with path.open("rb") as src:
            for line in src:
                if line.endswith(b"\n"):
                    yield json.loads(line)


def tail(path):
    if not path.is_file():
        return {}
    with path.open("rb") as src:
        src.seek(max(0, path.stat().st_size - 65536))
        parts = src.read().split(b"\n")
        return json.loads(parts[-2]) if len(parts) > 1 else {}


def read_manifest():
    with (ROOT.parent / "manifests/train.csv").open() as src:
        return {(int(r["map_id"]), int(r["track_id"])):
                (float(r["initial_distance"]), r["is_sdc"] == "True", int(r["slot"]))
                for r in csv.DictReader(src)}


def bucket(distance):
    return min(40, int(distance // 5))


def calibration(meta):
    # Same pre-branch A reference as results12.training.
    rewards = defaultdict(list)
    for r in records(BASE / "A/logs/episodes.jsonl"):
        step = r["world_steps"] - WARM
        if step > 150000:
            break
        if step > 50000:
            dist = meta[r["map_id"], r["track_id"]][0]
            rewards[bucket(dist)].append(r["ddr_v4_return"])
    center = mean(x for group in rewards.values() for x in group)
    return [center - mean(rewards[i]) for i in range(41)]


def reached(logs):
    trained = tail(logs / "training.jsonl").get("gradient_updates", FORK)
    step = max(trained, tail(logs / "safety_grad.jsonl").get("step", 0),
               tail(logs / "feedback.jsonl").get("at", 0) - 1)
    end = min(END, step // WINDOW * WINDOW)
    return end if trained >= end - end % 2000 else end - WINDOW


def windows(logs, end, meta, offsets):
    groups = defaultdict(list)
    for r in records(logs / "episodes.jsonl"):
        step = r["world_steps"] - WARM
        if step > end or step - N * r["episode_length"] < FORK:
            continue
        dist, ego, slot = meta[r["map_id"], r["track_id"]]
        if slot != r["agent_slot"]:
            raise ValueError("Vehicle slot mismatch")
        r["ego"] = ego and dist >= 2
        r["adjusted"] = r["ddr_v4_return"] + offsets[bucket(dist)]
        groups[(step - 1) // WINDOW].append(r)
    metrics = {r["gradient_updates"]:r["metrics"] for r in records(logs / "training.jsonl")}
    feedback = iter(records(logs / "feedback.jsonl"))
    current, pending = None, next(feedback, None)
    for k in range(FORK + WINDOW, end + 1, WINDOW):
        while pending and pending["at"] + N - 1 <= k:
            current, pending = pending, next(feedback, None)
        vehicles = groups[k // WINDOW - 1]
        egos = [e for e in vehicles if e["ego"]]
        def counts(items):
            return (len(items), sum(e["success"] and not e["episode_cost"] for e in items),
                    sum(e["episode_cost"] > 0 for e in items))
        n, safe, events = counts(vehicles)
        m, arrived, incidents = counts(egos)
        sample = k - k % 2000
        yield dict(k=k, n=n, safe=safe, events=events, m=m, ego=arrived, ego_events=incidents,
                   raw=mean(r["ddr_v4_return"] for r in vehicles),
                   adjusted=mean(r["adjusted"] for r in vehicles),
                   rolling=current["p_obs"], budget=CFG["safety"]["b_P"]*current["d_k"],
                   lam=current["lambda_eff"], sample=sample, loss=metrics[sample]["total_loss"],
                   grad=metrics[sample]["pi_grad_norm"])


def line(r, ref):
    n, m = r["n"], r["m"]
    change = 100*(r["safe"]/n - ref["safe"]/ref["n"])
    ego = f"{r['ego']/m:.2%} ({r['ego']}/{m})" if m else "—"
    ego_events = f"{r['ego_events']/m:.2%}" if m else "—"
    return (f"| {r['k']//1000}k | {r['safe']/n:.2%} ({r['safe']}/{n}) | {change:+.2f} | {ego} "
            f"| {r['events']/n:.2%} | {ego_events} | {(n-r['safe']-r['events'])/n:.2%} "
            f"| {r['raw']:.3f} | {r['adjusted']:.3f} | {r['rolling']:.2%} | {r['budget']:.2%} "
            f"| {r['lam']:.4f} | {r['sample']//1000}k | {r['loss']:.4f} | {r['grad']:.4f} |")


def snapshot():
    state = {}
    scores = {}
    for g in ORDER:
        root = BASE / g
        logs = root / "logs"
        if not logs.exists():
            continue
        state[g] = (reached(logs), (logs / "complete.json").is_file())
        for k, name in [(250000, "dev"), (300000, "dev"), (300000, "test"),
                        (300000, "replication"), (300000, "self"), (300000, "self_all")]:
            path = root / "eval" / str(k) / (name + ".csv")
            if path.exists():
                scores[g, k, name] = path
    g = list(state)[-1]
    finished = (RUNS / "pilot12-s1-complete").exists()
    log = RUNS / "pilot12.log"
    recent = log.read_text().splitlines()[-10:]
    files = [log, *scores.values(), *(BASE/g/"logs").glob("*.jsonl")]
    if finished:
        phase = "种子 1 训练与评估已完成"
    elif any("Traceback (" in x or "Error:" in x or x.startswith("Paused ") for x in recent):
        phase = "发现异常或暂停，请核对 runs/pilot12.log"
    elif time.time() - max(p.stat().st_mtime for p in files) > 900:
        phase = "日志或评估文件已超过 15 分钟未更新，请核对进程"
    elif state[g][1]:
        phase = f"{g} 组训练完成，等待评估或下一组"
    else:
        phase = f"{g} 组训练中"
    return state, scores, phase, finished


def publish(tables, scores, phase):
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    lines = ["# Pilot12 每 5k 步报告", "", f"北京时间 {now} 更新 · {phase}", "",
             "种子 1。A 复用 Pilot11 的对照数据，C、B、D 依次从 200k 开始训练，终点均为 300k。复现校验不计入新训练。",
             "每行按首条轨迹结束时间计入最近 5k 步，排除跨过 200k 分支点的轨迹。安全到达要求无碰撞、无越界且到达。主车只统计初距至少 2 米的 SDC。",
             "相对 A 的全车安全到达率差以百分点计。在线场景组成不同，不能视为配对评测。校正回报按 A 的 50–150k 初距分布分箱校正。",
             "滚动事故率取训练控制器最近 2,048 辆车的反馈。损失与策略梯度取标注的采样步。", ""]
    for g in reversed(tables):
        lines += [f"## {g} 组", ""]
        for (group, step, name), path in scores.items():
            if g == group:
                with path.open() as src:
                    values = [r["outcome"] == "0" for r in csv.DictReader(src)]
                lines.append(f"- {step//1000}k {name} 安全到达率 {mean(values):.2%}（{sum(values)}/{len(values)}）")
        lines += ["", "| 步数 | 全车安全到达 | 较 A | 主车安全到达 | 全车事故 | 主车事故 | 全车无事故未到达 | 回报 | 校正回报 | 滚动事故 | 预算 | λ | 采样步 | 总损失 | 策略梯度 |",
                  "|" + "---:|"*15]
        lines.extend(line(r, tables["A"][r["k"]]) for r in reversed(tables[g].values()))
        lines.append("")
    tmp = REPORT.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(REPORT)
    print(now, phase, flush=True)


def main(watch):
    meta = read_manifest()
    offsets = calibration(meta)
    previous, tables = None, {}
    while True:
        try:
            snap = snapshot()
            state, scores, phase, done = snap
            if snap != previous:
                for g, (step, _) in state.items():
                    if g in tables and previous and previous[0][g][0] == step:
                        continue
                    rows = windows(BASE/g/"logs", step, meta, offsets)
                    data = {r["k"]:r for r in rows}
                    if g != "A":
                        for k in sorted(data.keys() - tables.get(g, {}).keys()):
                            print(g, line(data[k], tables["A"][k]), flush=True)
                    tables[g] = data
                publish(tables, scores, phase)
                previous = snap
            if done or not watch:
                return
        except (KeyError, OSError, ValueError, ZeroDivisionError) as error:
            if not watch:
                raise
            print("报告更新失败，将重试", error, flush=True)
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    with Path(__file__).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(parser.parse_args().watch)
