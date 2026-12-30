"""Read Pilot20 logs and publish the 5k monitoring report. No training imports."""
import argparse
import csv
import fcntl
import json
import math
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "MONITOR_5K.md"
CHAIN = ROOT / "logs/D.log"
CFG = json.loads((ROOT / "D/pilot_01/configs/experiment.json").read_text())
WARM, N, PERIOD = CFG["warmup_world_steps"], CFG["parallel_envs"], 5000
STAGES = (
    ("common", "pilot_01", 0, 100000),
    ("D", "pilot_01", 100000, 300000),
    ("T1", "pilot_02_mppi", 300000, 310000),
    ("R0", "pilot_03_actor", 310000, 330000),
    ("R0-LR", "pilot_05_ego", 330000, 350000),
)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def records(folder, name):
    path = folder / (name + ".jsonl")
    if path.exists():
        with path.open("rb") as f:
            for line in f:
                if line.endswith(b"\n"):
                    yield json.loads(line)


def identity(r):
    return int(r["map_id"]), int(r["track_id"])


def roster():
    vehicles = {identity(r): r for r in read(ROOT.parent / "manifests/train.csv")}
    ego = {k for k,r in vehicles.items() if r["is_sdc"] == "True" and float(r["initial_distance"]) >= 2}
    geom = {}
    for file in (ROOT.parent / "pilot_10_diagnosis/training.csv", ROOT / "eval/rosters/dev.csv"):
        for r in read(file):
            k = identity(r)
            assert k not in geom and vehicles[k]["scenario_id"] == r["scenario_id"]
            geom[k] = float(r["initial_distance"]) < 30 and abs(float(r["bearing_deg"])) >= 25
    assert set(geom) == ego
    return {k: (int(r["slot"]), k in ego, geom.get(k, False)) for k,r in vehicles.items()}


def progress():
    result = []
    for stage, sub, start, end in STAGES:
        folder = ROOT / "D" / sub / stage / "logs"
        for r in records(folder, "progress"):
            assert start < r["step"] <= end and r["step"] == (len(result)+1)*PERIOD
            result.append((stage, folder, r))
    return result


def counts(rows):
    safe, incident = sum(r[0] for r in rows), sum(r[1] for r in rows)
    return safe, incident, len(rows)-safe-incident


def summarize(samples, vehicles):
    limit = len(samples)*PERIOD
    lives, fb, diag = defaultdict(list), defaultdict(list), {}
    for folder in dict.fromkeys(x[1] for x in samples):
        for r in records(folder, "training"):
            k = r["gradient_updates"]
            if k <= limit:
                diag[(k-1)//PERIOD] = k, r["metrics"]
        for r in records(folder, "episodes"):
            t = r["world_steps"] - WARM
            if t > limit or t < N*r["episode_length"]:
                continue
            slot, ego, near = vehicles[identity(r)]
            assert slot == r["agent_slot"]
            hit = r["episode_cost"] > 0
            assert hit == (r["collision_steps"] > 0 or r["offroad_steps"] > 0)
            lives[(t-1)//PERIOD].append((r["success"] and not hit, hit, ego, near, r["ddr_v4_return"]))
        for r in records(folder, "feedback"):
            t = r["at"] + N - 1
            if t <= limit:
                fb[(t-1)//PERIOD].append(r)
    rows = []
    for i, (stage, _, sample) in enumerate(samples):
        active, feedback = lives[i], fb[i]
        all_counts = counts(active)
        assert len(active) == sum(r["new_vehicles"] for r in feedback)
        assert all_counts[1] == sum(r["new_incidents"] if "new_incidents" in r else
                                    round(r["new_rate"]*r["new_vehicles"]) for r in feedback)
        step, previous = diag.get(i, (None, {}))
        metrics = {**previous, **sample["metrics"], **sample["pid"]}
        assert all(math.isfinite(metrics[k]) for k in ("total_loss", "pi_grad_norm", "lambda_eff"))
        rows.append(dict(stage=stage, step=sample["step"], time=sample["time"], all=all_counts,
                         ego=counts([r for r in active if r[2]]), near=counts([r for r in active if r[3]]),
                         reward=sum(r[4] for r in active)/len(active), rolling=feedback[-1]["p_obs"],
                         budget=metrics["d_k"]*CFG["safety"]["b_P"], lam=metrics["lambda_eff"],
                         diag=sample["step"] if "pi_grad_norm" in sample["metrics"] else step,
                         loss=metrics["total_loss"], grad=metrics["pi_grad_norm"]))
    return rows


def fmt(counts):
    return f"{counts[0]/sum(counts):.2%} ({counts[0]}/{sum(counts)})" if sum(counts) else "—"


def row(r):
    a, e, near = r["all"], r["ego"], r["near"]
    return (f"| {r['step']//1000}k | {r['stage']} | {fmt(a)} | {fmt(e)} | {near[0]}/{sum(near)} | "
            f"{a[1]/sum(a):.2%} | {a[2]/sum(a):.2%} | {e[1]}/{e[2]} | {r['rolling']:.2%} | "
            f"{r['budget']:.2%} | {r['lam']:.4f} | {r['reward']:.3f} | {r['loss']:.4f} | "
            f"{r['grad']:.4f} @ {r['diag']} | {r['time'][5:10]} {r['time'][11:19]} |")


def aggregate(rows, key):
    return [sum(col) for col in zip(*(r[key] for r in rows))]


def phase(samples):
    stop = re.fullmatch(r'D[.]paused[.](\d+)', (ROOT/'logs/phase').read_text().strip())
    if stop:
        return f'D 在 {int(stop[1]):,} 步暂停，训练状态已保存',True
    direct = (ROOT/'logs/direct.log').read_text().strip().splitlines()[-1]
    if (ROOT/'logs/results.ok').exists():
        return '评测完成',True
    if (ROOT/'selection.json').exists():
        gate=json.loads((ROOT/'selection.json').read_text())
        if not gate['full']:
            return '50k 检查未通过，停止长训。触发项 '+str(gate['flags']),True
    if 'SUPERVISOR_EXIT' in direct or 'STOP ' in direct:
        return '监督进程退出，请核查日志',False
    if (ROOT/'logs/long.ok').exists():
        return '在线训练已完成，校正与评测阶段',False
    if len(samples)==10 and not (ROOT/'logs/selected.ok').exists():
        return '已到 50k，等待阶段检查',False
    if time.time()-CHAIN.stat().st_mtime>900:
        return '训练日志超过 15 分钟未更新',False
    return '在线训练中',False

def dev():
    yield '## 固定开发集主车结果'
    yield ''
    yield 'D 为 Pilot20 主实验，H 为历史基线。每个节点使用同一批 768 个场景，差值为 D 减 H。'
    yield ''
    yield '| 节点 | D 安全到达 | H 安全到达 | 差值（百分点） | D 事故 | D 超时 |'
    yield '|---:|---:|---:|---:|---:|---:|'
    for p in sorted((ROOT/'dev/D').glob('*.json'),key=lambda p:int(p.stem)):
        h=ROOT/'dev/H'/p.name
        if not h.exists():continue
        counts=[]
        for f in (p,h):
            records=read(f.with_suffix('.csv'))
            if f==p: ids=[r['scenario_id'] for r in records]
            assert ids==[r['scenario_id'] for r in records] and len(set(ids))==768
            c=[sum(int(r['y'])==i for r in records) for i in range(4)]
            assert c==json.loads(f.read_text())['counts']
            counts.append(c)
        a,b=counts
        yield f'| {int(p.stem)//1000}k 节点 | {fmt(a)} | {fmt(b)} | {(a[0]-b[0])*100/768:+.2f} | {a[1]+a[2]} | {a[3]} |'
    yield ''

def partial(rows,vehicles):
    stop = re.fullmatch(r'D[.]paused[.](\d+)', (ROOT/'logs/phase').read_text().strip())
    if not stop:return
    lo,hi=rows[-1]['step'],int(stop[1])
    if hi<=lo:return
    folder=next(ROOT/'D'/sub/g/'logs' for g,sub,a,b in STAGES if a<hi<=b)
    active=[]
    for r in records(folder,'episodes'):
        if lo<r['world_steps']-WARM<=hi:
            hit=r['episode_cost']>0
            _,ego,near=vehicles[identity(r)]
            active.append((r['success'] and not hit,hit,ego,near))
    assert len(active)==sum(r['new_vehicles'] for r in records(folder,'feedback') if lo<r['at']+N-1<=hi)
    a=counts(active)
    yield f'暂停前 {lo:,} 至 {hi:,} 步未计入完整窗口。全车安全到达 {fmt(a)}，主车 {fmt(counts([x for x in active if x[2]]))}，近距大角主车 {fmt(counts([x for x in active if x[3]]))}。全车事故 {a[1]} 次，超时 {a[2]} 次。'
    yield ''

def publish(rows, status, vehicles):
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    lines = ["# Pilot20 · D 主线 · 每 5k 步监测", "", f"北京时间 {now} · {status} · 已记录 {len(rows)} 个完整窗口", "",
             *partial(rows,vehicles), *dev(), "## 在线训练", "", 
             "种子 1，首段 50k。通过阶段检查后计划训练至 350k。common 至 100k，D 至 300k，T1 至 310k，R0 至 330k，R0-LR 至 350k。"
             "300k 后每个重置场景有 25% 的概率入选 MPPI 采集。最终评测使用固定策略。策略校正的更新次数单独计算。", "",
             "按轨迹结束步分窗，剔除 10k 预热及跨预热轨迹。安全到达要求无碰撞、无越界。"
             "主车为初距至少 2 米的 SDC，近距大角主车还要求初距不足 30 米且目标方位角绝对值至少 25°。", "",
             "全车事故和无事故超时互斥。滚动事故率取控制器截至每个窗口末尾的最近至多 2,048 辆车。"
             "前 100k 步 λ 按配置为零。回报为全车 DDR-v4 均值。时间为北京时间。", "",
             "| 区间 | 全车安全到达 | 主车安全到达 | 近距大角主车安全到达 | 全车事故率 | 超时率 |",
             "|"+"---:|"*6]
    stages = [(stage, [r for r in rows if r['stage']==stage]) for stage, *_ in STAGES]
    for label, block in [("累计",rows), ("最近 25k",rows[-5:]), *stages]:
        a, e, near = [aggregate(block, k) for k in ("all", "ego", "near")]
        if not a or label != "累计" and len(rows) <= 5:
            continue
        lines.append(f"| {label} | {fmt(a)} | {fmt(e)} | {fmt(near)} | {a[1]/sum(a):.2%} | {a[2]/sum(a):.2%} |")
    lines.extend(["", "## 逐窗口明细", "",
                  "| 步数 | 阶段 | 全车安全到达 | 主车安全到达 | 近距大角主车到达/总数 | 全车事故率 | 全车超时率 | 主车事故/超时数 | 滚动事故率 | 预算 | λ | 回报 | 损失 | 策略梯度及采样步 | 时间 |",
                  "|"+"---:|"*15, *(row(r) for r in reversed(rows))])
    temp = OUT.with_suffix(".tmp")
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(OUT)
    print(now, status, row(rows[-1]) if rows else "0k", flush=True)


def main(watch):
    vehicles = roster()
    last = None
    while True:
        try:
            samples = progress()
            status, done = phase(samples)

            signature = len(samples), status, len(list((ROOT/'dev/D').glob('*.json')))
            if signature != last:
                publish(summarize(samples, vehicles), status, vehicles)
                last = signature
            if not watch or done:
                break
        except (AssertionError, OSError, ValueError, KeyError, IndexError) as exc:
            if not watch:
                raise
            print("Retry", repr(exc), flush=True)
        time.sleep(8)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--watch", action="store_true")
    with Path(__file__).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(cli.parse_args().watch)
