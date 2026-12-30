"""Read-only Pilot16 monitor. Only MONITOR_5K.md is written beside this file."""
import argparse
import csv
import fcntl
import json
import math
import re
import struct
import time
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs"
BASE = RUN / "s1"
ROUTE = json.loads((ROOT / "experiment.json").read_text())
WARM = ROUTE["warmup_world_steps"]
N = ROUTE["parallel_envs"]
END = ROUTE["route_end"]
PERIOD = 5000
OUT = ROOT / "MONITOR_5K.md"
ARMS = "AB"
MAPS = Path(json.loads((ROOT.parent / "manifests/train.json").read_text())["map_dir"])


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def records(arm, name):
    with (BASE / arm / "logs" / (name + ".jsonl")).open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                yield json.loads(line)


def roster():
    return {(int(r["map_id"]), int(r["track_id"])):
            (int(r["slot"]), r["is_sdc"] == "True", float(r["initial_distance"]))
            for r in read(ROOT.parent / "manifests/train.csv")}


@lru_cache(maxsize=None)
def bearings(mid):
    """Initial goal bearing in the vehicle frame, as in pilot_12/scene_geom.py."""
    result = {}
    with (MAPS / f"map_{mid:03d}.bin").open("rb") as f:
        _, _, extra = struct.unpack("<16sii", f.read(24))
        f.seek(4 * extra, 1)
        count, _ = struct.unpack("<ii", f.read(8))
        for _ in range(count):
            _, _, track, n = struct.unpack("<4i", f.read(16))
            buf = f.read(32 * n + 28)
            x, y, yaw = (struct.unpack_from("<f", buf, 4*n*j)[0] for j in (0,1,6))
            gx, gy = struct.unpack_from("<ff", buf, 32*n + 12)
            result[track] = abs(math.degrees(math.remainder(math.atan2(gy-y, gx-x)-yaw, math.tau)))
    return result


def progress(arm):
    folder = BASE / arm / "logs"
    log = RUN / "logs" / f"s1-{arm}.log"
    raw = log.read_text(errors="replace")
    done = (folder / "complete.json").exists()
    steps = [int(k.replace(",", "")) for k in re.findall(r"^" + arm + r" ([\d,]+)/", raw, re.M)]
    steps.extend(r["gradient_updates"] for r in records(arm, "training"))
    # A later completion guarantees every record for the preceding window has flushed.
    with (folder / "feedback.jsonl").open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - 8192))
        for line in f.readlines()[1:]:
            if line.endswith(b"\n"):
                steps.append(json.loads(line)["at"] - 1)
    k = END if done else max(steps, default=0)
    if any(s in raw[-3000:] for s in ("Traceback (", "Error:", "Paused ")):
        return k, "异常或暂停"
    if not done and time.time() - max(log.stat().st_mtime, (folder / "episodes.jsonl").stat().st_mtime) > 600:
        return k, "超过 10 分钟未更新"
    return k, "训练完成" if done else "训练中"


def stats(rows):
    n = len(rows)
    return (sum(x[0] for x in rows), sum(x[1] for x in rows), n)


def fmt(s):
    return f"{s[0]/s[2]:.2%} ({s[0]}/{s[2]})" if s[2] else "—"


def windows(arm, limit, vehicles):
    by = defaultdict(list)
    feedback = defaultdict(list)
    focus_counts = defaultdict(int)
    train = {r["gradient_updates"]: r for r in records(arm, "training")}
    for r in records(arm, "safety_grad"):
        t = ((r["step"]-1)//N+1)*N
        focus_counts[(t-1)//PERIOD] += r.get("short_large", 0)
    for r in records(arm, "feedback"):
        t = r["at"] + N - 1
        if t <= limit:
            feedback[(t - 1) // PERIOD].append(r)
    for e in records(arm, "episodes"):
        t = e["world_steps"] - WARM
        if t > limit or t < N * e["episode_length"]:
            continue
        slot, sdc, d = vehicles[e["map_id"], e["track_id"]]
        assert slot == e["agent_slot"]
        hit = int(e["episode_cost"] > 0)
        focus = (2 <= d < ROUTE["distance_cut"] and
                 bearings(e["map_id"])[e["track_id"]] >= ROUTE["angle_cut"])
        by[(t - 1) // PERIOD].append((int(e["success"] and not hit), hit, sdc and d >= 2, focus))
    result = {}
    n = incidents = 0
    for i in range(limit // PERIOD):
        k = (i + 1) * PERIOD
        a = stats(by[i])
        b = stats([x for x in by[i] if x[2]])
        c = stats([x for x in by[i] if x[2] and x[3]])
        assert sum(x[3] for x in by[i]) == focus_counts[i], (arm, k, "short_large")
        f = feedback[i]
        assert a[2] == sum(x["new_vehicles"] for x in f)
        assert a[1] == sum(round(x["new_rate"] * x["new_vehicles"]) for x in f)
        n += a[2]
        incidents += a[1]
        assert n == f[-1]["vehicles"]
        mstep = k // 2000 * 2000
        m = train[mstep]["metrics"]
        if mstep == k:
            assert n == train[k]["mc"]["completed"] and incidents == train[k]["mc"]["any_event"]
        assert all(math.isfinite(m[field]) for field in ("lambda_eff", "total_loss", "pi_grad_norm"))
        result[k] = dict(all=a, ego=b, focus=c, rolling=f[-1]["p_obs"], lam=m["lambda_eff"],
                         loss=m["total_loss"], mstep=mstep)
    return result


def row(k, a, b):
    def pair(key, transform):
        return " / ".join(transform(x[key]) for x in (a, b))
    delta = 100 * (b["all"][0] / b["all"][2] - a["all"][0] / a["all"][2])
    return (f"| {k//1000}k | {fmt(a['all'])} | {fmt(b['all'])} | {delta:+.2f} | "
            f"{fmt(a['ego'])} | {fmt(b['ego'])} | "
            + pair("focus", lambda x: f"{x[0]}/{x[2]}") + " | "
            + pair("all", lambda x: f"{x[1]/x[2]:.2%}") + " | "
            + pair("all", lambda x: f"{(x[2]-x[1]-x[0])/x[2]:.2%}") + " | "
            + pair("rolling", lambda x: f"{x:.2%}") + " | "
            + pair("lam", lambda x: f"{x:.4f}") + " | "
            + pair("loss", lambda x: f"{x:.4f}") + " |")


def evaluation_files():
    files = {}
    for base in (RUN / "monitor/s1", BASE):
        for path in (base / "A/eval").glob("*/*.csv"):
            other = base / "B/eval" / path.parent.name / path.name
            if path.stem in ("dev", "devself", "test", "self", "replication", "self_all") and other.is_file():
                files[int(path.parent.name), path.stem] = path, other
    return files


def evaluate(files):
    for (step, split), paths in sorted(files.items(), reverse=True):
        def keyed(path):
            data = read(path)
            indexed = {(r["scenario_id"], r["map_id"], r["track_id"]): r for r in data}
            assert len(indexed) == len(data) > 0
            return indexed
        a, b = map(keyed, paths)
        assert a.keys() == b.keys()
        assert all((a[k]["initial_distance"], a[k]["bearing_deg"]) ==
                   (b[k]["initial_distance"], b[k]["bearing_deg"]) for k in a)
        focus = [k for k,r in a.items() if 2 <= float(r["initial_distance"]) < 100
                 and abs(float(r["bearing_deg"])) >= 25]
        def counts(data, keys):
            y = [int(data[k]["outcome"]) for k in keys]
            return y.count(0), y.count(1) + y.count(2), len(y)
        ca, cb = counts(a, focus), counts(b, focus)
        yield (f"| {step//1000}k | {split} | {fmt(counts(a, a))} | {fmt(counts(b, b))} | "
               f"{fmt(ca)} | {fmt(cb)} | {ca[1]} / {cb[1]} | "
               f"{ca[2]-ca[0]-ca[1]} / {cb[2]-cb[0]-cb[1]} |")


def endpoint():
    scores = {(r["split"], r["group"], r["arm"]): r for r in read(BASE/"scores.csv")
              if int(r["step"]) == END}
    paired = {(r["split"], r["group"]): r for r in read(BASE/"paired.csv")
              if int(r["step"]) == END}
    yield "## 300k 主车配对结果"
    yield ""
    yield ("同一场景、同一主车配对。差值为 B 减 A 的安全到达率，单位为百分点。"
           "95% 区间按场景重采样，仅反映本次种子内的差异。小范围子组为初距 2 至不足 30 米、目标方位角绝对值至少 45° 的主车。长路线为初距至少 100 米的主车。")
    yield ""
    yield ("事故率计碰撞或越界。Brier 分数衡量开局事故概率预测与实际事故结果的均方误差，越低越好。"
           "成对数据均按 A / B 排列。")
    yield ""
    yield "| 模式 | 主车范围 | 辆数 | 安全到达率 | 差值 | 95% 区间 | 事故率 | 超时率 | 风险 Brier 分数 |"
    yield "|" + "---|"*9
    for split, name in (("test","WOMD 测试"), ("replication","WOMD 复验"), ("self","自博弈")):
        for group, label in (("short_large","目标组"), ("under30_45","小范围子组"),
                             ("long","长路线"), ("all","全部")):
            r = paired[split,group]
            a, b = (scores[split,group,g] for g in ARMS)
            assert a["n"] == b["n"] == r["n"]
            assert int(b["safe"])-int(a["safe"]) == int(r["gained"])-int(r["lost"])
            def pair(key, fmt=".2%"):
                return " / ".join(format(float(x[key]), fmt) for x in (a,b))
            yield (f"| {name} | {label} | {r['n']} | {pair('safe_rate')} | {100*float(r['delta']):+.2f} | "
                   f"[{100*float(r['lo']):+.2f}, {100*float(r['hi']):+.2f}] | {pair('incident_rate')} | "
                   f"{pair('timeout_rate')} | {pair('risk_brier', '.4f')} |")
    yield ""


def publish(limit, states, files, vehicles, finished):
    a, b = [windows(g, limit, vehicles) for g in ARMS]
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    phase = "训练与配对评测完成" if finished else "，".join(g + " " + s for g,s in zip(ARMS,states))
    lines = ["# Pilot16 · 每 5k 步监测", "", f"北京时间 {now} · 种子 1 · {phase}", "",
             "A 沿用原事故概率监督。B 在初距 2 至不足 100 米且目标方位角绝对值至少 25° 时，将一半权重分配给最初 4 个在险时刻。这类车辆下称目标组。",
             "", *(endpoint() if finished else []), "## 固定模型评测", "",
             "dev 和 test 使用 WOMD 回放，devself 和 self 使用自博弈主车。replication 为 WOMD 复验，self_all 为自博弈全车。表中事故和超时为目标组车辆数，顺序为 A / B。", "",
             "| 步数 | 集合 | A 安全到达 | B 安全到达 | 目标组 A | 目标组 B | 目标组事故 | 目标组超时 |",
             "|---:|---|---:|---:|---:|---:|---:|---:|", *evaluate(files), "",
             "## 在线自博弈", "",
             "每行是截至该步的最近 5k 步，剔除 10k 预热及跨预热轨迹。主车仅含初距至少 2 米的 SDC。安全到达要求到达且无碰撞、越界。在线车辆构成可不同，差值仅供观察。",
             "成对数据按 A / B 排列。目标组主车列为安全到达数/样本数，按地图初始位姿计算方位角。事故与超时列统计全车，滚动事故率取控制器最近至多 2,048 辆车。λ 和损失取不晚于窗口终点的最近 2k 采样，前 100k 步 λ 为零。", ""]
    for key, label in (("all", "全车"), ("ego", "主车"), ("focus", "目标组主车")):
        total = [tuple(map(sum, zip(*(r[key] for r in group.values())))) for group in (a,b)]
        lines.extend([f"截至 {limit//1000}k，{label}累计安全到达率 A {fmt(total[0])}，B {fmt(total[1])}。", ""])
    lines.extend(["| 步数 | A 全车 | B 全车 | B−A（百分点） | A 主车 | B 主车 | 目标组主车 | 事故率 | 超时率 | 滚动事故率 | λ | 总损失 |",
                  "|" + "---:|"*12, *(row(k, a[k], b[k]) for k in reversed(a))])
    temp = OUT.with_suffix(".tmp")
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(OUT)
    print(now, phase, lines[-len(a)], flush=True)


def main(watch):
    vehicles, previous = roster(), None
    while True:
        try:
            ks, states = zip(*(progress(g) for g in ARMS))
            limit = min(ks) // PERIOD * PERIOD
            files = evaluation_files()
            finished = (BASE / "paired.csv").exists() and (BASE / "scores.csv").exists()
            signature = limit, states, tuple((k, p.stat().st_mtime_ns) for k,(p,_) in files.items()), finished
            if limit and signature != previous:
                publish(limit, states, files, vehicles, finished)
                previous = signature
            if not watch or finished:
                break
        except (AssertionError, KeyError, OSError, ValueError, IndexError) as exc:
            if not watch:
                raise
            print("Retry", repr(exc), flush=True)
        time.sleep(8)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--watch", action="store_true")
    with Path(__file__).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.parse_args().watch)
