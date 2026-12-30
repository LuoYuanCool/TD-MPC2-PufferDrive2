"""Read Pilot17 logs and publish the 5k monitoring report. No training imports."""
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
CHAIN = ROOT / "logs/chain.log"
CFG = json.loads((ROOT / "pilot_01/configs/experiment.json").read_text())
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
        folder = ROOT / sub / stage / "logs"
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
    tail = CHAIN.read_text(errors="replace")[-6000:]
    # A resumed chain may have appended its output to the original log.
    tail = re.split(r"^(?:common|Pilot17 original GPU path) \d{4}-\d\d-\d\dT", tail, flags=re.M)[-1]
    if "PILOT17_COMPLETE" in tail and all((ROOT/"eval"/f).exists() for f in ("scores.csv", "pairs.csv")):
        return "训练、校正和评测已完成", True
    pause = re.search(r"^Paused (\S+) with full state at ([\d,]+)\s*(?:END [^\n]+)?\s*$", tail, re.M)
    if pause:
        k = int(pause[2].replace(",", ""))
        if k >= PERIOD*len(samples):
            return f"{pause[1]} 在 {k:,} 步暂停，完整训练状态已保存", False
        tail = tail[pause.end():]
    if "Terminated" in tail or "Traceback (" in tail or "Error:" in tail or "paused " in tail.lower() or "END " in tail and "status=" in tail:
        return "运行异常或暂停，请核查日志", False
    if (ROOT/"correction/auto9.csv").exists():
        files = [p for p in (ROOT/"eval").glob("*/*/*.json") if p.parents[1].name != 'smoke']
        return f"策略校正完成，固定场景评测已生成 {len(files)}/70 份结果", False
    if (ROOT/"pilot_05_ego/R0-LR/logs/export.json").exists():
        if not (ROOT/'correction/cache.pt').exists():
            parts = len(list((ROOT/'correction').glob('base???.pt')))
            return f"已导出 350k EMA 模型，校正数据已采集 {parts}/83 批", False
        count = len(list((ROOT/"correction/stats").glob("block*.json")))
        return f"在线训练已完成，策略校正已完成 {count}/10 个训练块", False
    if len(samples)*PERIOD == 350000:
        return "已到 350k，等待导出 EMA 模型", False
    if time.time() - CHAIN.stat().st_mtime > 600:
        return "训练日志超过 10 分钟未更新", False
    return "在线训练中", False


def fixed_summary(scores):
    # Pool by scenario, keeping dev (which overlaps online training) separate.
    splits = ('test','holdout','replication','unseen')
    seen = {r['scenario_id'] for r in read(ROOT.parent/'manifests/train.csv')}
    for split in splits:
        cases = read(ROOT/'eval/rosters'/f'{split}.csv')
        ids = {r['scenario_id'] for r in cases}
        assert len(ids)==len(cases) and not ids.intersection(seen)
        seen.update(ids)
    yield '以下汇总按场景数合并 test、holdout、replication、unseen。四组场景互不重复，且与在线训练集无重叠。dev 来自在线训练场景，单独列在分组表中。'
    yield ''
    yield '| 交通 | 主车 | 样本数 | 校正前 EMA | 校正后 D | 变化（百分点） | 事故率（前 → 后） | 超时率（前 → 后） |'
    yield '|'+ '---:|'*8
    for traffic, label in [('womd','WOMD 回放'),('self','自博弈')]:
        for subset, group in [('all','全部'),('near','近距大角')]:
            counts = []
            for model in ('ema','D'):
                cases = [r for r in scores if (r['model'],r['traffic'],r['subset'])==(model,traffic,subset) and r['split'] in splits]
                assert len(cases)==len(splits)
                counts.append([sum(int(float(r[k])) for r in cases) for k in ('safe','accident','timeout')])
            a,b = counts
            n = sum(a)
            assert n==sum(b) and n>0
            yield (f'| {label} | {group} | {n:,} | {fmt(a)} | {fmt(b)} | {100*(b[0]-a[0])/n:+.2f} | '
                   f'{a[1]/n:.2%} → {b[1]/n:.2%} | {a[2]/n:.2%} → {b[2]/n:.2%} |')
    yield ''


def endpoint():
    scores = ROOT/"eval/scores.csv"
    pairs = ROOT/"eval/pairs.csv"
    if not scores.exists() or not pairs.exists():
        return
    yield "## 固定场景主车评测"
    yield ""
    values = read(scores)
    yield from fixed_summary(values)
    yield '### 分组结果与配对区间'
    yield ''
    yield ("下表为固定策略的主车安全到达率。D 表示完成策略校正的模型，EMA 为校正前的 350k 模型。"
           "Imean 是三份历史策略在相同地图上的平均值。差值与配对 95% 区间按百分点计。"
           "womd 表示周车按日志回放，self 表示自博弈。all 为全部主车，near 为近距大角主车。")
    yield ""
    yield "| 场景 | 交通 | 主车 | 数量 | EMA | D | Imean | D−EMA | D−EMA 95% 区间 | D−Imean | D−Imean 95% 区间 |"
    yield "|"+"---:|"*11
    def key(r):
        return r["split"], r["traffic"], r["subset"]
    table = {(*key(r),r["model"]):float(r["safe_pct"]) for r in values}
    contrasts = read(pairs)
    gains = {key(r):r for r in contrasts if r['comparison']=='D-ema'}
    def ci(r):
        return f"[{float(r['safe_lo95_pp']):+.2f}, {float(r['safe_hi95_pp']):+.2f}]"
    for r in contrasts:
        if r["comparison"] != "D-Imean" or r["subset"] not in ("all","near") or r["split"] not in ("dev","test","holdout","replication","unseen"):
            continue
        ema, d, old = [table[(*key(r), model)] for model in ("ema","D","Imean")]
        yield (f"| {r['split']} | {r['traffic']} | {r['subset']} | {r['maps']} | {ema:.2f}% | "
               f"{d:.2f}% | {old:.2f}% | {d-ema:+.2f} | {ci(gains[key(r)])} | {d-old:+.2f} | {ci(r)} |")
    yield ""


def correction_rows():
    folder = ROOT / 'correction'
    if not (folder/'cache.pt').exists():
        return
    yield '## 校正期间的训练集回放'
    yield ''
    yield ('对同一批 7,953 个场景做主车自主回放。获得和丢失均相对 350k EMA 统计。'
           '仅统计当前校正目录，已归档的首次试跑不计入。')
    yield ''
    yield '| 校正更新数 | 主车安全到达 | 近距大角主车安全到达 | 碰撞 | 越界 | 超时 | 获得 | 丢失 |'
    yield '|'+'---:|'*8
    near = {identity(r) for r in read(ROOT/'eval/rosters/near_train.csv')}
    base = read(folder/'base.csv')
    assert len(base)==7953 and len(near)==742
    for j in range(-1,10):
        if j>=0 and not (folder/f'auto{j}.json').exists():
            break
        rows = base if j<0 else read(folder/f'auto{j}.csv')
        assert list(map(identity, rows))==list(map(identity, base))
        y = [int(r['y']) for r in rows]
        n = [int(r['y']) for r in rows if identity(r) in near]
        assert len(n)==742
        win = sum(r['y']!='0' and t==0 for r,t in zip(base,y))
        lost = sum(r['y']=='0' and t!=0 for r,t in zip(base,y))
        yield (f'| {256*(j+1)} | {fmt((y.count(0),len(y)-y.count(0)))} | '
               f'{fmt((n.count(0),len(n)-n.count(0)))} | {y.count(1)} | {y.count(2)} | {y.count(3)} | {win} | {lost} |')
    yield ""


def partial(rows, status, vehicles):
    pause = re.search(r"(\S+) 在 ([\d,]+) 步暂停", status)
    if not pause:
        return []
    lo, hi = len(rows)*PERIOD, int(pause[2].replace(",", ""))
    if hi <= lo:
        return []
    folder = next(ROOT/sub/g/"logs" for g,sub,_,_ in STAGES if g == pause[1])
    active = []
    for e in records(folder, "episodes"):
        k = e["world_steps"]-WARM
        if lo < k <= hi and k >= N*e["episode_length"]:
            _, ego, near = vehicles[identity(e)]
            hit = e["episode_cost"] > 0
            active.append((e["success"] and not hit, hit, ego, near))
    feedback = [f for f in records(folder, "feedback") if lo < f["at"] + N - 1 <= hi]
    assert len(active) == sum(f["new_vehicles"] for f in feedback)
    a, e, near = counts(active), counts([x for x in active if x[2]]), counts([x for x in active if x[3]])
    return ["### 暂停前的未满窗口", "",
            f"{lo:,} 至 {hi:,} 步，共 {hi-lo:,} 步，未计入下方完整窗口。"
            f"全车安全到达 {fmt(a)}，主车 {fmt(e)}，近距大角主车 {fmt(near)}。"
            f"全车事故 {a[1]} 辆，无事故超时 {a[2]} 辆。下一个完整节点为 {lo+PERIOD:,} 步。", ""]


def publish(rows, status, vehicles):
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    lines = ["# Pilot17 · 每 5k 步监测", "", f"北京时间 {now} · {status} · 已记录 {len(rows)}/70 个窗口", "",
             *endpoint(), *correction_rows(), "## 在线训练", "", *partial(rows, status, vehicles),
             "种子 1 从零训练。common 至 100k，D 至 300k，T1 至 310k，R0 至 330k，R0-LR 至 350k。"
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
            pairs = ROOT / "eval/pairs.csv"
            signature = (len(samples), status, pairs.stat().st_mtime_ns if pairs.exists() else None,
                         len(list((ROOT/'correction').glob('auto?.json'))))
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
