"""CPU only. Match scratch starts and pre-course B/D telemetry at exact update numbers."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
STEPS = (1, 5000, 10000, 50000, 100000)
WARM = 10000


def load_rows(path, key, stop):
    with path.open() as f:
        for line in f:
            if not line.endswith("\n"):
                break  # do not parse a line being appended
            item = json.loads(line)
            if item[key] > stop:
                break
            yield item


def read_logs(group, stop):
    directory = ROOT / group
    warm = json.loads((directory / "configs/warmup.json").read_text())
    logs = directory / "logs"
    last = WARM + ((stop + 15) // 16) * 16
    episodes = list(load_rows(logs / "episodes.jsonl", "world_steps", last))
    assert all(e["replay_episode"] == i for i, e in enumerate(episodes))
    assert sum(e["world_steps"] <= WARM for e in episodes) == warm["lives"]
    assert sum(e["episode_length"] for e in episodes[:warm["lives"]]) == warm["committed"]
    samples = {s["step"]: s for s in load_rows(logs / "samples.jsonl", "step", stop)}
    # The 5008 vector boundary logs metrics for update 5000, so use the metric clock.
    training = {int(t["metrics"]["actor_update_count"]): t
                for t in load_rows(logs / "training.jsonl", "gradient_updates", last-WARM)}
    return warm, episodes, samples, training


def ck(group, step):
    return ROOT / group / "checkpoints" / f"step-{step:08d}.pt"


def load(group, step, warm):
    state = torch.load(ck(group, step), map_location="cpu", mmap=True, weights_only=False)
    assert state["experiment"] == "C_v12" and state["group"] == group
    assert state["spec"]["seed"] == int(group[1]) and state["warmup"] == warm
    assert state["gradient_updates"] == int(state["model"]["actor_update_count"]) == step
    assert state["total_world_steps"] == WARM + ((step+15)//16)*16
    assert (state["readout"] is None) == (group[0] == "R")
    if state["readout"]:
        assert state["readout"]["updates"] == step
    return state


def diff(x, y, params_only=False):
    """FP64 norm over each distinct floating parameter, skipping detached aliases."""
    assert x.keys() == y.keys()
    squared = maximum = changed = 0
    for key, left in x.items():
        if not torch.is_tensor(left):
            continue
        if params_only and (key.startswith(("_detach_", "_target_", "target_"))
                            or not key.endswith((".weight", ".bias"))):
            continue
        right = y[key]
        assert left.shape == right.shape and left.dtype == right.dtype
        if not torch.equal(left, right):
            changed += 1
            delta = left.double() - right.double()
            squared += float(delta.square().sum())
            maximum = max(maximum, float(delta.abs().max()))
    return dict(l2=math.sqrt(squared), max_abs=maximum, changed_tensors=changed)


def weight_diff(row, x, y):
    def save(name, values):
        row.update({name + "_" + k: v for k, v in values.items()})

    save("online", diff(x["model"], y["model"], params_only=True))
    save("state", diff(x["model"], y["model"]))
    for part, prefix in (("actor", "_pi."), ("encoder", "_encoder.")):
        save(part, diff(*({k: v for k, v in s["model"].items() if k.startswith(prefix)}
                           for s in (x, y)), params_only=True))
    save("scale", diff(x["scale"], y["scale"]))
    if x["readout"] and y["readout"]:
        save("readout", diff(x["readout"]["params"], y["readout"]["params"]))
        row["standardization_equal"] = all(x["readout"][k] == y["readout"][k] for k in ("mu", "sd"))
    row["rng_equal"] = torch.equal(x["learner"]["imagination_rng"], y["learner"]["imagination_rng"])
    for side, data in (("left", x), ("right", y)):
        row[side + "_multiplier_activations"] = data["pid_totals"]["active"]
        row[side + "_rows"] = data["replay_total_rows"]
        row[side + "_transitions"] = data["agent_transitions"]
    row["feedback_equal"] = x["pid_readings"] == y["pid_readings"]


def sample_keys(sample, episodes):
    keys = []
    assert len(sample["ids"]) == len(sample["times"]) == 256
    for idx, t in zip(sample["ids"], sample["times"]):
        e = episodes[idx]
        left = e["world_steps"] - t
        assert 48 <= left <= 16 * e["episode_length"] and left % 16 == 0
        assert e["world_steps"] <= sample["world_step"]
        keys.append((e["map_id"], e["track_id"], e["env_id"], e["agent_slot"], e["life_id"],
                     e["episode_length"] - left // 16, e["condition"]))
    return keys


def compare(group, ref, steps):
    inputs = [read_logs(g, max(steps)) for g in (group, ref)]
    (wa, ea, sa, ta), (wb, eb, sb, tb) = inputs
    result = []
    for k in steps:
        world = WARM + ((k+15)//16)*16
        row = dict(seed=int(group[1]), left=group, right=ref, step=k, world_steps=world)
        if k != 1:
            weight_diff(row, load(group, k, wa), load(ref, k, wb))
        if k == 0:
            row["warm_counts_equal"] = all(wa[f] == wb[f] for f in ("vehicles", "lives", "vector_steps", "committed"))
            for side, d in (("left", wa), ("right", wb)):
                row[side + "_warm_lives"] = d["lives"]
                row[side + "_warm_committed"] = d["committed"]
        else:
            a, b = sa[k], sb[k]
            assert a["world_step"] == b["world_step"] == world
            u, v = sample_keys(a, ea), sample_keys(b, eb)
            for col in ("ids", "times"):
                row[col+"_different"] = sum(i != j for i, j in zip(a[col], b[col]))
            row["windows_different"] = sum(i != j or t != z for i, j, t, z in
                                          zip(a["ids"], b["ids"], a["times"], b["times"]))
            row["vehicles_different"] = sum(i != j for i, j in zip(u, v))
            row["map_summary_equal"] = a["position"] == b["position"]
            for side, s in (("left", a), ("right", b)):
                assert row.get(side+"_rows", s["rows"]) == s["rows"]
                assert row.get(side+"_transitions", s["agent_transitions"]) == s["agent_transitions"]
                row[side+"_rows"] = s["rows"]
                row[side+"_transitions"] = s["agent_transitions"]
        left, right = [[e for e in eps if e["world_steps"] <= world] for eps in (ea, eb)]
        row["episodes_left"], row["episodes_right"] = len(left), len(right)
        pair = list(itertools.zip_longest(left, right))
        row["episodes_different"] = sum(i != j for i,j in pair)
        row["first_episode_difference_world_step"] = next(
            (min(e["world_steps"] for e in (i,j) if e) for i,j in pair if i != j), None)
        # Real metrics, not diagnostic timing or throughput. R is paired only at init.
        prev = sorted(j for j in ta.keys() & tb.keys() if j <= k)
        row["metrics_records"] = len(prev)
        row["first_metric_difference"] = next(
            (j for j in prev if ta[j]["metrics"] != tb[j]["metrics"]), None)
        if k in ta and k in tb:
            for key in ("pi_loss", "pi_grad_norm", "total_loss", "pred_P", "lambda_eff"):
                row["diff_"+key] = ta[k]["metrics"][key] - tb[k]["metrics"][key]
        result.append(row)
    return result


def report(rows):
    zero = [r for r in rows if r["step"] == 0]
    paired = [r for r in rows if r["step"] != 0]
    out = ["## 同种子起点与早期采样", "",
           "抽查正式更新第 1、5,000、10,000、50,000 和 100,000 次。首个更新只保存抽样记录。5K 使用第 5,000 次更新的权重，采集已完成 15,008 个世界步。", "",
           "起点模型最大差覆盖共享主网络、目标网络及其缓冲区。热身逐车核对首生身份、偏好、长度、结局与回报。R 没有想象读出。", "",
           "| 配对 | 热身车辆转移 | 首生车辆 | 首生转移 | 热身记录不同 | 模型最大差 | 读出最大差 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for r in zero:
        cols = [r['left']+" / "+r['right']]
        cols += [f"{r['left_'+k]} / {r['right_'+k]}" for k in ("transitions", "warm_lives", "warm_committed")]
        cols += [str(r["episodes_different"]), f"{r['state_max_abs']:.4g}",
                 f"{r['readout_max_abs']:.4g}" if "readout_max_abs" in r else "—"]
        out.append("| " + " | ".join(cols) + " |")
    out.extend(["", "差值方向为 D−B。参数 L2 只计在线权重和偏置，剔除目标网络和共享权重别名。抽样按槽位逐条比对，每个批次含 256 个三步窗口。索引匹配以回合号及采集时刻为准，身份匹配再查地图、车辆、环境槽位、生命周期、局部时刻与偏好。", "",
                "| Seed | 更新 | 窗口索引不同 | 身份不同 | 累计首生记录不同 | 想象随机状态相同 | 在线参数 L2 | Actor L2 | 读出 L2 |",
                "|---|---:|---:|---:|---:|---|---:|---:|---:|"])
    for r in paired:
        cols = [str(r[k]) for k in ("seed", "step", "windows_different", "vehicles_different", "episodes_different")]
        cols += [("是" if r["rng_equal"] else "否") if "rng_equal" in r else "—"]
        cols += [f"{r[key]:.4g}" if key in r else "—" for key in ("online_l2", "actor_l2", "readout_l2")]
        out.append("| " + " | ".join(cols) + " |")
    out.append("")
    for seed in sorted({r["seed"] for r in paired}):
        pairs = [r for r in paired if r["seed"] == seed]
        events = []
        for field, label in [("windows_different","窗口索引"), ("vehicles_different","车辆身份"),
                             ("online_l2","在线参数"), ("readout_l2","读出参数"),
                             ("episodes_different","首生记录"), ("first_metric_difference","训练指标"),
                             ("state_changed_tensors","模型存档"), ("scale_changed_tensors","归一化")]:
            r = next((r for r in pairs if r.get(field)), None)
            if r:
                step = r[field] if field=="first_metric_difference" else r["step"]
                events.append(f"{label}第 {step:,} 次")
        last = pairs[-1]
        for field, label in (("rng_equal","想象随机流"), ("feedback_equal","反馈状态"),
                             ("map_summary_equal","地图统计"), ("standardization_equal","读出标准化")):
            events += [f"{label}第 {r['step']:,} 次" for r in pairs if not r.get(field,True)][:1]
        out.append(f"- Seed {seed} 截至第 {last['step']:,} 次更新，" +
                   ("各项差异首次记录于" + "、".join(events) if events else "上述配对检查未见差异") + "。")
    if paired:
        active = [r for r in paired if r.get("left_multiplier_activations",0) or r.get("right_multiplier_activations",0)]
        out += ["", "该阶段发现显式乘子激活，需进一步核查。" if active else
                "已配对的早期轻量存档中，显式乘子累计激活均为零。" if any("rng_equal" in r for r in paired)
                else "目前只有样本日志，尚无更新后的同节点存档可比。"]
    out += ["", "训练指标取定期记录的数值，首生差数按提交顺序累计，顺序改变可导致后续多行错位。轻量权重没有完整动作和观测，窗口位置相同无法证明所有张量相同。首次记录差异只给出观察上界，不能定位到未采样的某次更新。若零乘子期间出现漂移，先区分采样和状态更新差异。现有记录无法排除数值非确定性，也不足以将漂移归因于风险跨步梯度。", "", "[逐项起点、采样及权重对照](analysis/early_pair.csv)"]
    return "\n".join(out) + "\n"


def main(partial=False):
    torch.set_num_threads(1)
    groups = json.loads((ROOT/"configs/experiment.json").read_text())["training_order"]
    rows = []
    for seed in ("1","2","3"):
        current = [g for g in groups if g[1] == seed and (not partial or ck(g,0).is_file())]
        for left, right in itertools.combinations(current,2):
            rows.extend(compare(left, right, [0]))
        d, b = "D"+seed, "B"+seed
        if d in current and b in current:
            steps = STEPS
            if partial:
                steps = [k for k in STEPS if all(ck(g,k).is_file() if k > 1 else
                         (ROOT/g/"logs/samples.jsonl").stat().st_size for g in (d,b))]
            if steps:
                rows.extend(compare(d, b, steps))
    if not partial:
        assert len(rows) == 27
    fields = list(dict.fromkeys(k for row in rows for k in row))
    if not fields:
        print("No same-seed pair available yet.")
        return
    dest = ROOT / "analysis/early_pair.csv"
    with dest.with_suffix(".csv.tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    dest.with_suffix(".csv.tmp").replace(dest)
    dest = ROOT / "reports/early_pair.md"
    dest.with_suffix(".md.tmp").write_text(report(rows))
    dest.with_suffix(".md.tmp").replace(dest)
    print("Early comparisons", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    main(parser.parse_args().partial)
