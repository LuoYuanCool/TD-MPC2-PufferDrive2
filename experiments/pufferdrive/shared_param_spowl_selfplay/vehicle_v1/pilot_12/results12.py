"""Pilot12, one matched seed. 300K is the endpoint, prior snapshots monitor retention."""
import json
from pathlib import Path
import sys

import numpy as np

VEHICLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VEHICLE / "pilot_11"))
from summary11 import bootstrap, identity, read, write

BASE = Path(__file__).resolve().parent / "runs/s1"
FORK, END = 200000, 300000
SIZES = dict(dev=768, reward=4861, test=736, replication=3072, self=736, self_all=4511)
OUTCOMES = ("safe", "collision", "offroad", "timeout")


def episodes(group, distances):
    rows = []
    with (BASE/group/"logs/episodes.jsonl").open() as f:
        for line in f:
            e = json.loads(line)
            end = e["world_steps"] - 10000
            start = end - 16 * e["episode_length"]
            # Omit lives crossing the fork. Only A contains the common calibration period.
            if not (FORK <= start and end <= END or group == "A" and 50000 < end <= 150000):
                continue
            safe = e["success"] and not e["episode_cost"]
            distance = distances[e["map_id"], e["track_id"]]
            rows.append((end, distance, e["ddr_v4_return"], safe, e["episode_cost"] > 0))
    return np.array(rows).T


def training(groups):
    distances = {(int(r["map_id"]), int(r["track_id"])): float(r["initial_distance"])
                 for r in read(VEHICLE/"manifests/train.csv")}
    windows, stability = [], []
    for g in groups:
        step, dist, raw, safe, accident = episodes(g, distances)
        # Equalize route composition for reporting only, using pre-fork A (5 m bins, last >=200 m).
        bins = np.digitize(dist, np.arange(5, 201, 5))
        if g == "A":
            ref = step <= 150000
            counts = np.bincount(bins[ref], minlength=41)
            assert (counts > 0).all()
            reference = np.bincount(bins[ref], weights=raw[ref]) / counts
            center = raw[ref].mean()
        adjusted = raw - reference[bins] + center
        curve = []
        for end in range(FORK+5000, END+1, 5000):
            ix = (step > end-5000) & (step <= end)
            assert ix.any()
            row = dict(group=g, step=end, vehicles=ix.sum(), initial_m=dist[ix].mean(),
                       raw=raw[ix].mean(), adjusted=adjusted[ix].mean(),
                       safe_pct=100*safe[ix].mean(), accident_pct=100*accident[ix].mean(),
                       timeout_pct=100*(1-safe[ix]-accident[ix]).mean())
            curve.append(row)
        windows.extend(curve)
        with (BASE/g/"logs/training.jsonl").open() as f:
            log = [r for r in map(json.loads, f) if FORK < r["gradient_updates"] <= END]
        assert [r["gradient_updates"] for r in log] == list(range(FORK+2000, END+1, 2000))
        norms = np.array([r["metrics"]["pi_grad_norm"] for r in log])
        assert np.isfinite(norms).all()
        result = dict(group=g, windows=len(curve), grad_median=np.median(norms),
                      grad_p95=np.percentile(norms, 95), grad_max=norms.max(),
                      lambda_sd=np.std([r["metrics"]["lambda_eff"] for r in log], ddof=1))
        for key in ("raw", "adjusted", "safe_pct"):
            y = np.array([r[key] for r in curve])
            result[key+"_mean"] = y.mean()
            result[key+"_sd"] = y.std(ddof=1)
            result[key+"_rmssd"] = np.sqrt(np.mean(np.diff(y)**2))
        stability.append(result)
        print(g, "raw / distance-adjusted return SD, 5K windows",
              round(result["raw_sd"], 4), round(result["adjusted_sd"], 4))
    write(BASE/"windows5k.csv", windows)
    write(BASE/"stability.csv", stability)


def load(g, split, step):
    # No duplicate 200K evaluation; all branches inherit the same starting policy.
    path = BASE/("A" if step == FORK else g)/"eval"/str(step)/f"{split}.csv"
    rows = sorted(read(path), key=identity)
    keys = list(map(identity, rows))
    assert len(keys) == len(set(keys)) == SIZES[split], path
    y = np.array([int(r["outcome"]) for r in rows])
    assert np.isin(y, [0,1,2,3]).all(), path
    return keys, y, rows


def evaluate(groups):
    scores, paired = [], []
    for split in SIZES:
        steps = (FORK, 250000, END) if split in ("dev", "reward") else (END,)
        anchor, previous = None, {}
        for step in steps:
            for g in (["A"] if step == FORK else groups):
                keys, y, rows = load(g, split, step)
                if anchor is None:
                    anchor = keys
                    scenes = np.array([k[1] for k in keys])
                    dist = np.array([float(r["initial_distance"]) for r in rows])
                    assert np.isfinite(dist).all() and (dist >= 0).all()
                    masks = dict(all=np.ones(len(dist), bool), short=dist<100, long=dist>=100)
                    if split != "reward":
                        large = np.abs([float(r["bearing_deg"]) for r in rows]) >= 25
                        masks.update(small=~large, large=large)
                assert keys == anchor, (g, split, step)
                assert np.array_equal(dist, [float(r["initial_distance"]) for r in rows])
                if g == "A":
                    control = y
                if step == FORK:
                    previous = {arm:y for arm in groups}
                if split == "reward":
                    fields = {k:np.array([float(r[k]) for r in rows])
                              for k in ("raw", "drive", "goal", "discounted_process", "discounted_goal")}
                    assert all(np.isfinite(v).all() for v in fields.values())
                    fields["discounted_sum"] = fields["discounted_process"] + fields["discounted_goal"]
                else:
                    sat = np.array([[int(r[k]) for k in ("sat_accel","sat_steer","steps")] for r in rows])
                for subset, mask in masks.items():
                    n = mask.sum()
                    if not n:
                        continue
                    meta = dict(group=g, split=split, step=step, subset=subset, vehicles=n,
                                scenes=len(set(scenes[mask])))
                    counts = np.bincount(y[mask], minlength=4)
                    score = dict(**meta, gained_prev="", lost_prev="", flip_prev_pct="",
                                 sat_accel_pct="", sat_steer_pct="", raw="", drive="", goal="",
                                 discounted_process="", discounted_goal="", discounted_sum="")
                    for name, count in zip(OUTCOMES, counts):
                        score[name] = count
                        score[name+"_pct"] = 100*count/n
                    if split == "reward":
                        score.update({k:v[mask].mean() for k,v in fields.items()})
                    else:
                        accel, steer, ticks = sat[mask].sum(0)
                        score.update(sat_accel_pct=100*accel/ticks, sat_steer_pct=100*steer/ticks)
                    safe = y[mask] == 0
                    if step != FORK and g in previous:
                        old = previous[g][mask] == 0
                        score.update(gained_prev=sum(safe & ~old), lost_prev=sum(~safe & old),
                                     flip_prev_pct=100*np.mean(safe != old))
                    scores.append(score)
                    if step != END or g == "A":
                        continue
                    baseline = control[mask] == 0
                    # Paired 20,000 scenario bootstrap; keep all vehicles from a scene together.
                    draws = bootstrap(np.column_stack([safe,baseline]), scenes[mask])
                    lo, hi = np.percentile(100*(draws[:,0]-draws[:,1]), [2.5,97.5])
                    delta = 100*(counts - np.bincount(control[mask], minlength=4))/n
                    paired.append(dict(**meta, vs="A", gained=sum(safe & ~baseline),
                                       lost=sum(~safe & baseline), safe_pp=delta[0], low95_pp=lo,
                                       high95_pp=hi, collision_pp=delta[1], offroad_pp=delta[2],
                                       timeout_pp=delta[3]))
                    if subset == "all":
                        print(g, "vs A", split, "safe pp, paired 95% CI", np.round([delta[0],lo,hi],3))
                previous[g] = y
    write(BASE/"scores.csv", scores)
    write(BASE/"paired.csv", paired)


if __name__ == "__main__":
    completed = [g for g in "ABCD" if (BASE/g/"logs/complete.json").is_file()]
    assert "A" in completed
    training(completed)
    evaluate(completed)
