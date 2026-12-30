"""Recompute P1 historical denominators without touching models, replay or simulators.
Run locally with python -B history.py. Only history_dev.csv contains map-level output.
"""
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
reports = here.parents[1] / "实验结果"
p10 = next(reports.glob("*Pilot10*/data"))
p12 = next(reports.glob("*Pilot12*/data/scene_study/segments"))
p14 = next(reports.glob("*Pilot14*共同*"))
p0 = here.parent / "pilot14/out"
key = ["map_id", "scenario_id", "track_id"]
seeds = (909, 910, 911)
actors = [f"I{s}" for s in seeds]
counts = []


def read(path):
    return pd.read_csv(path).set_index(key, verify_integrity=True).sort_index()


def groups(x):
    return np.where(x.initial_distance >= 100, "long",
                    np.where(x.bearing_deg.abs() >= 25, "short_large", "short_small"))


def record(source, subset, df, base, cols):
    """Raw historical counts. For repeated maps these are records, not independent trials."""
    old = df[base].eq(0)
    for col in cols:
        y = df[col]
        success = y.eq(0)
        gained, lost = ~old & success, old & ~success
        counts.append(dict(source=source, subset=subset, reference=base, arm=col,
                           n=len(df), maps=df.map_id.nunique(), original=old.sum(),
                           safe=success.sum(), collision=y.eq(1).sum(), offroad=y.eq(2).sum(),
                           timeout=y.eq(3).sum(), gain=gained.sum(), loss=lost.sum(),
                           net=success.sum()-old.sum(), flip_maps=df.loc[old ^ success, "map_id"].nunique()))


# No diagnostic inputs are generated from the three external cohorts.
gap = pd.read_csv(next(p14.glob("历史WOMD*.csv"))).set_index(["WOMD图数", "I采样种子"])
for split in ["replication", "holdout", "test"]:
    x = read(p10 / f"paired_{split}.csv").reset_index()
    x["group"] = groups(x)
    record(split, "all", x, "A", actors)
    for group, g in x.groupby("group"):
        record(split, group, g, "A", actors)
    sl = x[x.group == "short_large"]
    for s, arm in zip(seeds, actors):
        y = gap.loc[(len(x), s)]
        assert y["I成功"] == x[arm].eq(0).sum() and y["组内成功"] == sl[arm].eq(0).sum()
        assert y["救回"] == (x.A.ne(0) & x[arm].eq(0)).sum()
        assert y["丢失"] == (x.A.eq(0) & x[arm].ne(0)).sum()

# Raw endpoint check covers both initial policies and all 56 original 32-step endpoints.
shared = pd.read_csv(p14 / "shared_failures.csv")
for split in ["holdout", "dev"]:
    common = []
    for model in ("D300", "C300"):
        folder = p0 / model / split
        base = read(folder / "A.csv")
        common.append(base.outcome.ne(0))
        runs = []
        for i in range(4):
            run = base[["initial_distance", "bearing_deg"]].copy()
            for arm in ["B", "C1", "C2", "D", "E", "F", "M"]:
                y = read(folder / f"{i}_{arm}_32.csv").outcome
                assert y.index.equals(base.index)
                common.append(y.ne(0))
                run[arm] = y
            runs.append(run)
        x = pd.concat(runs).reset_index()
        record(f"P0_{model}_{split}", "all_4_repeats", x, "B", ["C1", "E"])
        for group, g in x.groupby(groups(x)):
            record(f"P0_{model}_{split}", group, g, "B", ["C1", "E"])
    common = pd.concat(common, axis=1)
    assert not common.isna().any().any()
    shared_ids = shared[shared["sample"] == split].set_index(key).sort_index().index
    assert common.index[common.all(axis=1)].equals(shared_ids)

dev = read(p10 / "paired_dev.csv")[["A", *actors]].copy()
for model, path in [("D300", p0 / "D300/dev/A.csv"), ("C300", p0 / "C300/dev/A.csv"),
                    ("C275", here.parent / "diagnosis13/data/C275.csv")]:
    x = read(path)
    assert x.index.equals(dev.index)
    dev[model] = x.outcome
dev["group"] = groups(x)
dev["p0_common_fail"] = dev.index.isin(shared_ids)
dev["I_all_fail"] = dev[actors].ne(0).all(axis=1)
dev["D_fail_I_all_safe"] = dev.D300.ne(0) & dev[actors].eq(0).all(axis=1)
dev["D_safe_I_all_fail"] = dev.D300.eq(0) & dev.I_all_fail
dev["old_safe_I_all_fail"] = dev.A.eq(0) & dev.I_all_fail
dev["stable7"] = dev[["A", *actors, "D300", "C275", "C300"]].eq(0).all(axis=1)
fit = pd.read_csv(next(reports.glob("*Pilot13C*逐场*/275K动作可行性132场.csv")))
fit = fit.set_index(["地图编号", "场景ID", "车辆ID"], verify_integrity=True).sort_index()
assert fit.index.equals(dev.index[dev.C275.ne(0)])
dev["reach_evidence"] = np.where(dev.C275.eq(0), "C275自主通过",
    np.where(dev.index.isin(fit.index[fit["原边界找到安全轨迹"] == "是"]), "离线有界拟合后原生回放通过", "未确认"))
prior = pd.read_csv(next(p14.glob("开发集768*.csv"))).set_index(["地图编号", "场景ID", "主车ID"]).sort_index()
assert prior.index.equals(dev.index)
np.testing.assert_array_equal(prior["C275及历史拟合可达性证据"], dev.reach_evidence)
np.testing.assert_array_equal(prior["Pilot14两起点及32步原终点共同失败"].eq("是"), dev.p0_common_fail)
for col in ["A", *actors, "D300", "C275"]:
    np.testing.assert_array_equal(prior["原350K" if col == "A" else col],
                                  np.array(["安全到达", "首碰撞", "首次驶出", "无事故超时"])[dev[col]])
record("dev", "all", dev.reset_index(), "A", actors)
for group, g in dev.reset_index().groupby("group"):
    record("dev", group, g, "A", actors)

stats = pd.read_csv(p0 / "action_stats.csv")
for model in ["D300", "C275", "C300"]:
    x = pd.read_csv(p0 / model / "action_pairs.csv", usecols=key + ["h", "changed", "old", "y"])
    x = x.merge(dev[["group", model]], on=key, how="left", validate="many_to_one")
    assert x.old.eq(x[model]).all()
    x = x[(x.group == "short_large") & (x.h == 3)]
    record(f"P0_{model}", "short_large_H3_all", x, "old", ["y"])
    record(f"P0_{model}", "short_large_H3_changed", x[x.changed], "old", ["y"])
    y = stats[(stats.model == model) & (stats.group == "short_large") &
              (stats.h == 3) & (stats.metric == "safe_flip")].iloc[0]
    a = counts[-1]
    assert (y.n, y["count"], y.hit_maps) == (a["n"], a["gain"] + a["loss"], a["flip_maps"])

# These selected training records only report seed and map ID. Never join them to dev.
release = pd.concat([pd.read_csv(p10 / f"release_{s}.csv") for s in seeds])
assert set(release.map_id).isdisjoint(dev.index.get_level_values("map_id"))
for subset, x in [("selected", release), ("duration_gt3", release.query("duration > 3")),
                  ("t0", release.query("t == 0")), ("t0_gt3", release.query("t == 0 and duration > 3"))]:
    record("release", subset, x, "autonomous", ["one", "three", "full", "full_plus_reference", "replay"])
handoff, steer, retain = [pd.read_csv(p12 / (name + ".csv")) for name in ("handoff", "steer", "retain")]
axis = handoff[(handoff.long_only != 0) & (handoff.steer_only == 0)]
for left, right in [(release.query("autonomous != 0 and full == 0"), handoff),
                    (axis, retain), (axis[axis.bearing_deg.abs() >= 25], steer)]:
    k = ["seed", "map_id", "t", "duration"]
    assert left.set_index(k, verify_integrity=True).sort_index().index.equals(right.set_index(k).sort_index().index)
record("handoff", "I_fail_full_safe", handoff, "autonomous", [c for c in handoff if c.startswith("top_") and c not in ("top_accel", "top_steer")])
record("retain", "steer_only", retain, "parent_autonomous", ["keep_autonomous", "free_autonomous"])
longer = steer[steer.duration > 6]
for subset, x in [("large", steer), ("large_duration_gt6", longer)]:
    record("steer", subset, x, "steer_free", [c for c in x if c.startswith("steer_") and c != "steer_only"])
same = longer.parent_steer * longer.target_steer > 0
shortfall = longer.target_steer.abs() - longer.parent_steer.abs()
valid = longer.merge(retain[["seed", "map_id", "valid_steps"]], validate="one_to_one")
print("steer duration>6: t=0, same sign, same shortfall>0.25, shortened, median abs(parent,target)",
      longer.t.eq(0).sum(), same.sum(), (same & (shortfall > .25)).sum(), (valid.valid_steps < valid.duration).sum(),
      longer.parent_steer.abs().median(), longer.target_steer.abs().median())
for s, arm in zip(seeds, actors):
    folder = p12 / str(s)
    x = dev[[arm, "group"]].copy()
    for variant in ["parent", "retain_free", "retain_keep"]:
        y = read(folder / f"{variant}_dev.csv")
        assert x.index.equals(y.index)
        x[variant] = y.outcome
    assert x.parent.eq(x[arm]).all()
    record("retain_dev", "all", x.reset_index(), arm, ["retain_keep", "retain_free"])
    for group, g in x.reset_index().groupby("group"):
        record("retain_dev", group, g, arm, ["retain_keep", "retain_free"])

dev.to_csv(here / "history_dev.csv", encoding="utf-8-sig")
pd.DataFrame(counts).to_csv(here / "history_counts.csv", index=False)
print(dev.groupby("group").sum(numeric_only=True).iloc[:, 7:].to_string())
