"""C_v11 CPU-only paired driving analysis. All policies in one draw share whole WOMD scenes."""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "build/matplotlib"))
sys.path.insert(0, str(ROOT.parent))
from C_v7.analysis_cv7 import DRAWS, SEED, draws_for, hist
import numpy as np
import pandas as pd

assert DRAWS == 20000 and SEED == 20261119
GROUPS = tuple("RDABC")
EXTERNAL = {"V10-I": ("C_v10", "I"), "V8-A": ("C_v8", "A")}
COHORTS = {"fixed": 1802, "independent": 1691, "fresh": 1843}
STEPS = tuple(range(250000, 300001, 5000))
BANDS = ("all", "<100", "≥100", "<25", "25–50", "50–100", "100–150", "150–200", "≥200")
PAIRS = [("D", "A"), ("D", "R"), ("D", "B"), ("D", "C"), ("B", "A"), ("C", "A"), ("A", "R"),
         ("R", "V10-I"), ("D", "V10-I"), ("D", "V8-A"), ("R", "V8-A")]
FACTORS = {
    "D-B-C+A": dict(D=1, B=-1, C=-1, A=1),
    "reward_main": dict(B=.5, A=-.5, D=.5, C=-.5),
    "safety_main": dict(C=.5, A=-.5, D=.5, B=-.5),
}
# Point tables use fractions for rates, interval contrasts and area tables use pp/%.
EVENTS = ["safe_success", "incident", "dnf", "success", "collision", "offroad", "timeout", "long_stationary"]
RATES = EVENTS + ["route_completion"]
MEANS = ["average_speed", "distance_m", "episode_length", "episode_cost", "native_return", "ddr_v4_return"]
RATIOS = {"collision_per_km": ("collision_events", "distance_m", 1000.),
          "offroad_per_km": ("offroad_events", "distance_m", 1000.),
          "events_per_km": ("events", "distance_m", 1000.),
          "stationary_frame_rate": ("stationary_frames", "episode_length", 100.)}
FIELDS = RATES + MEANS + list(RATIOS)
KEYS = RATES + MEANS + [k for k, _, _ in RATIOS.values()]


def origin(group, step):
    if group == "V10-I" and step == 250000:
        return "C_v10", "shared"
    return EXTERNAL.get(group, ("C_v11", group))


def folder(group, step, cohort):
    run, src = origin(group, step)
    root = ROOT.parent / run
    return (root/src/"evaluations" if cohort == "fixed" else root/cohort/src) / str(step)


def read(group, step, cohort):
    path = folder(group, step, cohort)
    meta = json.loads((path / "default_actor.json").read_text())
    run, src = origin(group, step)
    if (meta.get("experiment","C_v8"), meta["group"], meta["step"], meta["cohort"], meta["evaluation_seed"],
            meta["condition_mode"], meta["mode"], meta["dt"]) != (run, src, step, cohort, SEED, "default", "default_actor", .1):
        raise ValueError(f"Incorrect cohort or evaluation mode at {path}")
    file = path / "default_actor_all_vehicles.csv"
    d = pd.read_csv(file, dtype={"scenario_id": str}, float_precision="round_trip")
    d = d.set_index(hist.KEY, verify_integrity=True).sort_index()
    d["incident"] = d.collision | d.offroad
    d["events"] = d.collision_events + d.offroad_events
    if (len(d) != COHORTS[cohort] or d.is_target.sum() != 256 or d.index.get_level_values(0).nunique() != 256
            or not d.safe_success.eq(d.success & ~d.incident).all() or not d.timeout.eq(~d.success).all()
            or not d.dnf.eq(d.timeout & ~d.incident).all() or not np.isfinite(d[KEYS].to_numpy(float)).all()):
        raise ValueError(f"Incomplete or inconsistent first lives in {file}")
    if cohort == "fixed" and (sum(d.start_goal_distance >= 100), sum(d.is_target & ~d.starts_inside_goal_radius)) != (272, 224):
        raise ValueError(f"Fixed population mismatch in {file}")
    d.attrs["source"] = str(file.relative_to(ROOT.parent))
    return d


def fleet(cohort, partial=False):
    f = {}
    if cohort == "fixed":
        if partial and not (folder("shared", STEPS[0], cohort) / "default_actor.json").is_file():
            return f
        shared = read("shared", STEPS[0], cohort)
        for g in GROUPS:
            f[g, STEPS[0]] = shared
    for g in GROUPS + (() if partial else tuple(EXTERNAL)):
        if cohort != "fixed":
            steps = [300000]
        elif g == "V8-A":
            steps = [300000]
        elif g == "V10-I":
            steps = STEPS
        else:
            steps = STEPS[1:]
        for step in steps:
            if partial and not (folder(g, step, cohort) / "default_actor.json").is_file():
                continue
            f[g, step] = read(g, step, cohort)
    ref = next(iter(f.values()))
    for d in f.values():
        hist.paired_inputs(ref, d, background=True)
        keys = ["v0", "w_progress", "w_comfort", "w_risk"]
        np.testing.assert_allclose(ref[keys], d[keys], atol=1e-5, rtol=0.)
    return f


def draw_metrics(d, ids, counts):
    """First row is the unresampled estimate. Empty bands or zero distance are undefined."""
    per_scene = np.zeros((len(ids), len(KEYS)+1))
    code = ids.get_indexer(d.index.get_level_values(0))
    assert (code >= 0).all()
    np.add.at(per_scene[:, :-1], code, d[KEYS].to_numpy(float))
    np.add.at(per_scene[:, -1], code, 1.)
    sums = counts @ per_scene
    with np.errstate(invalid="ignore", divide="ignore"):
        means = sums[:, :len(RATES)+len(MEANS)] / sums[:, -1:]
        means[:, :len(RATES)] *= 100
        ratios = [sums[:, KEYS.index(k)] * scale / sums[:, KEYS.index(j)] for k, j, scale in RATIOS.values()]
    return np.column_stack((means, *ratios))


def interval(a, n):
    draws = a[1:]
    q = np.full((2, a.shape[1]), np.nan)
    valid = np.isfinite(draws)
    all_valid = valid.all(0)
    if all_valid.any():
        q[:, all_valid] = np.quantile(draws[:, all_valid], [.025, .975], axis=0, overwrite_input=True)
    for j in np.flatnonzero(~all_valid & valid.any(0)):
        q[:, j] = np.quantile(draws[valid[:, j], j], [.025, .975])
    row = {field + "_" + suffix: value for suffix, values in
           (("delta", a[0]), ("low", q[0]), ("high", q[1]), ("draws", valid.sum(0)))
           for field, value in zip(FIELDS, values)}
    for field in EVENTS:
        for suffix in ("delta", "low", "high"):
            row[field + "_net_" + suffix] = n * row[field + "_" + suffix] / 100.
    return row


def point(d, a=None):
    row = hist.stats(d)
    row.update(n_incident=int(d.incident.sum()), incident_rate=d.incident.mean(),
               events_per_km=d.events.sum()/row["distance_km"] if row["distance_km"] else np.nan)
    if a is not None:
        for j, field in enumerate(FIELDS):
            k = field + "_rate" if field in EVENTS else field
            scale = 100 if field in RATES or field == "stationary_frame_rate" else 1
            valid = a[1:, j][np.isfinite(a[1:, j])]
            row[k+"_draws"] = len(valid)
            if len(valid):
                row[k+"_low"], row[k+"_high"] = np.quantile(valid, [.025, .975]) / scale
    return row


def labels(d):
    return np.select([d.safe_success, d.incident], ["safe", "incident"], default="clean_timeout")


def cross(x, y, info, source, destination, tables):
    """x is the candidate, y is its baseline. Flow runs y -> x in each scene."""
    assert x.index.equals(y.index)
    outcomes = ("safe", "incident", "clean_timeout")
    a, b = labels(y), labels(x)
    for start in outcomes:
        for end in outcomes:
            tables["transition_matrices"].append(dict(**info, source=source, destination=destination, initial=start,
                final=end, count=int(((a == start) & (b == end)).sum()), source_n=int((a == start).sum())))
    return {field + "_" + suffix: value for field in EVENTS for suffix, value in hist.cross(x, y, field).items()}


def effects(panel):
    for a, b in PAIRS:
        if a in panel and b in panel:
            yield a + "-" + b, panel[a]-panel[b], (a, b)
    for key, weights in FACTORS.items():
        yield key, sum(panel[g]*w for g, w in weights.items()), None


def milestone_axes(partial=False):
    rows = {}
    for g in GROUPS:
        rows[g, STEPS[0]] = dict(first_life_transitions=0, train_seconds=0., wall_seconds=0.)
        path = ROOT/g/"logs/milestones.jsonl"
        if partial and not path.exists():
            continue
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                if partial:
                    continue
                raise
            step = r["gradient_updates"]
            if step == STEPS[0]:
                continue
            assert step in STEPS and step-STEPS[0] == r["new_updates"]
            n = r["replay_committed_transitions"]-r["initial_counts"]["replay_committed_transitions"]
            rows[g, step] = dict(first_life_transitions=n, train_seconds=r["train_seconds"],
                                 wall_seconds=r["train_seconds"]+r["eval_seconds"])
    return rows


def area_weights(xs, end):
    """Normalized trapezoid weights, linearly interpolating only inside observed support."""
    assert 0 == xs[0] < end <= xs[-1] and np.all(np.diff(xs) > 0)
    w = np.zeros(len(xs))
    for i, left in enumerate(xs[:-1]):
        if left >= end:
            break
        right = min(xs[i+1], end)
        fraction = (right-left) / (xs[i+1]-left)
        w[i] += (right-left) * (1.-fraction/2.)
        w[i+1] += (right-left) * fraction/2.
    np.testing.assert_allclose(w.sum(), end)
    return w/end


def area(dist, axes, info, tables):
    for axis in ("first_life_transitions", "train_seconds", "wall_seconds"):
        grids = {g: np.array([axes[g, t][axis] for t in STEPS], float) for g in GROUPS}
        end = min(grid[-1] for grid in grids.values())
        panel = {}
        for g, clock in grids.items():
            w = area_weights(clock, end)
            a = panel[g] = sum(dist[g, t]*v for t, v in zip(STEPS, w) if v > 0)
            stats = interval(a, info["n"])
            row = dict(**info, model=g, axis=axis, common_endpoint=end, observed_endpoint=clock[-1])
            for field in FIELDS:
                row[field+"_auc"] = stats[field+"_delta"]*end
                row[field+"_normalized"] = stats[field+"_delta"]
                for suffix in ("low", "high"):
                    row[field+"_"+suffix] = stats[field+"_"+suffix]
            tables["area"].append(row)
        for comparison, a, _ in effects(panel):
            tables["area_comparisons"].append(dict(**info, axis=axis, common_endpoint=end,
                comparison=comparison, **interval(a, info["n"])))


def process(f, boot, axes, cohort, scope, band, tables):
    data = {key: hist.dist(hist.scoped(d, scope), band) for key, d in f.items()}
    ref = data["R", 300000]
    if ref.empty:
        return
    info = dict(cohort=cohort, scope=scope, band=band, n=len(ref), scenes=ref.index.get_level_values(0).nunique())
    dist = {}
    for (g, t), d in data.items():
        if not ref.index.equals(d.index):
            raise ValueError(f"Unpaired IDs {g}@{t} {info}")
        if t == 250000 and g in GROUPS and g != "R":
            a = dist["R", t]
        else:
            a = draw_metrics(d, *boot)
        dist[g, t] = a
        clock = axes.get((g, t), {}) if cohort == "fixed" else {}
        row = dict(cohort=cohort, scope=scope, band=band, model=g, step=t, source=d.attrs["source"], **clock, **point(d, a))
        tables["distance_strata"].append(row)
        if band == "all":
            tables["learning_curve" if cohort == "fixed" else "generalization"].append(row)

    def contrast(panel, kind):
        for comparison, a, pair in effects(panel):
            extra = {}
            if kind == "endpoint" and pair:
                x, y = pair
                extra = cross(data[x, 300000], data[y, 300000], info, y+"@300K", x+"@300K", tables)
            tables["paired_comparisons"].append(dict(**info, comparison=comparison, kind=kind,
                                                      **extra, **interval(a, len(ref))))

    contrast({g: dist[g, 300000] for g in GROUPS+tuple(EXTERNAL)}, "endpoint")
    if cohort != "fixed":
        return
    late, delta = {}, {}
    for g in GROUPS+("V10-I",):
        series = np.array([dist[g, t][0] for t in STEPS])
        row = dict(**info, model=g)
        for j, field in enumerate(FIELDS):
            v = series[:, j]
            if np.isfinite(v).all():
                row.update({field+"_mean5": v[-5:].mean(), field+"_sd5": v[-5:].std(ddof=0),
                            field+"_initial": v[0], field+"_final": v[-1],
                            field+"_peak": v.max(), field+"_peak_steps": ",".join(str(t) for t, y in zip(STEPS, v) if y == v.max())})
        tables["driving_stability"].append(row)
        late[g] = sum(dist[g, t] for t in STEPS[-5:])/5.
        delta[g] = dist[g, 300000] - dist[g, 250000]
        extra = cross(data[g, 300000], data[g, 250000], info, g+"@250K", g+"@300K", tables)
        for kind, a in (("mean5", late[g]), ("300K-250K", delta[g])):
            tables["temporal_comparisons"].append(dict(**info, model=g, kind=kind,
                **(extra if kind == "300K-250K" else {}), **interval(a, len(ref))))
    if scope == "all_agents" and band in BANDS[:3]:
        contrast(late, "mean5")
        contrast(delta, "300K-250K")
        area(dist, axes, info, tables)
        for t in STEPS[:-1]:
            r, i = data["R", t], data["V10-I", t]
            tables["paired_comparisons"].append(dict(**info, comparison="R-V10-I", kind=f"{t//1000}K",
                **cross(r, i, info, f"V10-I@{t//1000}K", f"R@{t//1000}K", tables),
                **interval(dist["R", t]-dist["V10-I", t], len(ref))))


def save(table, dest):
    tmp = dest.with_suffix(f".{os.getpid()}.partial")
    table.to_csv(tmp, index=False, float_format="%.10g")
    tmp.replace(dest)


def progress():
    f = fleet("fixed", partial=True)
    if not f:
        return
    axes, rows = milestone_axes(partial=True), []
    for (g, t), d in f.items():
        for scope in hist.SCOPES:
            for band in (BANDS[:3] if scope == "all_agents" else ["all"]):
                subset = hist.dist(hist.scoped(d, scope), band)
                rows.append(dict(cohort="fixed", model=g, step=t, source=d.attrs["source"], scope=scope, band=band,
                                  **axes.get((g,t), {}), **point(subset)))
    table = pd.DataFrame(rows)
    save(table, OUT/"progress.csv")
    if not (OUT/"driving_timing.json").exists():
        save(table[table.band == "all"], ROOT/"learning_curve.csv")
    print("Completed fixed evaluations:", len(f)-len(GROUPS)+1, flush=True)


def plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    has_font = Path(font.get_file()).exists()
    if has_font:
        plt.rcParams.update({"font.family": font.get_name(), "axes.unicode_minus": False})
    figdir = ROOT / "figures"
    figdir.mkdir(exist_ok=True)
    colors = dict(R="#6c757d", D="#1559a3", A="#ce531b", B="#258456", C="#885898")
    for x, stem, xlabel, en in (("step","driving","累计更新（千次）","Updates (K)"),
                               ("first_life_transitions","first_life","新增首生转移（千条）","First-life transitions (K)"),
                               ("wall_seconds","wall_time","累计训练与评估时间（分钟）","Elapsed minutes")):
        fig, axs = plt.subplots(2, 2, figsize=(10, 6.4), constrained_layout=True)
        for ax, (band, metric, label, fallback) in zip(axs.flat, [
                ("all", "safe_success_rate", "全车无事故到达率", "Safe arrivals"),
                ("≥100", "safe_success_rate", "长途无事故到达率", "Long-distance safe arrivals"),
                ("all", "incident_rate", "事故车辆率", "Incident rate"),
                ("all", "dnf_rate", "无事故超时率", "Clean timeouts")]):
            for g in GROUPS:
                sub = df[(df.cohort == "fixed") & (df.scope == "all_agents") & (df.band == band) & (df.model == g)]
                sub = sub.sort_values("step")
                ax.plot(sub[x]/(60 if x == "wall_seconds" else 1000), sub[metric]*100., marker=".", ms=5, lw=1.6,
                        color=colors[g], label=g)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylabel((label if has_font else fallback)+" (%)")
            ax.set_xlabel(xlabel if has_font else en)
            ax.grid(axis="y", color=".9")
        axs[0, 0].legend(ncol=5, fontsize=8, loc="best", frameon=False, handlelength=1.4)
        fig.savefig(figdir/(stem+".png"), dpi=160)
        plt.close(fig)


def readout_rows(cohort):
    for g in "ABCD":
        path = folder(g, 300000, cohort) / "default_actor.json"
        meta = json.loads(path.read_text())
        r = meta["readout"]
        if r["frames"] != meta["all_agents"]["frames"]:
            raise ValueError(f"Readout frame count differs from first-life data in {path}")
        yield dict(model=g, cohort=cohort, step=300000, frames=r["frames"], drive_mae=r["drive_mae"],
                   drive_pred=r["drive_pred"], drive_true=r["drive_true"],
                   **{k+"_"+m:r[k][m] for k in ("incident","safe_goal") for m in ("brier","pred","true")})


def compute():
    start = monotonic()
    rows = defaultdict(list)
    for cohort in COHORTS:
        f = fleet(cohort)
        axes = milestone_axes() if cohort == "fixed" else {}
        if cohort != "fixed":
            rows["readout"].extend(readout_rows(cohort))
        boot = draws_for(f["R", 300000])
        vehicles = pd.concat({f"{g}@{t//1000}K": pd.Series(labels(d), index=d.index) for (g,t),d in f.items()}, axis=1)
        save(vehicles.reset_index(), OUT/f"outcomes_{cohort}.csv")
        for scope in hist.SCOPES:
            for band in BANDS if scope == "all_agents" else BANDS[:3]:
                process(f, boot, axes, cohort, scope, band, rows)
        print(cohort, "completed in", round(monotonic()-start, 1), "s", flush=True)
    tables = {key: pd.DataFrame(value) for key, value in rows.items()}
    for key, table in tables.items():
        save(table, (ROOT if key == "learning_curve" else OUT)/(key+".csv"))
    plot(tables["distance_strata"])
    hist.dump(OUT/"driving_timing.json", dict(
        main="D-A 300K, fixed, pooled first-life safe arrival", seed=SEED, bootstrap_draws=DRAWS,
        sampling="scenario clusters paired by scenario_id and track_id across branches and milestones",
        interval="percentile 2.5% and 97.5%, conditional on Seed 1",
        units="Point-table rates are fractions. Contrasts, stability and normalized AUC use percentages for rates and route completion.",
        area="Piecewise linear trapezoids on common support. wall_seconds includes previous evaluations through checkpoint availability. No prefitting or queue downtime.",
        factors=FACTORS, fixed_evaluations=51, reevaluations=10, seconds=monotonic()-start))
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Refresh progress from completed fixed-cohort files only")
    OUT.mkdir(parents=True, exist_ok=True)
    progress() if parser.parse_args().partial else compute()
