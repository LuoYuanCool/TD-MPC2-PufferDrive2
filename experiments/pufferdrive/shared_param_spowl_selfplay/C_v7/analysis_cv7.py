"""C_v7 offline first-life summaries. All inference is conditional on training Seed 1."""
from pathlib import Path
import json
import os
import sys

os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
V6 = ROOT.parent / "C_v6"
OUT = ROOT / "analysis"
sys.path.insert(0, str(V6))
import analysis_cv6 as hist

PROTOCOL = json.loads((ROOT / "configs/analysis_protocol.json").read_text())
SEED = PROTOCOL["bootstrap"]["seed"]
DRAWS = PROTOCOL["bootstrap"]["replicates"]
LATE = range(200000, 300001, 25000)
FINALS = {m: 300000 if m in ("C", "D") else 200000 for m in (*"ABCDRS", "Global")}
RATES = ["safe_success", "success", "collision", "offroad", "timeout", "dnf", "long_stationary",
         "timeout_never_3m", "timeout_after_3m", "timeout_2_3m", "route_completion"]
MEANS = ["average_speed_legacy", "average_speed", "end_goal_distance", "episode_cost",
         "native_return", "ddr_v4_return"]
METRICS = RATES + MEANS + ["collision_per_km", "offroad_per_km"]
PPO = "2B-PPO"
CROSS = {"cross100_200": 100000, "cross200_100": 200000}


def name(model, step):
    return model if model in CROSS or model == PPO else f"{model}@{step//1000}K"


def schedule(cohort):
    if cohort == "fixed":
        for m, stop in FINALS.items():
            steps = hist.STEPS if m == "Global" else range(100000 if m in ("R", "S") else 50000, stop+1, 25000)
            for step in steps:
                yield m, step
        yield from CROSS.items()
    else:
        for m in ("Global", "C", "D"):
            for step in ((100000, 200000) if m == "Global" else (200000, 300000)):
                yield m, step
    yield PPO, 200000  # file index only, never the PPO training budget


def load(cohort, model, step):
    group = "PPO" if model == PPO else model
    parent = ROOT/group/"evaluations" if cohort == "fixed" else ROOT/cohort/group
    folder = parent/str(step)
    meta = folder/"default_actor.json"
    legacy_ppo = False
    if cohort == "fixed" and (model == "Global" or (model in ("R","S") and step == 100000)):
        d, _ = hist.read("Global", step)
        source = V6/"Global"/"evaluations"/str(step)/"default_actor_all_vehicles.csv"
    elif meta.exists():
        info = json.loads(meta.read_text())
        if (info["group"], info["step"], info["cohort"], info["evaluation_seed"]) != (group, step, cohort, SEED):
            raise ValueError(f"Wrong evaluation identity in {meta}")
        source = folder/"default_actor_all_vehicles.csv"
        d = pd.read_csv(source, dtype={"scenario_id":str}, float_precision="round_trip")
        d = d.set_index(hist.KEY, verify_integrity=True).sort_index()
        if len(d) != info["all_agents"]["n_vehicles"]:
            raise ValueError(f"Partial evaluation: {source}")
    elif cohort == "independent" and model == "Global" and step == 200000:
        d, _ = hist.read(model, step, cohort=cohort)
        source, _ = hist.paths(model, step, "default_actor", cohort)
    elif cohort != "fresh" and model == PPO:
        d, _ = hist.read(PPO, step, cohort=cohort)
        source, _ = hist.paths(PPO, step, "all_ppo", cohort)
        legacy_ppo = True
    else:
        return None

    if d.index.get_level_values("scenario_id").nunique() != 256 or d.is_target.sum() != 256:
        raise ValueError(f"Missing scenes or designated vehicles in {source}")
    if cohort == "fixed" and (len(d), (d.is_target & ~d.starts_inside_goal_radius).sum()) != (1802, 224):
        raise ValueError(f"Unexpected fixed evaluation vehicle population in {source}")
    if not (d.safe_success.eq(d.success & ~d.collision & ~d.offroad).all() and d.timeout.eq(~d.success).all()):
        raise ValueError(f"Inconsistent outcomes in {source}")
    if legacy_ppo:
        # Archived PPO tables contain only post-zeroing speed and older DDR returns.
        d["average_speed"] = np.nan
        d["ddr_v4_return"] = np.nan
    d["timeout_never_3m"] = d.timeout & ~d.entered_3m
    d["timeout_after_3m"] = d.timeout & d.entered_3m
    d.attrs["source"] = str(source.relative_to(ROOT.parent))
    return d


def stats(d):
    row = hist.stats(d)
    for k in ("timeout_never_3m", "timeout_after_3m"):
        row["n_"+k] = int(d[k].sum())
        row[k+"_rate"] = float(d[k].mean())
    return row


def draws_for(reference):
    # The same complete scene resample is used for all models, time points, scopes
    # and distance bands. Each scoped ratio reweights by the sampled vehicle count.
    ids = reference.index.get_level_values(0).unique().sort_values()
    n = len(ids)
    counts = np.empty((DRAWS+1,n), np.float64)
    counts[0] = 1.
    counts[1:] = np.random.default_rng(SEED).multinomial(n, np.full(n,1./n), size=DRAWS)
    return ids, counts


def sampled_metrics(d, ids, draws):
    # Row zero is the estimate on all observed first lives. Remaining rows are draws.
    values = d[RATES + MEANS + ["collision_events", "offroad_events", "distance_m"]].to_numpy(float)
    by_scene = np.zeros((len(ids), values.shape[1]+1))
    code = ids.get_indexer(d.index.get_level_values(0))
    np.add.at(by_scene[:,:-1], code, values)
    np.add.at(by_scene[:,-1], code, 1.)
    totals = draws @ by_scene
    with np.errstate(divide="ignore", invalid="ignore"):
        totals[:,:len(RATES)] *= 100.
        totals[:,:-4] /= totals[:, -1:]
        totals[:,-4:-2] /= totals[:, -2:-1] / 1000.
    return totals[:,:-2]


def estimate(delta):
    out = {}
    # An empty distance band in a resample or zero mileage has no defined rate.
    for j,k in enumerate(METRICS):
        a = delta[:,j]
        if not np.isfinite(a[0]):
            continue
        valid = a[1:][np.isfinite(a[1:])]
        low, high = np.quantile(valid, [.025,.975])
        out.update({k+"_delta":a[0], k+"_low":low, k+"_high":high, k+"_draws":len(valid)})
    return dict(**out, pp=out["safe_success_delta"], low=out["safe_success_low"], high=out["safe_success_high"])


def comparisons(cohort):
    if cohort == "fixed":
        for pair in PROTOCOL["paired"]:
            a,b = pair.split("-")
            yield name(a,200000), name(b,200000)
        for m in FINALS:
            yield name(m,200000), name(m,100000)
        # Supplemental descriptive comparisons, separate from the preregistered effects.
        for m in ("C","D"):
            for t in (200000,300000):
                for base in ("Global@100K","Global@200K",PPO):
                    yield name(m,t),base
    else:
        for m in ("C","D"):
            for step in (200000,300000):
                for base in ("Global@100K","Global@200K",PPO):
                    yield name(m,step), base
        yield "D@200K", "C@200K"
        yield "Global@200K", "Global@100K"
        yield "Global@100K", PPO
        yield "Global@200K", PPO
    yield "D@300K", "C@300K"
    for m in ("C","D"):
        yield name(m,300000), name(m,200000)


def compare(left, right, data, values, info):
    a,b = data[left],data[right]
    net = hist.cross(a,b,"safe_success")
    gains = hist.cross(a,b,"success")
    return dict(**info, comparison=left+" - "+right, left=left, right=right,
                safe_a=int(a.safe_success.sum()), safe_b=int(b.safe_success.sum()), **net,
                **{"arrival_"+k:v for k,v in gains.items()},
                **estimate(values[left]-values[right]))


def cross_play(data, values, info, tables):
    # Rows denote target policy age; columns denote all surrounding policies.
    keys = ["Global@100K","cross200_100","cross100_200","Global@200K"]
    for key, t, b in zip(keys,(100,200,100,200),(100,100,200,200)):
        if key in data:
            tables["cross_selfplay"].append(dict(cohort="fixed", scope=info["scope"], label=key,
                target_step=t*1000, background_step=b*1000, **stats(data[key])))
    if not all(k in data for k in keys):
        return
    for effect,i,j in [("target_bg100",1,0),("target_bg200",3,2),("bg_target100",2,0),
                       ("bg_target200",3,1),("joint_change",3,0)]:
        tables["cross_effects"].append(dict(effect=effect,**compare(keys[i],keys[j],data,values,info)))
    a,b,c,d = (values[k] for k in keys)
    for effect,delta in [("target_main",.5*((b-a)+(d-c))), ("background_main",.5*((c-a)+(d-b))),
                         ("interaction",(d-c)-(b-a))]:
        tables["cross_effects"].append(dict(effect=effect, **info, **estimate(delta)))


def analyse_slice(data, bootstrap, cohort, scope, band, tables):
    first = next(iter(data.values()))
    if not len(first):
        return
    info = dict(cohort=cohort, scope=scope, band=band, n=len(first),
                scenes=first.index.get_level_values(0).nunique())
    pairs = [(a,b) for a,b in comparisons(cohort) if a in data and b in data]
    required = set(x for pair in pairs for x in pair)
    late = [m for m in "CD" if cohort == "fixed" and all(name(m,s) in data for s in LATE)]
    cross = cohort == "fixed" and scope != "all_agents" and band == "all"
    if late:
        required.update(name(m,s) for m in late for s in LATE)
    if cross:
        required.update(k for k in (*CROSS,"Global@100K","Global@200K") if k in data)
    values = {k:sampled_metrics(data[k], *bootstrap) for k in required}
    destination = tables["paired_comparisons" if band == "all" else "paired_by_distance"]
    for left,right in pairs:
        destination.append(compare(left,right,data,values,info))
    if late:
        # Average five point estimates within each draw, including event/km ratios.
        for m in late:
            nodes = [name(m,s) for s in LATE]
            values[m+"@mean"] = sum(values[k] for k in nodes)/len(nodes)
            if band == "all":
                row = dict(**info, model=m, nodes=5, first_step=200000, last_step=300000)
                for j,k in enumerate(METRICS):
                    x = np.array([values[node][0,j] for node in nodes])
                    scale = 100. if k in RATES else 1.
                    field = k+"_rate" if k in RATES and k != "route_completion" else k
                    row[field] = x.mean()/scale
                    row[field+"_sd_nodes"] = x.std()/scale
                    row[field+"_low"], row[field+"_high"] = np.nanquantile(
                        values[m+"@mean"][1:,j]/scale, [.025,.975])
                tables["late_mean"].append(row)
    if len(late) == 2:
        row = dict(**info, comparison="D@mean - C@mean", left="D@mean", right="C@mean",
                   **estimate(values["D@mean"]-values["C@mean"]))
        counts = []
        for step in LATE:
            a, b = data[name("D",step)], data[name("C",step)]
            counts.append(dict(safe_a=a.safe_success.sum(), safe_b=b.safe_success.sum(),
                               **hist.cross(a,b,"safe_success")))
        row.update(pd.DataFrame(counts).mean().to_dict())
        destination.append(row)
    if cross:
        cross_play(data,values,info,tables)


def gather():
    tables = {k:[] for k in ("learning_curve","distance_strata","paired_comparisons","paired_by_distance",
                             "peak_final","late_mean","generalization","cross_selfplay","cross_effects")}
    for cohort in ("fixed","independent","fresh"):
        fleet = {}
        for model,step in schedule(cohort):
            d = load(cohort,model,step)
            if d is None:
                continue
            tag = name(model,step)
            if fleet:
                hist.paired_inputs(d, next(iter(fleet.values())))
            fleet[tag] = d
            if model in CROSS:
                continue
            info = dict(cohort=cohort, model=model, step=step if model!=PPO else None, label=tag,
                        source=d.attrs["source"], ppo_agent_steps=2_000_158_720 if model==PPO else None)
            for scope in hist.SCOPES:
                part = hist.scoped(d,scope)
                key = "learning_curve" if cohort=="fixed" else "generalization"
                tables[key].append(dict(**info, scope=scope, **stats(part)))
                for band in hist.DISTANCES:
                    subset = hist.dist(part,band)
                    if len(subset):
                        tables["distance_strata"].append(dict(**info,scope=scope,band=band,**stats(subset)))
        if not fleet:
            continue
        bootstrap = draws_for(next(iter(fleet.values())))
        for scope in hist.SCOPES:
            selected = {k:hist.scoped(d,scope) for k,d in fleet.items()}
            analyse_slice(selected,bootstrap,cohort,scope,"all",tables)
            if scope == "all_agents":
                for band in hist.DISTANCES:
                    if band != "all":
                        subset = {k:hist.dist(d,band) for k,d in selected.items()}
                        analyse_slice(subset,bootstrap,cohort,scope,band,tables)
    for model,final in FINALS.items():
        rows = [r for r in tables["learning_curve"] if r["model"]==model and r["scope"]=="all_agents"]
        if not rows:
            continue
        peak = max(r["n_safe_success"] for r in rows)
        for r in rows:
            is_peak = r["n_safe_success"]==peak
            if is_peak or r["step"]==final:
                tables["peak_final"].append(dict(**r,is_peak=is_peak,is_final=r["step"]==final,
                                                 latest_available_step=rows[-1]["step"]))
    return tables


def main():
    OUT.mkdir(exist_ok=True)
    for key,rows in gather().items():
        if not rows:
            continue
        path = (ROOT if key=="learning_curve" else OUT)/(key+".csv")
        df = pd.DataFrame(rows)
        for k in ("step","ppo_agent_steps"):
            if k in df:
                df[k] = df[k].astype("Int64")
        tmp = path.with_suffix(".partial")
        df.to_csv(tmp,index=False)
        tmp.replace(path)
        print(f"{path.name}: {len(df)}")


if __name__ == "__main__":
    main()
