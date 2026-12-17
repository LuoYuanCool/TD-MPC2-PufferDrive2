"""C_v12 CPU-only reporting. Use only this study's first-life data and milestone clocks."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis"
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "build/matplotlib"))
sys.path.insert(0, str(ROOT.parent))
from C_v11.driving import (COHORTS, BANDS, DRAWS, SEED, EVENTS, FIELDS, KEYS, hist,
                            point, interval, labels, cross, draws_for, draw_metrics, save)
import numpy as np
import pandas as pd

RUNS = ("D1","R1","B1","A1","R2","B2","D2","B3","D3","R3")
MAIN = tuple(g for g in RUNS if g!="A1")
STEPS = (0,5000,*range(10000,300001,10000))
KEY_STEPS = (0,5000,10000,*range(50000,300001,50000))
AXES = ("agent_transitions", "first_life_transitions", "step", "train_seconds", "wall_seconds")
THRESHOLDS = (60,70,80,85,90)
CONTRASTS = ("D-R","B-R","D-B","B-A","D-A")
EXTRA_EVENTS = ("first_incident_collision","first_incident_offroad",
                "repeat_incident_collision","repeat_incident_offroad",
                "first_collision_events","first_offroad_events","repeat_collision_events","repeat_offroad_events")
assert DRAWS == 20000 and SEED == 20261119 and len(STEPS)==32


def folder(g,t,c):
    return (ROOT/g/"evaluations" if c=="fixed" else ROOT/c/g)/str(t)


def read(g,t,c):
    path=folder(g,t,c)
    m=json.loads((path/"default_actor.json").read_text())
    if (m["experiment"],m["group"],m["step"],m["cohort"],m["evaluation_seed"],m["condition_mode"],m["mode"],m["dt"]) != (
            "C_v12",g,t,c,SEED,"default","default_actor",.1):
        raise ValueError(f"Unexpected eval identity in {path}")
    src=path/"default_actor_all_vehicles.csv"
    d=pd.read_csv(src,dtype={"scenario_id":str},float_precision="round_trip").set_index(hist.KEY,verify_integrity=True).sort_index()
    d["incident"]=d.collision|d.offroad
    d["events"]=d.collision_events+d.offroad_events
    if (len(d)!=COHORTS[c] or d.is_target.sum()!=256 or d.index.get_level_values(0).nunique()!=256
        or not d.safe_success.eq(d.success&~d.incident).all() or not d.timeout.eq(~d.success).all()
        or not d.dnf.eq(d.timeout&~d.incident).all() or not np.isfinite(d[KEYS].to_numpy(float)).all()):
        raise ValueError(f"Incomplete first-life results {src}")
    if c=="fixed" and (sum(d.start_goal_distance>=100),sum(d.is_target & ~d.starts_inside_goal_radius))!=(272,224):
        raise ValueError(f"Wrong fixed population {src}")
    for k in ("collision","offroad"):
        if not (d["first_"+k+"_events"].astype(int)+d["repeat_"+k+"_events"]==d[k+"_events"]).all():
            raise ValueError(f"Inconsistent {k} episodes at {src}")
        if not (d["first_incident_"+k].astype(int)+d["repeat_incident_"+k]==d[k+"_events"]).all():
            raise ValueError(f"Inconsistent first {k} and repeat counts at {src}")
    d.attrs["source"]=str(src.relative_to(ROOT))
    return d


def model_fields(g):
    return dict(model=g,seed=int(g[1]),method=g[0])


def load_axes(partial=False):
    rows={}
    for g in RUNS:
        p=ROOT/g/"logs/milestones.jsonl"
        if partial and not p.is_file():
            continue
        for line in p.read_text().splitlines():
            try:
                r=json.loads(line)
            except json.JSONDecodeError:
                if partial:
                    continue
                raise
            t=int(r["gradient_updates"])
            if t not in STEPS:
                raise ValueError(f"Unexpected checkpoint {g} {t}")
            rows[g,t]={k:r[k] for k in ("agent_transitions","total_world_steps","wall_seconds",
                                       "train_seconds","eval_seconds","readout_updates","readout_seconds")}
            rows[g,t]["first_life_transitions"]=r["replay_committed_transitions"]
        if not partial:
            for t in STEPS:
                if rows[g,t]["total_world_steps"]!=10000+16*((t+15)//16):
                    raise ValueError(f"Wrong vector boundary {g} {t}")
    return rows


def point_fields(d):
    r=point(d)
    for k in EXTRA_EVENTS:
        r[k]=int(d[k].sum())
    for q,x in zip((10,50,90),np.percentile(d.average_speed,[10,50,90])):
        r[f"average_speed_p{q}"]=x
    return r


def progress():
    """One inexpensive update per new evaluation, re-read if a resumed run replaces a file."""
    from fcntl import flock,LOCK_EX,LOCK_NB
    with (OUT/"progress.lock").open("a+") as lock:
        try:
            flock(lock,LOCK_EX|LOCK_NB)
        except BlockingIOError:
            return
        path=OUT/"progress.csv"
        old={}
        if path.exists():
            for r in pd.read_csv(path).to_dict("records"):
                old.setdefault((r["model"],r["step"]),[]).append(r)
        axes=load_axes(partial=True)
        rows=[]
        for (g,t),axis in axes.items():
            src=folder(g,t,"fixed")/"default_actor.json"
            if not src.exists():
                continue
            stamp=str(src.stat().st_mtime_ns)+"-"+str(src.with_name("default_actor_all_vehicles.csv").stat().st_mtime_ns)
            if (g,t) in old and old[g,t][0].get("mtime")==stamp:
                rows.extend({**r,**axis} for r in old[g,t])
                continue
            d=read(g,t,"fixed")
            for scope in hist.SCOPES:
                for band in (BANDS[:3] if scope=="all_agents" else ("all",)):
                    x=hist.dist(hist.scoped(d,scope),band)
                    rows.append(dict(cohort="fixed",step=t,source=d.attrs["source"],scope=scope,band=band,
                                     mtime=stamp,**model_fields(g),**axis,**point_fields(x)))
        if rows:
            table=pd.DataFrame(rows)
            save(table,path)
            if not (OUT/"driving_timing.json").exists():
                save(table[table.band=="all"].drop(columns="mtime"),OUT/"learning_curve.csv")
            print("C_v12 fixed evaluations",len(table[table.band.eq("all") & table.scope.eq("all_agents")]),"/ 320",flush=True)


def deadlines(d,info,tables):
    """At t=60/80, condition speed and goal distance on still active focal vehicles."""
    for left in (3,1):
        reached=d[f"reached_at_{left}s_left"]
        x=d[~reached]
        r=dict(**info,seconds_left=left,n_reached=int(reached.sum()),n_active=len(x))
        for k in ("distance","speed"):
            a=x[f"{k}_at_{left}s_left"].to_numpy(float)
            if len(a):
                if not np.isfinite(a).all():
                    raise ValueError(f"Nonfinite snapshot {info} at {left}s")
                r[k+"_mean"]=a.mean()
                r.update({f"{k}_p{q}":v for q,v in zip((10,25,50,75,90),np.percentile(a,[10,25,50,75,90]))})
                if k=="speed":
                    r["n_active_speed_below_0_5"]=int((a<.5).sum())
        r.update(n_long_stationary=int(d.long_stationary.sum()),average_speed=d.average_speed.mean())
        tables["long_deadline"].append(r)


def axis_plans(axes):
    """Normalize a trapezoid over measured common support. A never restricts the 9-run endpoint."""
    for key,runs,comparisons in (("primary",MAIN,CONTRASTS[:3]),("mechanism",("B1","D1","A1"),CONTRASTS[3:])):
        for axis in AXES:
            clocks={g:np.array([t if axis=="step" else axes[g,t][axis] for t in STEPS],float) for g in runs}
            lo=max(x[0] for x in clocks.values())
            hi=min(x[-1] for x in clocks.values())
            periods=[("full",lo,hi)]
            if axis=="step":
                periods.extend([("early",0.,100000.),("late",100000.,300000.)])
            for segment,start,end in periods:
                W={}
                for g,xs in clocks.items():
                    if not (xs[0]<=start<end<=xs[-1] and np.all(np.diff(xs)>0)):
                        raise ValueError(f"Unsupported integration for {g} {axis} {xs}")
                    l,r=xs[:-1],xs[1:]
                    a,b=np.maximum(l,start),np.minimum(r,end)
                    w=np.maximum(0.,b-a)/(end-start)
                    v=(a+b-2*l)/(2*(r-l))
                    weights=np.r_[w*(1-v),0.]+np.r_[0.,w*v]
                    np.testing.assert_allclose(weights.sum(),1.)
                    np.testing.assert_allclose(weights@xs,(start+end)/2.)
                    W[g]=weights
                yield dict(panel=key,axis=axis,segment=segment,start=start,end=end),comparisons,W


def add_pairs(panel,base,comparisons,tables,stem,counts=None):
    """Pair within seed first. Keep the same scenario draw indices for every seed and node."""
    diffs={}
    for name in comparisons:
        x,y=name.split("-")
        seeds=(1,) if y=="A" else (1,2,3)
        by_seed={}
        for s in seeds:
            g,h=x+str(s),y+str(s)
            v=by_seed[s]=panel[g]-panel[h]
            extra={}
            if counts is not None:
                rowinfo=dict(**base,comparison=name,seed=s)
                if base["kind"]=="endpoint" or (base["scope"]=="all_agents" and base["band"] in ("all","≥100")):
                    extra=cross(counts[g],counts[h],rowinfo,h,g,tables)
                else:
                    extra={"safe_success_"+k:n for k,n in hist.cross(counts[g],counts[h],"safe_success").items()}
            tables[stem+"_comparisons"].append(dict(**base,comparison=name,seed=s,**extra,**interval(v,base["n"])))
        diffs[name]=by_seed
        mean=sum(by_seed.values())/len(seeds)
        summary=dict(**base,comparison=name,seeds=len(seeds))
        scene=interval(mean,base["n"])
        for i,k in enumerate(FIELDS):
            a=np.array([v[0,i] for v in by_seed.values()])
            summary.update({f"{k}_s{s}":float(v[0,i]) for s,v in by_seed.items()})
            summary.update({k+"_mean":a.mean(),k+"_sd":a.std(ddof=1) if len(a)>1 else np.nan,
                            k+"_positive":int((a>1e-10).sum()),k+"_negative":int((a< -1e-10).sum()),
                            k+"_worst":a.min(),k+"_min":a.min(),k+"_max":a.max(),
                            k+"_low":scene[k+"_low"],k+"_high":scene[k+"_high"],k+"_draws":scene[k+"_draws"]})
        tables[stem+"_summary"].append(summary)
    if stem=="area" and base["panel"]=="primary":
        for s in (1,2,3):
            residual=diffs["D-R"][s]-diffs["B-R"][s]-diffs["D-B"][s]
            error=np.nanmax(abs(residual))
            assert error<1e-8
            tables["area_identity"].append(dict(**base,seed=s,safe_success_residual=residual[0,0],
                                                max_abs_over_metrics_and_draws=error))


def integrate(dist,plans,info,tables):
    for meta,comps,weights in plans:
        area={}
        for g,v in weights.items():
            a=area[g]=sum(w*dist[g,t] for t,w in zip(STEPS,v) if w)
            stats=interval(a,info["n"])
            row=dict(**info,**meta,**model_fields(g))
            for k in FIELDS:
                row[k+"_normalized"]=stats[k+"_delta"]
                row[k+"_auc"]=row[k+"_normalized"]*(meta["end"]-meta["start"])
                for suffix in ("low","high"):
                    row[k+"_"+suffix]=stats[k+"_"+suffix]
            tables["area"].append(row)
        add_pairs(area,{**info,**meta},comps,tables,"area")


def process(f,boot,axes,plans,cohort,scope,band,tables):
    data={k:hist.dist(hist.scoped(d,scope),band) for k,d in f.items()}
    ref=data["R1",300000]
    if ref.empty:
        return
    info=dict(cohort=cohort,scope=scope,band=band,n=len(ref),scenes=ref.index.get_level_values(0).nunique())
    full=scope=="all_agents" and band in ("all","≥100")
    integrated=full or (scope!="all_agents" and band=="all")
    times=STEPS if cohort=="fixed" else (300000,)
    dist={}
    for (g,t),d in data.items():
        if not ref.index.equals(d.index):
            raise ValueError(f"Unpaired vehicle identities for {g}@{t} {info}")
        axis=axes[g,t] if cohort=="fixed" else {}
        metrics=point_fields(d)
        row=dict(**info,**model_fields(g),step=t,source=d.attrs["source"],**axis)
        if band in ("≥100","≥200") and scope=="all_agents":
            deadlines(d,row,tables)
        row.update(metrics)
        tables["distance_strata"].append(row)
        if band=="all":
            tables["learning_curve" if cohort=="fixed" else "generalization"].append(row)
        # Full driving axes need every draw. Other bands only need intervals at key nodes.
        need=integrated or t in KEY_STEPS or t>=260000
        if need:
            dist[g,t]=draw_metrics(d,*boot)
        if t in KEY_STEPS:
            for idx,k in enumerate(("safe_success","incident","dnf")):
                v=dist[g,t][1:,idx]
                v=v[np.isfinite(v)]
                if len(v):
                    row[k+"_low"],row[k+"_high"]=np.quantile(v,[.025,.975])/100.
    for t in times:
        if t not in KEY_STEPS:
            continue
        add_pairs({g:dist[g,t] for g in RUNS},dict(**info,kind="endpoint" if t==300000 else f"{t//1000}K",step=t),
                  CONTRASTS,tables,"paired",{g:data[g,t] for g in RUNS})
    if cohort!="fixed":
        return
    late={}
    for g in RUNS:
        series=np.array([dist[g,t][0] if (g,t) in dist else draw_metrics(data[g,t],boot[0],boot[1][:1])[0] for t in STEPS])
        row=dict(**info,**model_fields(g))
        for j,k in enumerate(FIELDS):
            v=series[:,j]
            if np.isfinite(v).all():
                row.update({k+"_mean5":v[-5:].mean(),k+"_sd5":v[-5:].std(ddof=0),k+"_peak":v.max(),
                            k+"_peak_steps":",".join(str(t) for t,y in zip(STEPS,v) if y==v.max()),k+"_final":v[-1]})
        tables["driving_stability"].append(row)
        late[g]=sum(dist[g,t] for t in STEPS[-5:])/5.
        if full:
            for a,b in ((0,100000),(100000,300000),(250000,300000)):
                base=dict(**info,**model_fields(g),start=a,end=b)
                extra=cross(data[g,b],data[g,a],base,f"{g}@{a//1000}K",f"{g}@{b//1000}K",tables)
                tables["temporal_comparisons"].append(dict(**base,**extra,**interval(dist[g,b]-dist[g,a],len(ref))))
    add_pairs(late,dict(**info,kind="mean5",step=None),CONTRASTS,tables,"paired")
    if integrated:
        integrate(dist,plans,info,tables)


def thresholds(tables):
    r={(x["model"],x["step"],x["band"]):x for x in tables["distance_strata"] if x["scope"]=="all_agents" and x["cohort"]=="fixed"}
    for g in RUNS:
        for threshold in THRESHOLDS:
            passed=np.array([r[g,t,"all"]["n_safe_success"]*100>=threshold*r[g,t,"all"]["n"] for t in STEPS])
            for kind,length in (("first",1),("confirmed",3)):
                success=np.flatnonzero(np.convolve(passed,np.ones(length),mode="valid")==length)
                row=dict(**model_fields(g),threshold=threshold,kind=kind,attained=bool(len(success)))
                if len(success):
                    t=STEPS[success[0]+length-1]
                    d=r[g,t,"all"]
                    row["step"]=t
                    for key in ("agent_transitions","first_life_transitions","total_world_steps","train_seconds","wall_seconds",
                                "n_safe_success","safe_success_rate","n_incident","incident_rate","n_dnf","dnf_rate"):
                        row[key]=d[key]
                    long=r[g,t,"≥100"]
                    row.update(n_long=long["n"],n_long_safe=long["n_safe_success"],long_safe_rate=long["safe_success_rate"],
                               long_incident_rate=long["incident_rate"],long_dnf_rate=long["dnf_rate"])
                tables["thresholds"].append(row)
    groups=pd.DataFrame(tables["thresholds"]).groupby(["method","kind","threshold"])
    for (method,kind,threshold),df in groups:
        tables["threshold_summary"].append(dict(method=method,kind=kind,threshold=threshold,
            attained=int(df.attained.sum()),runs=len(df),missed=",".join(df.model[~df.attained])))


def compute():
    start=monotonic()
    tables=defaultdict(list)
    axes=load_axes()
    plans=list(axis_plans(axes))
    for cohort in COHORTS:
        f={}
        for g in RUNS:
            for t in (STEPS if cohort=="fixed" else (300000,)):
                d=read(g,t,cohort)
                if f:
                    ref=next(iter(f.values()))
                    hist.paired_inputs(ref,d,background=True)
                    np.testing.assert_allclose(ref[["v0","w_progress","w_comfort","w_risk"]],
                                               d[["v0","w_progress","w_comfort","w_risk"]],rtol=0.,atol=1e-5)
                f[g,t]=d
        ref=next(iter(f.values()))
        keys=["map_id","is_target","start_goal_distance","starts_inside_goal_radius"]
        outcomes=pd.concat([ref[keys],pd.DataFrame({f"{g}@{t//1000}K":labels(d) for (g,t),d in f.items()},index=ref.index)],axis=1)
        save(outcomes.reset_index(),OUT/f"outcomes_{cohort}.csv")
        boot=draws_for(ref)
        for scope in hist.SCOPES:
            for band in (BANDS if scope=="all_agents" else ("all",)):
                process(f,boot,axes,plans,cohort,scope,band,tables)
        del f,ref,boot,outcomes
        print(cohort,"completed in",round(monotonic()-start,1),"s",flush=True)
    thresholds(tables)
    for name,rows in tables.items():
        save(pd.DataFrame(rows),OUT/(name+".csv"))
    from cv12_driving_tables import write
    write()
    hist.dump(OUT/"driving_timing.json",dict(
        primary="D-R / agent_transitions / full / all_agents / all",
        units="Rates are fractions in point and threshold tables. AUC, stability and paired rates use percent or percentage points.",
        seed=SEED,draws=DRAWS,training_seeds=[1,2,3],cohorts=COHORTS,
        sampling="Multinomial scene counts reused for all vehicles, runs, seeds and times within each cohort. Mean CI conditional on the three training seeds.",
        segments="early 0–100K, late 100K–300K, full common support. Main panel all nine R/B/D, mechanism panel Seed 1 A/B/D.",
        fixed_evaluations=320,reevaluations=20,seconds=monotonic()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    progress() if args.partial else compute()
