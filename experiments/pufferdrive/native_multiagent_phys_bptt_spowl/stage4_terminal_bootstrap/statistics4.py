"""Scene-paired ITT and original Gate thresholds. No model calls."""
import argparse
import math
import numpy as np
from setup4 import OUT,DATA,RESULTS,SEED,MAIN,read,save,csv_write
FIELDS=("full_native_ddr","full_native_cost","native_ddr","native_cost")


def quant(x):
    x=np.asarray(x)
    if not len(x):
        return dict(n=0,mean=None,p5=None,p50=None,p95=None)
    return dict(n=len(x),mean=float(x.mean()),**dict(zip(("p5","p50","p95"),map(float,np.percentile(x,[5,50,95])))))


_DRAW={}
def weights(n,B,seed):
    key=(n,B,seed)
    if key not in _DRAW:
        rng=np.random.default_rng(seed)
        _DRAW[key]=rng.multinomial(n,np.full(n,1/n),size=B).astype(np.float64)/n
    return _DRAW[key]


def estimate(d,B=20000,seed=SEED):
    v=np.asarray(d,np.float64)
    if not len(v):
        return dict(n=0,mean=None,ci95=None,p_one_sided=None,sd=None,wins=0,losses=0,ties=0)
    mean=float(v.mean())
    D=weights(len(v),B,seed)
    vals=D@v
    # Recenter the paired scene differences at the least-favorable null
    # boundary E[D]=0. This is one-sided, not a CI-tail surrogate.
    null=D@(v-mean)
    p=float((1+(null>=mean-1e-14).sum())/(B+1))
    return dict(n=len(v),mean=mean,ci95=np.percentile(vals,[2.5,97.5]).tolist(),p_one_sided=p,
                sd=float(v.std(ddof=1)) if len(v)>1 else None,wins=int((v>1e-10).sum()),
                losses=int((v< -1e-10).sum()),ties=int((abs(v)<=1e-10).sum()))


def holm(tests):
    ordered=sorted(tests,key=lambda r:r["p_one_sided"])
    running=0.
    n=len(ordered)
    for rank,r in enumerate(ordered):
        running=max(running,min(1.,(n-rank)*r["p_one_sided"]))
        r["p_holm"]=running
        r["holm_rank"]=rank+1
        r["family_size"]=n


def format_shards(phase):
    plan=read(DATA/phase/"plan.json")
    valid=[x for x in plan["anchors"] if x["active_start"]]
    ids={x["state_id"] for x in valid}
    offsets={x["offset"] for x in valid}
    by_h={h:{} for h in plan["horizons"]}
    files=[RESULTS/(phase+"_shards")/f"{offset:03}-h{h}.json" for offset in sorted(offsets) for h in plan["horizons"]]
    chunks=[read(p) for p in files]
    rows=[r for b in chunks for r in b["rows"]]
    for row in rows:
        target=by_h[row["horizon"]].setdefault((row["method"],row["channel"]),{})
        key=row["state_id"]
        assert key not in target
        target[key]=row
    for methods in by_h.values():
        assert len(methods)==next(iter(plan["shape_by_horizon"].values()))[1]
        assert all(set(x)==ids for x in methods.values())
        for key in ids:
            values=list(methods.values())
            for field in FIELDS:
                assert len({v[key]["base_"+field] for v in values})==1
            nonexec=[v[key] for v in values if not v[key]["executable"]]
            for r in nonexec:
                assert all(r["base_"+k]==r["plus_"+k]==r["minus_"+k] for k in FIELDS)
            exe=[v[key] for v in values if v[key]["executable"]]
            for side in ("realized_plus_l2","realized_minus_l2"):
                lengths=[r[side] for r in exe]
                assert not lengths or max(lengths)-min(lengths)<=1e-6
    assert all(b["check"]["repeated_native_checksum_match"] for b in chunks)
    return plan,valid,by_h,rows,[b["check"] for b in chunks]


def difference(row,key,compare):
    sign=1 if key.endswith("ddr") else -1
    return sign*(row["plus_"+key]-row[compare+"_"+key])


def subset_rows(group,subset,B):
    x=[row for row in group if subset(row)]
    native={}
    for var in FIELDS:
        native[var]={ref:estimate([difference(r,var,ref) for r in x],B=B) for ref in ("base","minus")}
    measurement=dict(scenes=len(x),zero_gradient=sum(r["zero_gradient"] for r in x),
                     executable=sum(r["executable"] for r in x),clipped=sum(r["clipped"] for r in x),
                     box_blocked=sum(r["box_blocked"] for r in x))
    for tag in ("full_cos_reward","full_cos_cost","local_cos_reward","local_cos_cost",
                "full_ref_norm_reward","full_ref_norm_cost","local_ref_norm_reward","local_ref_norm_cost"):
        measurement[tag]=quant([r[tag] for r in x if r.get(tag) is not None])
    measurement.update(plus_l2=quant([r["realized_plus_l2"] for r in x if r["executable"]]),
                       minus_l2=quant([r["realized_minus_l2"] for r in x if r["executable"]]))
    return dict(native= native,coverage=measurement)


def mean_random(methods,ids,field,compare="base"):
    return np.mean([[difference(methods[(f"random_{k}","random")][i],field,compare) for i in ids]
                    for k in range(1,9)],axis=0)


def get(methods,tag,ids,field):
    if tag[0]=="8-dir Random":
        return mean_random(methods,ids,field)
    rows=methods[tag]
    return np.asarray([difference(rows[i],field,"base") for i in ids])


def paired(methods,candidate,baseline,ids,B):
    return {field:estimate(get(methods,candidate,ids,field)-get(methods,baseline,ids,field),B=B) for field in FIELDS}


def main_contrasts(methods,valid,B):
    sides={
        "D-C vs random":(("D-C","cost"),("8-dir Random","random")),
        "D-C vs B":(("D-C","cost"),("B","cost")),
        "D-C vs C-C":(("D-C","cost"),("C-C","cost")),
        "D-C vs B_phys":(("D-C","cost"),("B_phys","cost")),
        "D-C vs implicit_full":(("D-C","cost"),("implicit_full","cost")),
        "D-R vs random":(("D-R","reward"),("8-dir Random","random")),
        "D-R vs B":(("D-R","reward"),("B","reward")),
        "D-R vs C-R":(("D-R","reward"),("C-R","reward")),
        "D-R vs B_phys":(("D-R","reward"),("B_phys","reward")),
        "D-R vs implicit_full":(("D-R","reward"),("implicit_full","reward")),
        "D-RC vs D-R":(("D-RC","joint"),("D-R","reward")),
        "D-RC vs D-C":(("D-RC","joint"),("D-C","cost")),
        "D-RC vs C-RC":(("D-RC","joint"),("C-RC","joint")),
        "B vs A as reward":(("B","reward"),("A","reward")),
        "B vs A as cost":(("B","cost"),("A","cost"))
    }
    ids=[r["state_id"] for r in valid]
    strata=sorted({r["stratum"] for r in valid})
    partitions={"all":ids,"active_moving_neighbor":[r["state_id"] for r in valid if r["active_moving_neighbor"]]}
    partitions.update({s:[r["state_id"] for r in valid if r["stratum"]==s] for s in strata})
    v={}
    for key,(a,b) in sides.items():
        v[key]={s:paired(methods,a,b,ks,B) for s,ks in partitions.items()}
    for p,target in (("D-C","full_native_cost"),("D-R","full_native_ddr")):
        ref="C-C" if p=="D-C" else "C-R"
        holm([v[f"{p} vs {x}"]["all"][target] for x in ("random","B",ref)])
    return v


def analyze(phase):
    cfg=read(OUT/"configs/design.json")
    B=cfg["bootstrap_replicates"]
    plan,valid,by_h,rows,checks=format_shards(phase)
    prefix="step4_2_dev80" if phase=="dev80" else "step4_3_holdout"
    csv_write(RESULTS/f"{prefix}_native.csv",rows)
    results={}
    comparisons={}
    for h,methods in by_h.items():
        output={}
        for (tag,channel),r in methods.items():
            if channel=="random":
                continue
            group=list(r.values())
            label=f"{tag}/{channel}"
            x=dict(itt=subset_rows(group,lambda r:True,B),executable=subset_rows(group,lambda r:r["executable"],B))
            if phase=="holdout":
                x["active_moving_neighbor"]=subset_rows(group,lambda r:r["active_moving_neighbor"],B)
                x["strata"]={s:subset_rows(group,lambda r:r["stratum"]==s,B) for s in plan["cohort"]["strata"]}
            output[label]=x
        allids=[r["state_id"] for r in valid]
        rv={}
        for field in FIELDS:
            rv[field]={c:estimate(mean_random(methods,allids,field,c),B=B) for c in ("base","minus")}
        output["8-dir Random"]={"itt":{"native":rv,"coverage":{
            "scenes":len(allids),"directions_per_scene":8,"zero_gradient":sum(r["zero_gradient"] for k,p in methods.items() if k[1]=="random" for r in p.values()),
            "clipped_direction_rows":sum(r["clipped"] for k,p in methods.items() if k[1]=="random" for r in p.values()),
            "executable_direction_rows":sum(r["executable"] for k,p in methods.items() if k[1]=="random" for r in p.values())
        }}}
        results[h]=output
        if h==3:
            comparisons=main_contrasts(methods,valid,B)
    extra={}
    if phase=="dev80":
        for h,methods in by_h.items():
            d1=methods["D-C","cost"]
            d2=methods["D-C window mean","cost"]
            p1=np.load(DATA/phase/f"h{h}.npz")
            labels=list(zip(p1["names"],p1["channels"],strict=True))
            a=p1["directions"][labels.index(("D-C","cost"))]
            b=p1["directions"][labels.index(("D-C window mean","cost"))]
            ab=np.linalg.norm(a.reshape(len(a),-1),axis=-1)*np.linalg.norm(b.reshape(len(b),-1),axis=-1)
            active=([r["active_start"] for r in plan["anchors"]])
            keep=(ab>1e-20)&active
            ids=list(d1)
            extra[h]=dict(directions_cosine=quant((a*b).sum((1,2))[keep]/ab[keep]),
                          window_mean_minus_start_cost=paired(methods,("D-C window mean","cost"),("D-C","cost"),ids,B),
                          paired_full_guide_cos_delta=estimate([d2[i]["full_cos_cost"]-d1[i]["full_cos_cost"] for i in ids
                                if d2[i]["full_cos_cost"] is not None and d1[i]["full_cos_cost"] is not None],B=B))
    info=dict(phase=phase,cohort=plan["cohort"],actual_active_scenes=len(valid),planned_scenes=len(plan["anchors"]),
              grouping="unique scenario_id, shared seeds and per-side perturbation radii; all active anchors ITT",
              bootstrap=B,bootstrap_null=cfg["bootstrap_null"],
              signed_fields="Reward candidate-baseline; Cost baseline-candidate, both positive improvement.",
              checks=checks,methods=results,comparisons_h3=comparisons,
              dev_D_C_window_mean_vs_start=extra,historical_fixed_two_head=plan["historical_fixed_two_head"])
    save(RESULTS/f"{prefix}_summary.json",info)
    print(f"{phase} paired result summarized: {len(valid)} active scenes, {len(rows)} rows.",flush=True)
    if phase=="dev80":
        freeze(cfg,info)
    else:
        decide(cfg,info)


def freeze(cfg,dev):
    from scipy.stats import norm
    combos=dev["comparisons_h3"]
    power={}
    for name,field,md in (("D-C vs B","full_native_ddr",cfg["delta_R"]),("D-R vs B","full_native_cost",cfg["delta_C"]),
                            ("D-RC vs D-R","full_native_ddr",cfg["delta_R"]),("D-RC vs D-C","full_native_cost",cfg["delta_C"])):
        p=combos[name]["all"][field]
        sd=p["sd"]
        need=math.ceil(((norm.ppf(.975)+norm.ppf(.8))*sd/md)**2)
        power[name]=dict(metric=field,development_pairs=p["n"],development_paired_sd=sd,margin=md,
                          approx_required_independent_scenarios_for_80pct_power_at_zero_change=need)
    superiority={}
    for ch,field,md,paired in (("D-C","full_native_cost",cfg["delta_C"],"C-C"),
                              ("D-R","full_native_ddr",cfg["delta_R"],"C-R")):
        for side in ("random","B",paired):
            key=f"{ch} vs {side}"
            effect=combos[key]["all"][field]
            z=(norm.ppf(1-cfg["alpha"]/3)+norm.ppf(.8))*effect["sd"]/md
            superiority[key]=dict(metric=field,development_pairs=effect["n"],development_paired_sd=effect["sd"],
                meaningful_effect=md,approx_needed_for_80pct_power_at_Holm_first_threshold=max(1,math.ceil(z*z)))
    from setup4 import digest
    base=OUT/"configs/design.json"
    f=cfg|dict(frozen_before_holdout=True,design_sha256=digest(base),dev_paired_power=power,
        dev_superiority_power=superiority,final_horizon=3,main_models=list(MAIN),baseline=["implicit_full","B_phys","8-dir Random"],
        decision_rules={"A":"Holm C superior to Random, B and C-C; DDR NI vs B; engineering stable",
                        "B":"Holm R superior to Random, B and C-R; Event Cost NI vs B; engineering stable",
                        "C":"A and B PASS, NI vs D-R and D-C, and nonzero batch-active Psi gradient"})
    dest=OUT/"configs/frozen_step4_gates.json"
    if dest.exists():
        assert read(dest)==f
    else:
        save(dest,f)
    print("Frozen H=3, delta_R=.015, delta_C=.025 before accessing confirmation scenarios.",flush=True)


def decide(cfg,confirmation):
    f=read(OUT/"configs/frozen_step4_gates.json")
    assert cfg["delta_R"]==f["delta_R"] and cfg["delta_C"]==f["delta_C"]
    original=read(RESULTS/"step4_1_diagnostics.json")
    sg=original["offline"]["gradient_stability"]["groups"]
    all_good=original["status"]=="PASS"
    p=confirmation["comparisons_h3"]
    states={}
    for gate,test,field,other,margin,ref in (("A","D-C","full_native_cost","full_native_ddr",f["delta_R"],"C-C"),
                                               ("B","D-R","full_native_ddr","full_native_cost",f["delta_C"],"C-R")):
        comps={x:p[f"{test} vs {x}"]["all"][field] for x in ("random","B",ref)}
        ni=p[f"{test} vs B"]["all"][other]
        stable=all_good and sg[test]["nonfinite"]==0 and sg[test]["gradient_l2"]["p99"]<=f["engineering_stability_ceiling_l2"]
        checks=dict(superiority_Holm_all=all(v["p_holm"]<f["alpha"] and v["mean"]>0 for v in comps.values()),
                    noninferiority_lower_bound=ni["ci95"][0]>-margin,engineering=stable)
        states[gate]=dict(status="PASS" if all(checks.values()) else "FAIL",checks=checks,primary=comps,
                            noninferiority=ni,margin=margin)
    rni=p["D-RC vs D-R"]["all"]["full_native_ddr"]
    cni=p["D-RC vs D-C"]["all"]["full_native_cost"]
    ok=dict(A_and_B=all(x["status"]=="PASS" for x in states.values()),
            reward_NI=rni["ci95"][0]>-f["delta_R"],cost_NI=cni["ci95"][0]>-f["delta_C"],
            active_psi_and_nonzero_cost_gradient=(sg["D-RC"]["frac_psi_active"]>0 and
                (sg["D-RC"]["psi_gradient_when_active"]["p50"] or 0)>1e-10))
    states["C"]=dict(status="PASS" if all(ok.values()) else "FAIL",checks=ok,reward_NI=rni,cost_NI=cni,
                    frac_psi_active=sg["D-RC"]["frac_psi_active"],cost_gradient=sg["D-RC"]["psi_gradient_when_active"])
    save(RESULTS/"step4_4_decision.json",dict(gates=states,summary="All intervals are scene-level paired (20,000 bootstrap draws).",
         delta_R=f["delta_R"],delta_C=f["delta_C"],independent_scenes=confirmation["actual_active_scenes"],rl_updates=0))
    print(f"Step 4.4 {dict((k,v['status']) for k,v in states.items())}.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("dev80","holdout"))
    a=p.parse_args()
    try:
        import scipy
    except ModuleNotFoundError:
        import sys
        sys.path.append("/home/liangshuang/.local/lib/python3.10/site-packages")
    analyze(a.phase)
