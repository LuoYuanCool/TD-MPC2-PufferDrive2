"""Vehicle-level closed-loop comparisons, paired on native scenario and track IDs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"analysis"
CV5=ROOT.parent/"C_v5"
CV4=ROOT.parent/"C_v4"
PROTOCOL=json.loads((ROOT/"configs/analysis_protocol.json").read_text())
ROUTES=("Global","Deadline")
FLEETS=("C_v4",*ROUTES,"2B-PPO")
SCOPES=("all_agents","target_all","target_outside")
MODES=("target_default","target_efficiency","target_conservative","target_reward_mppi","target_safe_mppi")
STEPS=(50000,100000,150000,200000)
DISTANCES={"<25":(0,25),"25–50":(25,50),"50–100":(50,100),"100–150":(100,150),
           "150–200":(150,200),"≥200":(200,np.inf),"<50":(0,50),"≥100":(100,np.inf),
           "<100":(0,100),"all":(0,np.inf)}
KEY=["scenario_id","track_id"]
SEED=PROTOCOL["seed"]
DRAWS=PROTOCOL["bootstrap_replicates"]


def dump(file,content):
    tmp=file.with_suffix(".partial")
    tmp.write_text(json.dumps(content,ensure_ascii=False,indent=2,allow_nan=False,
                            default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+"\n")
    tmp.replace(file)


def paths(model,step,mode,cohort):
    native=model in ROUTES
    if model=="2B-PPO": mode="all_ppo"
    if cohort=="fixed":
        parent=(ROOT/model/"evaluations" if native else
                (CV5/"baseline/evaluations" if step==200000 else CV4/"evaluations"))
    else:
        parent=(ROOT if native or cohort=="fresh" else CV5)/cohort/(model if native else "C_v4")
    return parent/str(step)/f"{mode}_all_vehicles.csv",parent/str(step)/f"{mode}.json"


def read(model,step=200000,mode="default_actor",cohort="fixed"):
    csv,meta=paths(model,step,mode,cohort)
    info=json.loads(meta.read_text())
    if (info["evaluation_seed"]!=20261119 or info["step"]!=step or
        info["mode"]!=("all_ppo" if model=="2B-PPO" else mode)):
        raise ValueError(f"Wrong evaluation: {meta}")
    d=pd.read_csv(csv,dtype={"scenario_id":str},float_precision="round_trip").set_index(KEY,verify_integrity=True).sort_index()
    if not d.index.is_unique or len(d)!=info["all_agents"]["n_vehicles"] or d.index.get_level_values(0).nunique()!=256:
        raise ValueError(f"Incomplete first lives: {csv}")
    if not (d.safe_success.eq(d.success&~d.collision&~d.offroad).all()
            and d.dnf.eq(~d.success&~d.collision&~d.offroad).all()
            and d.timeout.eq(~d.success).all()):
        raise ValueError(f"First-life outcome mismatch: {csv}")
    if cohort=="fixed":
        if (len(d),d.is_target.sum(),(d.is_target&~d.starts_inside_goal_radius).sum())!=(1802,256,224):
            raise ValueError(f"Fixed set differs: {csv}")
        init=pd.read_csv(CV5/"analysis/lifecycle/reset_fixed.csv",dtype={"scenario_id":str}).set_index(KEY,verify_integrity=True)
        if not d.index.equals(init.sort_index().index):
            raise ValueError(f"Wrong reset vehicles: {csv}")
        speeds=np.hypot(init.reset_vx_mps,init.reset_vy_mps).reindex(d.index)
        if "v0" in d:
            np.testing.assert_allclose(d.v0,speeds,atol=2e-5,rtol=1e-6)
        else:
            d["v0"]=speeds
    if "average_speed_legacy" not in d: d["average_speed_legacy"]=d.average_speed
    if model in ROUTES:
        if info.get("route",model)!=model or not np.isclose(info["reward_discount"],.95):
            raise ValueError(f"Route/discount mismatch: {meta}")
        np.testing.assert_allclose(d.ddr_v4_return, d["ddr_v4_"+model.lower()+"_return"],atol=1e-5)
    return d,info


def paired_inputs(a,b,background=False):
    if not a.index.equals(b.index):
        raise ValueError(f"Unpaired vehicle identities: {a.index.symmetric_difference(b.index).tolist()}")
    fields=["map_id","entity_index","is_target","starts_inside_goal_radius"]
    if not a[fields].equals(b[fields]):raise ValueError("Initial identity differs")
    np.testing.assert_allclose(a.start_goal_distance,b.start_goal_distance,rtol=0,atol=1e-5)
    if background:
        fields=["w_progress","w_risk","w_comfort"]
        np.testing.assert_allclose(a.loc[~a.is_target,fields],b.loc[~b.is_target,fields],rtol=0,atol=1e-6)


def scoped(d,scope):
    if scope=="all_agents": return d
    if scope=="target_all": return d[d.is_target]
    if scope=="target_outside": return d[d.is_target&~d.starts_inside_goal_radius]
    raise ValueError(scope)


def dist(d,band):
    a,b=DISTANCES[band]
    return d[(d.start_goal_distance>=a)&(d.start_goal_distance<b)]


def stats(d):
    def div(n,den): return float(n/den) if den else None
    o=dict(n=len(d),scenes=d.index.get_level_values(0).nunique())
    for k in ("safe_success","success","collision","offroad","timeout","dnf","entered_3m","long_stationary","timeout_2_3m"):
        o["n_"+k]=int(d[k].sum())
        o[k+"_rate"]=div(o["n_"+k],len(d))
    o["distance_km"]=float(d.distance_m.sum()/1000.)
    for k in ("collision","offroad"):
        o[k+"_events"]=int(d[k+"_events"].sum())
        o[k+"_frames"]=int(d[k+"_frames"].sum())
        o[k+"_per_km"]=div(o[k+"_events"],o["distance_km"])
        o[k+"_duration_frames"]=div(o[k+"_frames"],o[k+"_events"])
    frames=int(d.episode_length.sum())
    o.update(near_completion=div((d.entered_3m&d.success).sum(),d.entered_3m.sum()),
             frames=frames,ttc_risk=div(d.risk_sum.sum(),frames),ttc_under_1s=div(d.ttc_under_1s_frames.sum(),frames),
             comfort=div(d.comfort_sum.sum(),frames),stationary_frame_rate=div(d.stationary_frames.sum(),frames))
    for key in ("average_speed","average_speed_legacy","v0","distance_m","route_completion","end_goal_distance",
                "episode_length","episode_cost","native_return","ddr_v4_return","ddr_v3_return","component_speed"):
        o[key]=float(d[key].mean()) if key in d and d[key].notna().any() else None
    return o


def cross(a,b,field):
    x,y=a[field],b[field]
    return dict(both=int((x&y).sum()),rescue=int((x&~y).sum()),lost=int((~x&y).sum()),
                neither=int((~x&~y).sum()),net=int(x.sum()-y.sum()))


def pair(a,b,*,historical=False):
    """Vehicle-weighted ratios in each resample of whole scenarios. No candidate or frame resampling."""
    if not a.index.equals(b.index) or not len(a):raise ValueError("Empty or unpaired")
    keys=["safe_success","success","collision","offroad","timeout","dnf","route_completion",
          "average_speed_legacy","episode_cost","native_return","collision_events","offroad_events","distance_m"]
    if not historical:keys+=["average_speed"]
    scen,groups=np.unique(a.index.get_level_values(0).to_numpy(),return_inverse=True)
    v=np.zeros((len(scen),len(keys)+1))
    arr=a[keys].to_numpy(dtype=float)-b[keys].to_numpy(dtype=float)
    np.add.at(v[:,:-1],groups,arr)
    np.add.at(v[:,-1],groups,1.)
    rates=["safe_success","success","collision","offroad","timeout","dnf","route_completion"]
    v[:,:len(rates)]*=100.
    events=["collision_events","offroad_events","distance_m"]
    totals=np.zeros((len(scen),6))
    np.add.at(totals,groups,np.column_stack((a[events].to_numpy(float),b[events].to_numpy(float))))
    v=np.column_stack((v,totals))
    n=len(scen)
    rng=np.random.default_rng(SEED)
    draw=np.empty((DRAWS+1,v.shape[1]))
    draw[0]=v.sum(0)
    for i in range(1,DRAWS+1,512):
        w=rng.multinomial(n,np.full(n,1./n),size=min(512,DRAWS-i+1))
        draw[i:i+len(w)] = w @ v
    def ci(x):
        values=x[1:][np.isfinite(x[1:])]
        return dict(delta=float(x[0]),ci95=np.quantile(values,[.025,.975]).tolist(),valid_draws=len(values))
    metrics={k:ci(draw[:,i]/draw[:,len(keys)]) for i,k in enumerate(keys) if k not in events}
    c=draw[:,-6:]
    with np.errstate(invalid="ignore",divide="ignore"):
        for i,k in enumerate(("collision_per_km","offroad_per_km")):
            metrics[k]=ci(1000*(c[:,i]/c[:,2]-c[:,i+3]/c[:,5]))
    metrics["safe_net_at_fixed_n"]=ci(draw[:,0]*len(a)/(100*draw[:,len(keys)]))
    return dict(n=len(a),scenes=n,metrics=metrics,safe=cross(a,b,"safe_success"),arrival=cross(a,b,"success"))


def rescore(d,model,step):
    rows=[]
    for band in ("all","<50","50–100","≥100"):
        part=dist(d,band)
        for outcome,mask in (("arrival",part.success),("timeout",part.timeout),("clean_arrival",part.safe_success),
                             ("clean_timeout",part.dnf),("incident_timeout",part.timeout&~part.dnf)):
            sel=part[mask]
            for scheme in ("ddr_v3","ddr_v4_global","ddr_v4_deadline"):
                rows.append(dict(model=model,step=step,band=band,outcome=outcome,scheme=scheme,n=len(sel),
                                 episode_return=sel[scheme+"_return"].mean(),discounted=sel[scheme+"_discounted"].mean()))
    return rows


def n_success_diff_by_distance(a,b,name):
    rows=[]
    for band in DISTANCES:
        x,y=dist(a,band),dist(b,band)
        if not x.index.equals(y.index):raise ValueError("Distance grouping differs")
        row=dict(comparison=name,band=band,n=len(x),safe_a=int(x.safe_success.sum()),safe_b=int(y.safe_success.sum()),
                 **cross(x,y,"safe_success"))
        if len(x):
            metrics=pair(x,y,historical=True)["metrics"]
            r=metrics["safe_success"]
            row.update(pp=r["delta"],low=r["ci95"][0],high=r["ci95"][1])
            for field in ("success","collision","offroad","timeout","collision_per_km","offroad_per_km"):
                item=metrics[field]
                row.update({field+"_delta":item["delta"], field+"_low":item["ci95"][0], field+"_high":item["ci95"][1]})
        rows.append(row)
    return rows


def pareto(records, columns):
    x=np.array([[r[col]*sign for col,sign in columns.items()] for r in records])
    for i,r in enumerate(records):
        dominated=(np.all(x>=x[i],axis=1)&np.any(x>x[i],axis=1))
        r["dominated_by"]=",".join(records[j]["label"] for j in np.where(dominated)[0])
        r["pareto"]=not dominated.any()
    return records


def gather():
    entries=[]; all_data={}; distance=[]; planning=[]; reward=[]; fleet=[]; matched=[]
    comparisons={"description":"candidate minus baseline; rates and route_completion in percentage points. Whole WOMD scenarios paired, vehicle weighted, percentile CI.",
                 "draws":DRAWS,"seed":SEED,"fixed":{},"planning":{},"generalization":{}}
    def plug(model,step,mode,cohort):
        d,meta=read(model,step,mode,cohort)
        if cohort=="fixed" and mode=="default_actor":
            paired_inputs(d,all_data.get(("C_v4",200000),d))
            all_data[model,step]=d
            tag=model if model=="2B-PPO" else f"{model}@{step//1000}K"
            if model in ROUTES:reward.extend(rescore(d,model,step))
            for band in DISTANCES:
                distance.append(dict(label=tag,model=model,step=step,band=band,**stats(dist(d,band))))
        for scope in SCOPES:
            row=dict(model=model,step=None if model=="2B-PPO" else step,
                     mode="all_ppo" if model=="2B-PPO" else mode,cohort=cohort,scope=scope,**stats(scoped(d,scope)))
            if scope=="target_outside" and mode in MODES:
                row.update(meta.get("target_outside_planning") or {})
                planning.append(row)
            entries.append(row)
        return d
    for model in FLEETS:
        for step in ((200000,50000,100000) if model=="C_v4" else ((200000,) if model=="2B-PPO" else STEPS)):
            d=plug(model,step,"default_actor","fixed")
            tag=model if model=="2B-PPO" else f"{model}@{step//1000}K"
            fleet.append(dict(label=tag,model=model,step=step if model!="2B-PPO" else None,**stats(d)))
    pareto(fleet,dict(safe_success_rate=1,collision_rate=-1,offroad_rate=-1))
    candidates=[r for r in fleet if r["model"] in ROUTES]
    def order(r):
        return (-r["n_safe_success"],r["n_collision"],r["n_offroad"],
                r["collision_per_km"]+r["offroad_per_km"],r["step"])
    winner=min(candidates,key=order)
    dump(OUT/"selection.json",dict(protocol=PROTOCOL["selection"],best=winner,
         tied=[r["label"] for r in candidates if order(r)==order(winner)],fixed_all=fleet))
    pd.DataFrame(fleet).to_csv(OUT/"fixed_actor.csv",index=False)
    dd=pd.DataFrame(distance)
    dd["agent_steps_ppo"]=pd.array([2000158720 if r=="2B-PPO" else None for r in dd.model],dtype="Int64")
    dd.assign(step=dd.step.where(dd.model.ne("2B-PPO")).astype("Int64")).to_csv(OUT/"distance_strata.csv",index=False)
    trace=pd.read_csv(ROOT/"matched_cv4/C_v4/200000/default_actor_all_vehicles.csv",
                      dtype={"scenario_id":str},float_precision="round_trip").set_index(KEY,verify_integrity=True).sort_index()
    paired_inputs(trace,all_data["C_v4",200000])
    reward.extend(rescore(trace,"C_v4_replay",200000))
    pd.DataFrame(reward).to_csv(OUT/"trajectory_rescoring.csv",index=False)
    # Secondary within-route comparisons. Keep separate from the five main pairs.
    within=[]
    for model in ROUTES:
        a,b=all_data[model,200000],all_data[model,100000]
        paired_inputs(a,b)
        within.extend(n_success_diff_by_distance(a,b,model))
    pd.DataFrame(within).to_csv(OUT/"within_route_200k_minus_100k.csv",index=False)
    switches=[]
    for first,second in (("Global","C_v4"),("Deadline","C_v4"),("Deadline","Global"),("Global","2B-PPO"),("Deadline","2B-PPO")):
        name=f"{first} - {second}"
        a,b=all_data[first,200000],all_data[second,200000]
        paired_inputs(a,b)
        comparisons["fixed"][name]=pair(a,b,historical=second not in ROUTES)
        matched+=n_success_diff_by_distance(a,b,name)
        switch=pd.DataFrame(dict(comparison=name,start_goal_distance=a.start_goal_distance,
                   candidate_safe=a.safe_success,baseline_safe=b.safe_success,
                   candidate_reached=a.success,baseline_reached=b.success,
                   change=np.select([a.safe_success&b.safe_success,a.safe_success, b.safe_success],
                                    ["both","rescued","lost"],default="neither")),index=a.index)
        switches.append(switch.reset_index())
    pd.concat(switches).to_csv(OUT/"vehicle_switches.csv",index=False)
    pd.DataFrame(matched).to_csv(OUT/"paired_by_distance.csv",index=False)
    for route in ("C_v4",*ROUTES):
        for mode in MODES:
            if route=="C_v4" and mode in MODES[1:3]: continue
            raw=plug(route,200000,mode,"fixed")
            if mode=="target_default":reference=raw
            paired_inputs(raw,reference,background=True)
            t=pair(scoped(raw,"target_outside"),scoped(reference,"target_outside"),historical=route=="C_v4")
            comparisons["planning"][route+"/"+mode]=t
            planning[-1].update(**t["safe"],net_ci_low=t["metrics"]["safe_net_at_fixed_n"]["ci95"][0],
                                net_ci_high=t["metrics"]["safe_net_at_fixed_n"]["ci95"][1],
                                diff_pp=t["metrics"]["safe_success"]["delta"],
                                pp_ci_low=t["metrics"]["safe_success"]["ci95"][0],pp_ci_high=t["metrics"]["safe_success"]["ci95"][1])
    pd.DataFrame(planning).to_csv(OUT/"planning_target_outside.csv",index=False)
    for cohort in ("independent","fresh"):
        if cohort=="fresh" and not json.loads((ROOT/"configs/fresh_validation.json").read_text())["available"]:continue
        other={name:plug(name,200000,"default_actor",cohort) for name in FLEETS}
        if cohort=="independent" and len(other["C_v4"])!=1691:raise ValueError("Unexpected C_v5 replication set size")
        for name in FLEETS:
            paired_inputs(other[name],other["C_v4"])
        comparisons["generalization"][cohort]={}
        for left,right in (("Global","C_v4"),("Deadline","C_v4"),("Deadline","Global"),("Global","2B-PPO"),("Deadline","2B-PPO")):
            comparisons["generalization"][cohort][left+" - "+right]=pair(other[left],other[right],historical=right not in ROUTES)
    dump(OUT/"paired_200k.json",comparisons)
    df=pd.DataFrame(entries)
    df.to_csv(OUT/"all_metrics.csv",index=False)
    df.loc[df.cohort.eq("fixed")&df["mode"].eq("default_actor")].sort_values(["model","step","scope"]).to_csv(ROOT/"learning_curve.csv",index=False)
    return df,pd.DataFrame(fleet),dd,pd.DataFrame(planning),pd.DataFrame(matched),comparisons,winner
