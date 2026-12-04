"""Scene-level ITT contrasts, signed tests, and fixed-denominator bootstrap intervals."""
from collections import defaultdict
from functools import lru_cache
import argparse
import numpy as np
from protocol import CACHE, COHORT, DESIGN, FAIR, METHODS, RADII, RES, SEED, TARGETS, csv_write, read, save

NBOOT=DESIGN["bootstrap_draws"]
N=len(COHORT)
OPEN_METRICS=("full_native_ddr","full_native_cost","native_ddr","native_cost")
CLOSED_METRICS=("ddr","cost_to_go","episode_cost","safe_success","success","collision","offroad","discounted_ddr")
CLOSED_SIGN=np.array([1,-1,-1,100,100,-100,-100,1])
RANDOM="Random"
LABELS=(*METHODS,RANDOM)
AM,AD,BM,BD=METHODS
CONTRASTS={
    "B_minus_Random":{BM:1,RANDOM:-1},
    "A_minus_Random":{AM:1,RANDOM:-1},
    "Bd_minus_Random":{BD:1,RANDOM:-1},
    "Ad_minus_Random":{AD:1,RANDOM:-1},
    "B_minus_A":{BM:1,AM:-1},
    "Bd_minus_Ad":{BD:1,AD:-1},
    "B_minus_Bd":{BM:1,BD:-1},
    "A_minus_Ad":{AM:1,AD:-1},
    "interaction":{BM:1,BD:-1,AM:-1,AD:1},
}
W=np.array([[weights.get(k,0) for weights in CONTRASTS.values()] for k in LABELS])
STRATA=("normal","pre_collision","near_lead","near_edge","pre_offroad","other_outside_goal")
SCOPES={"all":np.ones(N,bool),"moving":np.array([x["active_moving_neighbor"] for x in COHORT])}
SCOPES.update({s:np.array([r["stratum"]==s for r in COHORT]) for s in STRATA})
assert sum(mask.sum() for key,mask in SCOPES.items() if key in STRATA)==N

def quant(v):
    a=np.asarray([x for x in v if x is not None],dtype=float)
    assert np.isfinite(a).all()
    if not len(a):return {"n":0,**{k:None for k in ("mean","p5","p50","p95")}}
    p5,p50,p95=np.percentile(a,(5,50,95))
    return dict(n=len(a),mean=float(a.mean()),p5=float(p5),p50=float(p50),p95=float(p95))

@lru_cache(maxsize=16)
def sample_weights(n):
    rng=np.random.default_rng(SEED+494*n)
    counts=rng.multinomial(n,np.full(n,1/n),NBOOT).astype(np.float64)/n
    if n<=15:
        signs=((np.arange(1<<n)[:,None] >> np.arange(n))&1)*2-1
    else:
        signs=rng.integers(0,2,(NBOOT,n),dtype=np.int8)*2-1
    return counts,signs.astype(np.float64)/n

def infer(columns):
    """Each row is a paired scene. Use the same resampling for all columns."""
    x=np.asarray(columns,dtype=np.float64)
    if x.ndim==1:x=x[:,None]
    n=x.shape[0]
    if n==0:
        return [dict(n=0,mean=None,lo=None,hi=None,sd=None,p_one=None,p_two=None,p_boot_one=None,p_boot_two=None) for _ in range(x.shape[1])]
    assert np.isfinite(x).all()
    bs,sign=sample_weights(n)
    avg=x.mean(0)
    draws=bs@x
    ci=np.quantile(draws,[.025,.975],axis=0)
    permutation=sign@x
    tolerance=1e-13*np.abs(x).mean(0)
    add=int(n>15)
    def p(tail):return (tail.sum(0)+add)/(len(sign)+add)
    one=p(permutation>=avg-tolerance)
    two=p(abs(permutation)>=abs(avg)-tolerance)
    centered=draws-avg
    bo=(1+(centered>=avg-tolerance).sum(0))/(1+len(draws))
    bt=(1+(abs(centered)>=abs(avg)-tolerance).sum(0))/(1+len(draws))
    sd=x.std(0,ddof=1) if n>1 else np.zeros(x.shape[1])
    return [dict(n=n,mean=float(m),lo=float(a),hi=float(b),sd=float(s) if n>1 else None,p_one=float(p1),p_two=float(p2),p_boot_one=float(pb1),p_boot_two=float(pb2))
            for m,a,b,s,p1,p2,pb1,pb2 in zip(avg,*ci,sd,one,two,bo,bt,strict=True)]

def holm(rows):
    for key in ("p_one","p_two","p_boot_one","p_boot_two"):
        present=[i for i,r in enumerate(rows) if r[key] is not None]
        ix=sorted(present,key=lambda i:rows[i][key])
        last=0.
        for rank,i in enumerate(ix):
            last=max(last,min(1.,(len(rows)-rank)*rows[i][key]))
            rows[i][key+"_holm"]=last
        for i,r in enumerate(rows):
            if i not in present:r[key+"_holm"]=None
    return rows

def family(y,tag,metrics,scope_name,mask,valid=None):
    # y: scenes x five methods x metrics, positive means scene improvement.
    if valid is None:
        x=np.einsum("nmk,mc->nkc",y[mask],W)
        flat=infer(x.reshape(mask.sum(),len(metrics)*len(CONTRASTS)))
        blocks=[flat[i*len(CONTRASTS):(i+1)*len(CONTRASTS)] for i in range(len(metrics))]
    else:
        blocks=[[] for _ in metrics]
        for j in range(W.shape[1]):
            both=mask&np.all(valid[:,W[:,j]!=0],axis=1)
            x=np.einsum("nmk,m->nk",y[both],W[:,j])
            for i,r in enumerate(infer(x)):blocks[i].append(r)
    rows=[]
    for metric,results in zip(metrics,blocks,strict=True):
        for key,r in zip(CONTRASTS,holm(results),strict=True):
            rows.append(dict(**tag,scope=scope_name,metric=metric,contrast=key,**r))
    return rows

def load_native(phase):
    rows=[]; checks=[]
    for j in range(9):
        manifest=read(CACHE/f"native_{phase}_{j:02}.json")
        cohort=COHORT[16*j:16*j+16]
        assert manifest["scenario_ids"]==[r["scenario_id"] for r in cohort]
        part=[]
        for check in manifest["checks"]:
            shard=read(CACHE/f"native_{phase}_{j:02}_offset_{check['offset']:03}.json")
            assert check["repeated_baseline_exact"] and check["prefix_obs_max_abs"]<=1e-5
            if phase=="b":assert check["model_rng_restored_per_evaluation"]
            part+=shard["rows"];checks.append(check)
        assert len(part)==manifest["records"]
        for r in part:
            key=COHORT[r["state_id"]]
            assert (r["scenario_id"],r["target_track_id"])==(key["scenario_id"],key["target_track_id"])
        rows+=part
    return rows,checks

def grouped(rows,fields):
    g=defaultdict(list)
    for r in rows:g[tuple(r[f] for f in fields)].append(r)
    for block in g.values():
        block.sort(key=lambda r:r["state_id"])
        assert [r["state_id"] for r in block]==list(range(N))
    return g

def clipping(rows):
    geom=[k for k in rows[0] if k.startswith(("raw_","matched_"))]
    executable=[r for r in rows if r["executable"]]
    return dict(directions=len(rows),unique_scenes=len({r["state_id"] for r in rows}),zero_count=sum(r["zero_gradient"] for r in rows),
        executable_fraction=np.mean([r["executable"] for r in rows]),box_blocked=sum(not r["executable"] and not r["zero_gradient"] for r in rows),
        clipped_among_executable=float(np.mean([r["clipped"] for r in executable])) if executable else None,
        clip_either=np.mean([r["clipped"] for r in rows]),clip_plus=np.mean([r["clipped_plus"] for r in rows]),
        clip_minus=np.mean([r["clipped_minus"] for r in rows]),**{k:quant([r[k] for r in rows]) for k in geom})

def open_analysis():
    raw,checks=load_native("a")
    for r in raw:
        for metric,sign in zip(OPEN_METRICS,(1,-1,1,-1),strict=True):
            for label,col in (("one","base"),("central","minus")):
                r[f"{label}_{metric}"]=sign*(r["plus_"+metric]-r[col+"_"+metric])
                if not r["executable"]:assert r[f"{label}_{metric}"]==0.
    raw.sort(key=lambda r:(r["state_id"],r["target"],r["delta"],r["method"]))
    g=grouped(raw,("target","delta","method"))
    assert len(g)==len(TARGETS)*len(RADII)*12
    csv_write(RES/"step4_5a_openloop_native.csv",raw)
    clips=[]; effects=[]; contrasts=[]
    directions=[*METHODS,*[f"random_{i}" for i in range(1,9)]]
    for target in TARGETS:
        for delta in RADII:
            tag=dict(target=target,delta=delta)
            rr=[g[target,delta,m] for m in directions]
            for m,rows in zip([*directions,RANDOM],[*rr,sum(rr[4:],[])],strict=True):
                clips.append(dict(**tag,method=m,**clipping(rows)))
            clean=np.array([[not r["clipped"] for r in rows] for rows in rr]).T
            feasible=np.array([[r["executable"] for r in rows] for rows in rr]).T
            complete=np.column_stack((clean[:,:4],clean[:,4:].all(1)))
            moving=clean&feasible
            actual=np.column_stack((moving[:,:4],moving[:,4:].all(1)))
            for estimator in ("one","central"):
                vals=np.asarray([[[r[estimator+"_"+k] for k in OPEN_METRICS] for r in rows] for rows in rr]).transpose(1,0,2)
                y=np.concatenate((vals[:,:4],vals[:,4:].mean(1,keepdims=True)),axis=1)
                ttag=dict(**tag,estimator=estimator)
                for m,name in enumerate(LABELS):
                    for scope,mask in (("all",SCOPES["all"]),("unclipped",complete[:,m]),("unclipped_executable",actual[:,m])):
                        for metric,r in zip(OPEN_METRICS,infer(y[mask,m]),strict=True):
                            effects.append(dict(**ttag,scope=scope,method=name,metric=metric,**r))
                for scope,mask in SCOPES.items():
                    contrasts+=family(y,ttag,OPEN_METRICS,scope,mask)
                contrasts+=family(y,ttag,OPEN_METRICS,"unclipped",SCOPES["all"],complete)
    save(RES/"step4_5a_openloop_summary.json",dict(scenes=N,records=len(raw),scope_counts={k:int(v.sum()) for k,v in SCOPES.items()},
         random_unit="scene mean of 8 directions",estimators={"one":"signed plus minus baseline","central":"signed plus minus minus side; no division by two"},
         unclipped_rule="no raw clip on either side; zero gradients retained. For contrasts require all participating methods; Random requires all 8 directions. Additional per-method unclipped_executable rows describe the movable subset.",
         direction_geometry="raw: clip projection before common-radius scaling; matched: native executed displacement after per-sign equalization. Cosines with zero displacement undefined.",
         sign="positive means more DDR or lower cost",contrasts_definition=CONTRASTS,design=DESIGN,clipping=clips,
         joint_components=read(CACHE/"open_components.json"),method_improvement=effects,contrasts=contrasts,
         restore_checks=dict(parts=len(checks),identical_repeat=len(checks),max_obs=max(c["prefix_obs_max_abs"] for c in checks),
            max_reward=max(c["prefix_reward_max_abs"] for c in checks),native_calls=sum(c["branches"] for c in checks),
            zero_mixed_batch_outcome_discrepancies=sum(c["zero_mixed_batch_outcome_discrepancies"] for c in checks))))
    print("4.5A",len(raw),"real intervention rows;",len(contrasts),"paired statistics records",flush=True)

def closed_analysis():
    raw,checks=load_native("b")
    groups=grouped(raw,("direction","step_family","step_target"))
    assert len(groups)==65 and len(raw)==65*N
    baseline=groups["original","none",0.]
    y0=np.array([[r[k] for k in CLOSED_METRICS] for r in baseline])
    for r in raw:
        r["applies_to"]="all" if "/" not in r["direction"] else r["direction"].split("/")[1]
        for k,s in zip(CLOSED_METRICS,CLOSED_SIGN,strict=True):
            r["improvement_"+k]=float(s*(r[k]-baseline[r["state_id"]][k]))
    raw.sort(key=lambda r:(r["state_id"],r["direction"],r["step_family"],r["step_target"]))
    csv_write(RES/"step4_5b_virtual_update.csv",raw)
    effects=[];fairness=[];contrasts=[];absolute=[]
    for (direction,mode,step),rr in groups.items():
        tag=dict(direction=direction,step_family=mode,step_target=step)
        s=sum(r["steps"] for r in rr)
        fairness.append(dict(**tag,**{k:rr[0][k] for k in ("alpha","relative_change","replay_kl","replay_action_rms")},
            eval_first_kl=float(np.mean([r["first_observation_kl"] for r in rr])),
            eval_first_action_rms=float(np.sqrt(np.mean([r["first_observation_action_msd"] for r in rr]))),
            saturation_long=sum(r["saturation_long_count"] for r in rr)/s,
            saturation_steer=sum(r["saturation_steer_count"] for r in rr)/s,
            saturation_overall=sum(r["saturation_steer_count"]+r["saturation_long_count"] for r in rr)/(s*2),target_steps=s))
        vals=np.asarray([[r[k] for k in CLOSED_METRICS] for r in rr])
        absolute.append(dict(**tag,n=N,**{k:float(v) for k,v in zip(CLOSED_METRICS,vals.mean(0),strict=True)}))
        if direction!="original":
            for metric,r in zip(CLOSED_METRICS,infer((vals-y0)*CLOSED_SIGN),strict=True):
                effects.append(dict(**tag,metric=metric,**r))
    for target in TARGETS:
        for mode,step in FAIR:
            names=[*(m+"/"+target for m in METHODS),*[f"random_{i}" for i in range(1,5)]]
            full=np.array([[[r[k] for k in CLOSED_METRICS] for r in groups[name,mode,step]] for name in names])
            ys=(full-y0)*CLOSED_SIGN
            ys=np.concatenate((ys[:4],ys[4:].mean(0,keepdims=True))).transpose(1,0,2)
            tag=dict(target=target,step_family=mode,step_target=step)
            for metric,r in zip(CLOSED_METRICS,infer(ys[:,4]),strict=True):
                effects.append(dict(direction="Random/"+target,step_family=mode,step_target=step,metric=metric,**r))
            contrasts+=family(ys,tag,CLOSED_METRICS,"all",SCOPES["all"])
    save(RES/"step4_5b_summary.json",dict(scenes=N,configurations=64,raw_rows=len(raw),absolute=absolute,
       sign="positive improvement; binary differences in percentage points; lower cost/collision/offroad is positive",
       closed_ddr="undiscounted complete episode DDR; discounted DDR also included, cost-to-go at gamma_C=0.997",
       fairness=fairness,versus_original=effects,contrasts=contrasts,contrasts_definition=CONTRASTS,
       random_controls="Four fixed directions shared by three objectives. Every random candidate and its per-scene returns are explicitly available in the CSV.",
       source_checks=dict(count=len(checks),unchanged_actor_hashes=sorted({c["original_actor_sha"] for c in checks}),
                         total_branches=sum(c["branches"] for c in checks),repeated_baseline_matches=len(checks)),
       design=DESIGN))
    print("4.5B",len(raw),"closed-loop episode rows;",len(contrasts),"paired factorial statistics records",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=["a","b"]);phase=parser.parse_args().phase
    (open_analysis if phase=="a" else closed_analysis)()

