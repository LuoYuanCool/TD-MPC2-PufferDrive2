"""Scenario-disjoint calibration and frozen evaluation of neighbor association."""
from collections import defaultdict
from dataclasses import asdict,dataclass
import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
from common_audit import DATA, RESULTS, SEED, dump
from probe_data import partner, probe_data, quant, rate, valid_steps

METRICS={"precision":("correct","accepted"),"recall":("correct","persistent"),
         "coverage":("accepted","persistent"),"false_match_rate":("false","accepted"),
         "ambiguous_rejection_rate":("ambiguous","candidates")}
LENGTH_SCALES=np.array([15.,30.])


@dataclass(frozen=True)
class Params:
    heading_weight: float
    speed_weight: float
    position_gate_m: float
    dummy_cost: float
    row_margin: float
    global_margin: float


def rotate(x, yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return x @ np.array([[c,s],[-s,c]])


def pair_features(a,b,ego_motion,dimensions):
    old=np.flatnonzero(a[:,3]>1e-6)
    new=np.flatnonzero(b[:,3]>1e-6)
    a,b=a[old].astype(np.float64),b[new].astype(np.float64)
    shift,yaw=ego_motion
    old_xy=a[:,:2]*50.+a[:,6,None]*10.*a[:,4:6]
    new_xy=rotate(b[:,:2]*50.,yaw)+shift
    new_heading=rotate(b[:,4:6],yaw)
    pos=np.linalg.norm(old_xy[:,None]-new_xy[None],axis=-1)
    heading=np.linalg.norm(a[:,None,4:6]-new_heading[None],axis=-1)
    speed=np.abs(a[:,None,6]-b[None,:,6])*100.
    allowed=(np.abs(a[:,None,2:4]-b[None,:,2:4])*LENGTH_SCALES<=dimensions).all(axis=-1)
    return old,new,pos,heading,speed,allowed


def match(frame,params,details=False):
    old,new,pos,heading,speed,allowed=frame
    accept,ambiguous,dummies={},{},set()
    n,m=len(old),len(new)
    if not n:return accept,ambiguous,dummies,[]
    real=np.where(allowed&(pos<=params.position_gate_m),
                  pos+params.heading_weight*heading+params.speed_weight*speed,np.inf)
    matrix=np.full((n,m+n),np.inf)
    matrix[:,:m]=real
    matrix[np.arange(n),m+np.arange(n)]=params.dummy_cost
    i,j=linear_sum_assignment(matrix)
    base=matrix[i,j].sum()
    residuals=[]
    for row,col in zip(i,j,strict=True):
        slot=int(old[row])
        if col>=m:
            dummies.add(slot)
            continue
        chosen=matrix[row,col]
        alt=min(real[row,:col].min(initial=np.inf),real[row,col+1:].min(initial=np.inf))
        row_gap=alt-chosen
        matrix[row,col]=np.inf
        ii,jj=linear_sum_assignment(matrix)
        global_gap=max(0.,matrix[ii,jj].sum()-base)
        matrix[row,col]=chosen
        target=int(new[col])
        if row_gap<params.row_margin or global_gap<params.global_margin:
            ambiguous[slot]=(target,row_gap,global_gap)
        else:
            accept[slot]=target
            if details:
                residuals.append((pos[row,col],speed[row,col],heading[row,col]))
    return accept,ambiguous,dummies,residuals


def check_solver():
    def frame(dist):
        pos=np.array(dist).reshape(1,-1)
        return np.array([0]),np.arange(pos.shape[1]),pos,np.zeros_like(pos),np.zeros_like(pos),np.ones_like(pos,dtype=bool)
    p=Params(.25,.06,3.,2.7,.015,.015)
    assert match(frame([4.]),p)[2]=={0}
    assert match(frame([.2]),p)[0]=={0:0}
    _,competing,_,_=match(frame([.2,.205]),Params(.25,.06,3.,2.7,.015,0.))
    assert 0 in competing and competing[0][1]<p.row_margin
    _,unstable,_,_=match(frame([2.695]),p)
    assert 0 in unstable and np.isinf(unstable[0][1]) and unstable[0][2]<p.global_margin
    return dict(own_dummy=True,stable_real_edge=True,row_competition=True,leave_edge_global_gap=True)


def ego_truth(a,b):
    return rotate(b[9:11]-a[9:11],-a[11]),float(b[11]-a[11])


def ego_replay(a,cmd):
    speed=np.clip(float(a[2])*100+.4*float(cmd[0]),-100.,100.)
    tangent=np.tan(float(cmd[1]))
    beta=np.tanh(.5*tangent)
    yaw=.1*speed*np.cos(beta)*tangent/max(float(a[4])*30.,1e-4)
    return .1*speed*np.array([np.cos(beta),np.sin(beta)]),yaw


def native_frame(d,dt):
    po=partner(d["obs"])
    return [None if not yes else pair_features(po[t],po[t+1],ego_truth(d["world"][t,0],d["world"][t+1,0]),dt)
            for t,yes in enumerate(valid_steps(d))]


def dimension_gate(cal):
    dims,diffs=[],[]
    for _,d in cal:
        p=partner(d["obs"])
        for t in np.flatnonzero(valid_steps(d)):
            after={i:j for j,i in enumerate(d["slot"][t+1]) if i>=0}
            for j,i in enumerate(d["slot"][t]):
                if i not in after:continue
                x=p[t,j,2:4].astype(np.float64)*LENGTH_SCALES
                y=p[t+1,after[i],2:4].astype(np.float64)*LENGTH_SCALES
                dims.append(x)
                diffs.append(np.abs(x-y))
    assert dims
    dims,diffs=np.asarray(dims),np.asarray(diffs)
    # Cover calibration differences plus a small float32 arithmetic allowance.
    gate=diffs.max(0)+8*np.finfo(np.float32).eps*dims.max(0)
    return gate,{"calibration_true_pairs":len(dims),"gate_m":gate.tolist(),
                 "width_delta_m":quant(diffs[:,0]),"length_delta_m":quant(diffs[:,1]),
                 "calibration_max_dims_m":dims.max(0).tolist()}


def measure(matched,slots,H,scene,details=False):
    counts=defaultdict(int)
    examples=[]
    for t in range(len(matched)-H+1):
        if any(v is None for v in matched[t:t+H]):
            continue
        counts["windows"]+=1
        if slots is not None:
            truth=set(int(u) for u in slots[t] if u>=0)
            for j in range(1,H+1):
                truth.intersection_update(slots[t+j])
            old=np.flatnonzero(slots[t]>=0)
        else:
            truth=set()
            old=np.array(sorted(set(matched[t][0])|set(matched[t][1])|matched[t][2]))
        counts["candidates"]+=len(old)
        counts["persistent"]+=len(truth)
        for origin in old:
            oid=int(slots[t,origin]) if slots is not None else None
            cursor=origin
            exact=True
            reason=None
            at=[]
            for offset,(assigned,ambiguous,dummy,_) in enumerate(matched[t:t+H]):
                if cursor in ambiguous:
                    reason="ambiguous"
                    break
                if cursor not in assigned:
                    assert cursor in dummy
                    reason="dummy"
                    break
                cursor=assigned[cursor]
                if slots is not None:
                    i=int(slots[t+offset+1,cursor])
                    at.append(i)
                    exact &= i==oid
            if reason:
                counts[reason]+=1
                if oid in truth:
                    counts[f"persistent_rejected_{reason}"]+=1
            else:
                counts["accepted"]+=1
                if slots is not None:
                    if exact:
                        assert oid in truth
                        counts["correct"]+=1
                    else:
                        counts["false"]+=1
            if details and len(examples)<5 and (reason is None and not exact or reason and oid in truth):
                examples.append(dict(scenario_id=scene,t=t,H=H,old_slot=int(origin),truth_id=oid,
                                     observed_chain=at,reason=reason or "wrong_identity"))
    return counts,examples


def get_metrics(counts,boot=True):
    names=set(k for a in counts for k in a)
    sums={k:sum(a.get(k,0) for a in counts) for k in names}
    if boot:
        rng=np.random.default_rng(SEED+91)
        picks=rng.integers(len(counts),size=(20_000,len(counts)))
    out={}
    for label,(n,d) in METRICS.items():
        out[label]=rate(sums.get(n,0),sums.get(d,0))
        if boot:
            u=np.array([r.get(n,0) for r in counts])[picks].sum(1)
            v=np.array([r.get(d,0) for r in counts])[picks].sum(1)
            out[label]["ci95"]=np.percentile(u[v>0]/v[v>0],[2.5,97.5]).tolist() if (v>0).any() else None
    return dict(counts=sums,metrics=out)


def calibrate(cal,frame_sets):
    ans=[]
    grid=itertools.product(((0.25,0.06),(1.5,0.16),(3.,0.32)),((.75,.70),(1.5,1.35),(3.,2.7)),(.015,.07))
    for (hw,sw),(pos,dummy),margin in grid:
        p=Params(hw,sw,pos,dummy,margin,margin)
        rows=[measure([None if f is None else match(f,p) for f in fs],d["slot"],1,row["scenario_id"])[0]
              for (row,d),fs in zip(cal,frame_sets,strict=True)]
        m=get_metrics(rows,boot=False)
        r=m["metrics"]["recall"]["rate"]
        f=m["metrics"]["false_match_rate"]["rate"]
        ans.append((p,m,(f<.001,r,-f)))
    best=max(ans,key=lambda row:row[-1])
    history=[dict(params=asdict(p),**m) for p,m,_ in ans]
    return best[0],history


def summarize_residuals(values):
    a=np.asarray(values,dtype=np.float64)
    return {label:quant(a[:,i] if a.size else []) for i,label in
            enumerate(("position_m","speed_mps","heading_unit_vector_difference"))}


def replay_summary(params,dimensions):
    with np.load(DATA/"replay_matching.npz") as f:
        observations,actions,episodes,anchors,scenes=(f[k] for k in ("obs","action","episode","anchors","scenario"))
    _,unique=np.unique(np.stack((episodes,anchors),-1),axis=0,return_index=True)
    assert len(unique)>=5000
    totals=defaultdict(lambda:defaultdict(int))
    residuals=[]
    for i in sorted(unique):
        obs,cmd=observations[i],actions[i]
        pe=partner(obs)
        matches=[match(pair_features(pe[t],pe[t+1],ego_replay(obs[t],cmd[t]),dimensions),params,True)
                 for t in range(5)]
        for m in matches:
            residuals.extend(m[-1])
        for H in (1,3,5):
            # Use the same unique H=5 sampled starts for each H.
            r,_=measure(matches[:H],None,H,str(scenes[i]))
            for k,v in r.items():
                totals[H][k]+=v
    return dict(windows=len(unique),before_duplicate_removal=len(observations),
                unique_scenarios=int(len(set(scenes[unique]))),
                alignment="Replay lacks true ego world pose and entity IDs. Exact Classic ego motion estimated from current ego speed, length and recorded action. Frozen association is unchanged.",
                residuals=summarize_residuals(residuals),
                horizons={k:dict(counts=totals[k],
                                 coverage_observable=rate(totals[k]["accepted"],totals[k]["candidates"]),
                                 dummy_rate=rate(totals[k]["dummy"],totals[k]["candidates"]),
                                 ambiguous_rate=rate(totals[k]["ambiguous"],totals[k]["candidates"]))
                          for k in (1,3,5)})


def main():
    data=probe_data()
    next(data)
    synthetic=check_solver()
    scenarios=sorted(data,key=lambda x:x[0]["scenario_id"])
    idx=np.random.default_rng(SEED+27).permutation(len(scenarios))
    cal=[scenarios[j] for j in idx[:60]]
    test=[scenarios[j] for j in idx[60:]]
    cal_ids=[r["scenario_id"] for r,_ in cal]
    test_ids=[r["scenario_id"] for r,_ in test]
    assert len(set(cal_ids)&set(test_ids))==0
    gates,dim=dimension_gate(cal)
    params,curve=calibrate(cal,[native_frame(d,gates) for _,d in cal])
    print(f"Frozen matcher from 60 calibration scenarios: {params}, dims {gates}.",flush=True)
    test_matched=[]
    residuals=[]
    for _,d in test:
        frames=native_frame(d,gates)
        ms=[None if f is None else match(f,params,True) for f in frames]
        test_matched.append(ms)
        for r in ms:
            if r is not None:residuals.extend(r[-1])
    holdout={}
    for H in (1,3,5):
        per=[measure(ms,d["slot"],H,r["scenario_id"],True)
             for (r,d),ms in zip(test,test_matched,strict=True)]
        m=get_metrics([r[0] for r in per])
        metric=m["metrics"]
        okay=metric["false_match_rate"]["rate"]<.001 and metric["recall"]["rate"]>=.98
        holdout[H]=dict(status="PASS" if okay else "FAIL",**m,
                        per_scene=[dict(scenario_id=scene,counters=r[0]) for scene,r in zip(test_ids,per,strict=True)],
                        errors=[e for _,examples in per for e in examples])
        print(f'Holdout H={H}: {holdout[H]["status"]} {m["counts"]}',flush=True)
    replay=replay_summary(params,gates)
    dump(RESULTS/"stage0_partner_matching.json",
         dict(status="PASS" if all(x["status"]=="PASS" for x in holdout.values()) else "FAIL",
              seed=SEED,calibration_scenarios=cal_ids,holdout_scenarios=test_ids,scenario_overlap=0,
              criteria=dict(false_match_rate_lt=.001,recall_ge=.98),synthetic=synthetic,
              features=dict(native_order=["relative_x/50","relative_y/50","width/15","length/30",
                                          "cos_relative_heading","sin_relative_heading","signed_speed/100"],
                            gate=dim,cost="position residual + heading_weight*unit-vector residual + speed_weight*speed residual"),
              calibration_grid=curve,frozen_parameters=asdict(params),bootstrap="20000 whole-scenario resamples",
              holdout=holdout,holdout_step_residuals=summarize_residuals(residuals),replay=replay))
    print(f'Frozen matcher checked on {replay["windows"]} unique Replay windows.',flush=True)


if __name__=="__main__":
    main()
