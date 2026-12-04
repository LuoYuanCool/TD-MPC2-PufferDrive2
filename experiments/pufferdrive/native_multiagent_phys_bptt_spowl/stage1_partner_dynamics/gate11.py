"""Four mandatory audits preceding offline optimization."""
from collections import Counter
from hashlib import sha256
from itertools import product
import re
import time
import numpy as np
import torch
from stage1_paths import OUT,PHYS,STAGE0,SPOWL,DATA,DRIVE,CHECKPOINT,RESULTS,read,read_rows,save,write_rows,open_snapshot,phys_params
from association import associations,matcher,probe,steps,MATCH
from graybox import classic,body_history,history_next,zero_classic,assemble,global_body,rotated


def sets():
    train,hold=(read_rows(STAGE0/"data"/f"replay_{s}_episodes.csv") for s in ("train","holdout"))
    probes=read(STAGE0/"data/probe_manifest.json")["scenes"]
    cal=set(MATCH["calibration_scenarios"])
    ev=set(MATCH["holdout_scenarios"])
    fixed=read(SPOWL/"evaluations/full_spowl/step-10000000.json")["scenarios"]
    def key(row):
        return row["scenario_id"]
    def matrix(t,h):
        groups={"Replay train":t,"Replay holdout":h,"Probe calibration":[p for p in probes if key(p) in cal],
                "Probe holdout":[p for p in probes if key(p) in ev],"Fixed validation":fixed}
        u={a:set(map(key,b)) for a,b in groups.items()}
        return dict(sizes={a:dict(scenarios=len(u[a]),episodes=len(b)) for a,b in groups.items()},
                    matrix={a:{b:len(x&y) for b,y in u.items()} for a,x in u.items()},
                    overlapping_ids={f"{a} / {b}":sorted(u[a]&u[b]) for i,a in enumerate(u) for b in list(u)[i+1:]})
    original=matrix(train,hold)
    assert [v["scenarios"] for v in original["sizes"].values()]==[815,204,60,36,256]
    protected={key(x) for x in fixed}|ev|cal
    assert not cal&ev and not (cal|ev)&{key(x) for x in fixed}
    new_train=[x for x in train if key(x) not in protected]
    banned=protected|{key(x) for x in new_train}
    new_hold=[x for x in hold if key(x) not in banned]
    clean=matrix(new_train,new_hold)
    assert all(not x for x in clean["overlapping_ids"].values())
    write_rows(DATA/"train_episodes.csv",new_train)
    write_rows(DATA/"holdout_episodes.csv",new_hold)
    def windows(rows):
        ns=[int(x["end_exclusive"])-int(x["kept_start"]) for x in rows]
        return {str(h):dict(episodes=sum(n>h for n in ns),anchors=sum(max(0,n-h) for n in ns)) for h in (1,3,5)}
    return dict(original=original,after=clean,anchors={"train":windows(new_train),"holdout":windows(new_hold)},
                removed_train_episodes=len(train)-len(new_train),removed_holdout_episodes=len(hold)-len(new_hold))


def threshold_rows(ids):
    data=probe.probe_data()
    next(data)
    for row,d in data:
        if row["scenario_id"] not in ids:
            continue
        par=probe.partner(d["obs"])
        valid=probe.valid_steps(d)
        for t in np.flatnonzero(valid):
            hist={}
            if t and valid[t-1]:
                em=matcher.ego_truth(d["world"][t-1,0],d["world"][t,0])
                for j,k in associations(par[t-1],par[t],em)[0].items():
                    hist[k]=np.linalg.norm(steps(par[t-1,j],par[t,k],em)[1][:2])
            cur,nxt=probe.worlds(d,t),probe.worlds(d,t+1)
            for identity,slot in probe.seen(d,t).items():
                a,b=cur[identity],nxt.get(identity)
                if b is not None and b[4] and b[7]==-1:
                    yield (probe.group(a),bool(np.linalg.norm(a[9:11]-b[9:11])>.01),
                           hist.get(slot,0.),slot in hist,abs(par[t,slot,6])*100<1e-4)


def measure(rows,tau):
    cnt=Counter()
    for cls,moving,disp,has,zero in rows:
        flag=zero and has and disp>tau
        cnt["count"]+=1
        cnt["on"]+=flag
        cnt[f"{cls}_n"]+=1
        cnt[f"{cls}_on"]+=flag
        if cls=="expert_static" and moving:
            cnt["mover"]+=1
            cnt["tp"]+=flag
    return dict(counts=cnt,f1=2*cnt["tp"]/(cnt["mover"]+cnt["on"]),
                moving_replay_recall=probe.rate(cnt["tp"],cnt["mover"]),
                overall_activation=probe.rate(cnt["on"],cnt["count"]),
                false_activation={k:probe.rate(cnt[f"{k}_on"],cnt[f"{k}_n"])
                                  for k in ("vehicle","pedestrian","cyclist","static")})


def scan():
    rows=list(threshold_rows(set(MATCH["calibration_scenarios"])))
    cal={str(t):measure(rows,t) for t in (.02,.03,.05,.08)}
    tau=float(max(cal,key=lambda t:(cal[t]["f1"],float(t))))
    save(OUT/"configs/frozen_tau.json",dict(tau_move=tau,selection=read(OUT/"configs/protocol.json")["tau_selection"]))
    test=measure(threshold_rows(set(MATCH["holdout_scenarios"])),tau)
    return dict(tau_move=tau,calibration_scan=cal,once_frozen_probe_holdout=test)


@torch.no_grad()
def check_zero(phys,batches):
    maxima={}
    models=(phys,phys.__class__(phys.ddr,phys.params,radius=phys.radius,goal_speed=phys.goal_speed).to("cuda",torch.float64))
    def update(label,obs,act,previous,h):
        for m in models:
            x,a,p=(x.to(m.corners.dtype) for x in (obs,act,previous))
            ref,vref,_=m.step(x,a)
            post,new_v,_=zero_classic(m,x,a)
            e0,p0,r0=m.split(ref)
            e1,p1,r1=m.split(post)
            c0=m.costs(x,ref,a,p,h,vref,with_comfort=True)
            c1=m.costs(x,post,a,p,h,new_v,with_comfort=True)
            parts=dict(ego=(e0,e1),partner_pos=(p0[...,:2],p1[...,:2]),partner_yaw_unit=(p0[...,4:6],p1[...,4:6]),
                       partner_speed=(p0[...,6],p1[...,6]),road_position=(r0[...,:2],r1[...,:2]),
                       reward=(c0[0],c1[0]),georisk=(c0[1],c1[1]),comfort=(c0[2],c1[2]))
            row=maxima.setdefault(label,{}).setdefault(str(m.corners.dtype),{"rows":0,"error":{}})
            row["rows"]+=len(x)
            for k,(a,b) in parts.items():
                d=float((a-b).abs().max())
                assert np.isfinite(d)
                row["error"][k]=max(row["error"].get(k,0),d)
    for i in range(32):
        obs,act,*_=batches.sample()
        act=act.flatten(0,1)
        prev=torch.cat((torch.zeros_like(act[:256]),act[:-256]))
        update("Stage0-Replay",obs[:-1].flatten(0,1),act,prev,torch.arange(len(act),device=act.device)>=256)
    with np.load(PHYS/"results/calibration_states.npz") as f:
        x,a,p,h=(torch.as_tensor(f[k],device="cuda") for k in ("pre","action","previous","history"))
    for i in range(0,len(x),256):
        update("original-calibration",x[i:i+256],a[i:i+256],p[i:i+256],h[i:i+256])
    assert all(d["rows"]==total for key,total in (("Stage0-Replay",24576),("original-calibration",3547)) for d in maxima[key].values())
    good=all(x<1e-6 for rows in maxima.values() for row in rows.values() for x in row["error"].values())
    return dict(status="PASS" if good else "FAIL",threshold=1e-6,datasets=maxima)


def check_nonzero(phys):
    from math import cos,sin,tan,tanh
    def reference(x,y,psi,v,length,a,s):
        v=np.clip(v+4*a*.1,-100,100)
        beta=tanh(.5*tan(s))
        return x+.1*v*cos(psi+beta),y+.1*v*sin(psi+beta),psi+.1*v*cos(beta)*tan(s)/length,v
    cases=list(product((0.,.7,-.7),(0.,.6,-.6),(.7,-.7),(.6,-.6),(-3.,0.,8.)))
    errors={}
    history={}
    for dtype,limit in ((torch.float32,1e-5),(torch.float64,1e-12)):
        def ten(x):
            return torch.tensor(x,device="cuda",dtype=dtype)
        vals=[]
        for acc,steer,ea,es,v0 in cases:
            theta=.7
            p=np.array([.28,-.1,.2,.17,cos(theta),sin(theta),v0/100.])
            x=ten(np.zeros((1,1121)))
            x[0,:5]=ten([.1,.15,.07,.13,.16])
            x[0,8:15]=ten(p)
            par=x[:,8:225].reshape(1,31,7)
            body,yaw,v=classic(par[...,6],par[...,3]*30.,ten([acc,steer]).expand(1,31,2))
            new=assemble(phys,x,ten([[ea,es]]),body,yaw,v)[0][0,8:15].cpu().numpy()
            ex,ey,eh,_=reference(0,0,0,7,4.8,ea,es)
            nx,ny,nh,nv=reference(14,-5,theta,v0,5.1,acc,steer)
            c,s=cos(eh),sin(eh)
            expect=np.array([((nx-ex)*c+(ny-ey)*s)*.02,((ny-ey)*c-(nx-ex)*s)*.02,cos(nh-eh),sin(nh-eh),nv/100])
            vals.append(np.abs(new[[0,1,4,5,6]]-expect).tolist()+[abs(np.linalg.norm(new[4:6])-1)])
        fields=("x_norm","y_norm","cos","sin","velocity_norm","heading_unit")
        a=np.max(vals,axis=0)
        errors[str(dtype)]=dict(cases=len(cases),maximum=float(a.max()),threshold=limit,components=dict(zip(fields,map(float,a))))
        pos,md,eyaw=ten([4.,1.]),ten([.62,-.16]),ten(-.31)
        current=ten([0.,0.,.15,.14,cos(.52),sin(.52),.026])
        current[:2]=pos*.02
        eh=[]
        for dp,psi in (([.81,.19],.23),([-.3,.6],-.45),([.4,0.],0.)):
            dp,psi=ten(dp),ten(psi)
            nxt=current.clone()
            nxt[:2]=rotated(pos+global_body(dp,current[4:6])-md,eyaw)*.02
            nxt[4:6]=rotated(current[4:6],eyaw-psi)
            nxt[6]=.028
            eh.append(float((body_history(current,nxt,md,eyaw)-history_next(dp,psi,nxt[6],current[6])).abs().max()))
        history[str(dtype)]=max(eh)
    passed=max(history.values())<1e-6 and all(x["maximum"]<x["threshold"] for x in errors.values())
    return dict(status="PASS" if passed else "FAIL",nonzero=errors,history_synthetic_max=history,history_threshold=1e-6)


def main():
    start=time.perf_counter()
    report={}
    try:
        report["isolation"]=sets()
        print("Scenario split checked and repaired before tau selection",flush=True)
        digest=sha256()
        with CHECKPOINT.open("rb") as f:
            for block in iter(lambda:f.read(1<<23),b""):
                digest.update(block)
        golden=read(STAGE0/"results/stage0_replay_sequence_audit.json")
        assert digest.hexdigest()==golden["sha256"]
        report["source"]=dict(checkpoint=str(CHECKPOINT),sha256=digest.hexdigest(),matched_stage0=True,
                              speed_constant=re.search(r"#define MAX_SPEED (100\.0f)",DRIVE.read_text())[1],dt=.1)
        saved=open_snapshot()
        io,params=phys_params()
        from spowl_agent import configuration,CostReplay,initialize
        from offline_common import restore_rng
        from replay_mix import UpdateBatches
        initialize()
        cfg,_=configuration()
        replay=CostReplay(cfg)
        replay.restore(saved)
        restore_rng(saved["rng"])
        batches=UpdateBatches(replay.sample_updates(32),replay)
        wm=io.physical(params,"cuda")
        report["zero_classic"]=check_zero(wm,batches)
        assert report["zero_classic"]["status"]=="PASS","FP32/FP64 zero-control gate failed"
        print("Classic zero gate passed on all 28,123 samples",flush=True)
        report["control_and_history"]=check_nonzero(wm)
        assert report["control_and_history"]["status"]=="PASS","Nonzero or history rotation gate failed"
        report["threshold"]=scan()
        report["status"]="PASS"
        print(f'Gate 1.1 PASS, tau_move={report["threshold"]["tau_move"]}',flush=True)
    except Exception as e:
        report["status"]="FAIL"
        report["error"]=f"{type(e).__name__}: {e}"
        raise
    finally:
        save(RESULTS/"gate1_1_audit.json",report|dict(elapsed_seconds=time.perf_counter()-start))


if __name__=="__main__":
    main()
