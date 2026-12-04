"""Paired interventions in native C using the original closed-loop tail."""
from collections import defaultdict
import argparse
import time
import numpy as np
import torch
from setup4 import OUT,RESULTS,DATA,read,save,agent_and_partner
from native4_helpers import (file_at,make_env,env_prefix,rng_copy,run_branch,Tap,anchors_by_offset,anchor_input)

FIELDS=("full_native_ddr","full_native_cost","native_ddr","native_cost")
SOURCE_FIELDS=("reward","cost","prefix_reward","prefix_cost")


def outcome(rows):
    return np.asarray([[r[k] for k in SOURCE_FIELDS] for r in rows])


def angles(directions,true,thr):
    route=directions.reshape(len(directions),-1)
    real=true.reshape(len(true),-1)
    x=np.linalg.norm(route,axis=-1)
    y=np.linalg.norm(real,axis=-1)
    valid=(x>thr)&(y>thr)
    return [float(v) if ok else None for v,ok in zip((route*real).sum(-1)/np.maximum(x*y,1e-30),valid,strict=True)]


def compute(agent,env,raw,snapshots,metadata,scheduling,h,design,need_reference):
    lanes=list(snapshots)
    common=env.rng.bit_generator.state
    libc=rng_copy()
    input_data=anchor_input(raw,metadata,h)
    prior=np.zeros((env.size,2),np.float32)
    history=np.zeros(env.size,bool)
    prior[lanes]=input_data["prior"]
    history[lanes]=input_data["ego_has"]
    positions=np.array([r["state_id"] for r in metadata])
    base=np.array(scheduling["base"][positions],copy=True)
    np.testing.assert_array_equal(base,input_data["base"])
    cache={}
    calls=0
    def execute(a,proxy=False):
        nonlocal calls
        key=(a.tobytes(),proxy)
        if key in cache:
            return cache[key]
        env.dense.record=False
        if proxy:
            tapped=Tap(env,h=h,physical=agent.physical,prior=prior,prior_has=history,gamma=agent.discount)
            rows,signature=run_branch(agent,tapped,snapshots,libc,common,h,a)
            optics=tapped.smooth[lanes].copy()
        else:
            rows,signature=run_branch(agent,env,snapshots,libc,common,h,a)
            optics=None
        calls+=1
        out=outcome(rows),optics,signature,rows
        cache[key]=out
        return out
    control,_,fingerprint,native0=execute(base)
    proj_ref=None
    if need_reference:
        proj_ref=np.zeros((4,len(lanes),h,2),np.float64)
        eps=design["coordinate_native_fd_eps"]
        for t in range(h):
            for q in range(2):
                plus,minus=base.copy(),base.copy()
                plus[:,t,q]=np.clip(base[:,t,q]+eps,-1.,1.)
                minus[:,t,q]=np.clip(base[:,t,q]-eps,-1.,1.)
                y,localp,*_=execute(plus,True)
                ym,localm,*_=execute(minus,True)
                den=(plus[:,t,q]-minus[:,t,q])[:,None]
                proj_ref[:,:,t,q]=np.column_stack(((y-ym)[:,:2]/den,(localp-localm)/den)).T
        proj_ref[[1,3]]*=-1 # signed lower-cost improvement
    rows=[]
    for m,(method,ch) in enumerate(zip(scheduling["names"],scheduling["channels"],strict=True)):
        okay=scheduling["executable"][m,positions]
        plus,minus=scheduling["action"][:,m][:,positions]
        p,_,_,pos=execute(plus)
        q,_,_,neg=execute(minus)
        p=np.where(okay[:,None],p,control)
        q=np.where(okay[:,None],q,control)
        a=scheduling["directions"][m,positions]
        cos=([[None]*len(a) for _ in range(4)] if proj_ref is None
             else [angles(a,v,design["near_zero_gradient"]) for v in proj_ref])
        if proj_ref is None:
            refs=np.zeros((4,len(a)))
        else:
            refs=np.linalg.norm(proj_ref.reshape(4,len(a),-1),axis=-1)
        for i,r in enumerate(metadata):
            row=dict(scenario_id=r["scenario_id"],target_track_id=r["target_track_id"],
                     stratum=r["stratum"],tick=r["tick"],horizon=h,state_id=r["state_id"],
                     active_moving_neighbor=r["active_moving_neighbor"],method=str(method),channel=str(ch),
                     executable=bool(okay[i]),zero_gradient=not bool(scheduling["nonzero"][m,positions[i]]),
                     box_blocked=bool(scheduling["box_blocked"][m,positions[i]]),
                     clipped=bool(scheduling["clipped"][m,positions[i]]),
                     gradient_norm=float(scheduling["norm"][m,positions[i]]),
                     realized_plus_l2=float(scheduling["plus_radius"][m,positions[i]]),
                     realized_minus_l2=float(scheduling["minus_radius"][m,positions[i]]),
                     full_cos_reward=cos[0][i],full_cos_cost=cos[1][i],local_cos_reward=cos[2][i],local_cos_cost=cos[3][i],
                     full_ref_norm_reward=float(refs[0,i]) if need_reference else None,
                     full_ref_norm_cost=float(refs[1,i]) if need_reference else None,
                     local_ref_norm_reward=float(refs[2,i]) if need_reference else None,
                     local_ref_norm_cost=float(refs[3,i]) if need_reference else None,
                     native_reached_goal=bool(native0[i]["success"]),
                     plus_reached_goal=bool((pos if okay[i] else native0)[i]["success"]),
                     minus_reached_goal=bool((neg if okay[i] else native0)[i]["success"]))
            for j,k in enumerate(FIELDS):
                row.update({f"base_{k}":float(control[i,j]),f"plus_{k}":float(p[i,j]),f"minus_{k}":float(q[i,j])})
            rows.append(row)
    env.dense.record=False
    duplicate,check=run_branch(agent,env,snapshots,libc,common,h,base)
    assert check==fingerprint and np.array_equal(outcome(duplicate),control)
    return rows,dict(scenes=len(lanes),branch_runs=calls+1,repeated_native_checksum_match=True,
                     local_coordinate_fd_run=need_reference,full_coordinate_fd_run=need_reference)


def main(phase,worker,count):
    d=read(OUT/"configs/design.json")
    plan=read(DATA/phase/"plan.json")
    if phase=="holdout":
        f=read(OUT/"configs/frozen_step4_gates.json")
        assert f["frozen_before_holdout"] and f["delta_R"]==d["delta_R"] and f["delta_C"]==d["delta_C"]
    agent,net,_,_=agent_and_partner()
    # Exact deterministic native PPO replay precision, shared by all methods.
    torch.set_float32_matmul_precision("high")
    agent.model.eval().requires_grad_(False)
    groups=list(anchors_by_offset([r for r in plan["anchors"] if r["active_start"]]).items())
    programmed={}
    for h in plan["horizons"]:
        with np.load(DATA/phase/f"h{h}.npz") as f:
            programmed[h]=dict(f)
    network=None
    folder=RESULTS/(phase+"_shards")
    folder.mkdir(exist_ok=True)
    start=time.perf_counter()
    for j,(offset,selected) in enumerate(groups):
        if j%count!=worker:
            continue
        if all((folder/f"{offset:03}-h{h}.json").exists() for h in programmed):
            continue
        with np.load(file_at(offset)) as f:
            raw=dict(f)
        env=make_env(agent,raw,network)
        try:
            network=env.network
            snapshots,e1,e2=env_prefix(env,raw,selected)
            by_lane={r["lane"]:r for r in selected}
            selected=[by_lane[k] for k in snapshots]
            for h,schedule in programmed.items():
                dest=folder/f"{offset:03}-h{h}.json"
                if dest.exists():
                    continue
                t=time.perf_counter()
                rows,check=compute(agent,env,raw,snapshots,selected,schedule,h,d,phase=="dev80")
                save(dest,dict(rows=rows,check=check|dict(prefix_observation_max_abs=e1,prefix_reward_max_abs=e2,
                           runtime=time.perf_counter()-t,offset=offset,horizon=h,worker=worker)))
                print(f"{phase} native offset {offset:03} H={h}, {len(selected)} verified anchor states, "
                      f"{check['branch_runs']} closed loops, {time.perf_counter()-start:.1f}s elapsed",flush=True)
        finally:
            env.close()


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("dev80","holdout"))
    ap.add_argument("--worker",type=int,required=True)
    ap.add_argument("--workers",type=int,required=True)
    o=ap.parse_args()
    main(o.phase,o.worker,o.workers)
