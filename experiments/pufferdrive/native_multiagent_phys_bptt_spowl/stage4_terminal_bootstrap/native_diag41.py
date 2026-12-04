"""Step 4.1 full native archive assertions and Critic continuation calibration."""
from collections import defaultdict
import time
import numpy as np
import torch
from setup4 import OUT,PHYS,ARCHIVES,RESULTS,HORIZONS,read,save,agent_and_partner
from objective4 import FrozenBellman
from native4_helpers import make_env,env_prefix,anchors_by_offset,run_branch,rng_copy,Tap,io
from scipy.stats import rankdata


def score(pred,truth):
    pred,truth=np.asarray(pred),np.asarray(truth)
    if len(pred)==0:
        return {"n":0,"mae":None,"rmse":None,"bias":None,"pearson":None,"spearman":None}
    d=pred-truth
    def corr(x,y):
        if len(x)<2 or np.std(x)==0 or np.std(y)==0:return None
        return float(np.corrcoef(x,y)[0,1])
    return dict(n=len(d),mae=float(abs(d).mean()),rmse=float(np.mean(d*d)**.5),
                bias=float(d.mean()),pearson=corr(pred,truth),spearman=corr(rankdata(pred),rankdata(truth)),
                mean_prediction=float(pred.mean()),mean_reference=float(truth.mean()))


def check_archive(data,env):
    env.dense.record=False
    rng_copy(data["rng_after"].tobytes())
    count=defaultdict(int)
    together=[]
    for tick in range(int(data["length"].max())):
        alive=tick<data["length"]
        assert np.array_equal(env.obs[alive],data["obs"][alive,tick])
        nxt,r,t,u=env.step(data["action"][:,tick],alive)
        ev=env.stats["event"]
        reached=env.stats["reached"].astype(bool)
        checks=(np.array_equal(t[alive],reached[alive]),np.array_equal(t[alive],data["term"][alive,tick]),
            np.array_equal(u[alive],data["trunc"][alive,tick]),np.array_equal(ev[alive],data["event"][alive,tick]),
            np.array_equal(r[alive],data["reward"][alive,tick]),
            np.array_equal(nxt[alive],data["obs"][alive,tick+1]),
            np.array_equal(env.stats["reward"][alive],data["native"][alive,tick]))
        assert all(checks), (tick,checks)
        assert np.all(~(t[alive]|u[alive])==(tick+1<data["length"][alive]))
        count["transitions"]+=int(alive.sum())
        count["terminated"]+=int(t[alive].sum())
        count["truncated"]+=int(u[alive].sum())
        count["collision_steps"]+=int((ev[alive]==1).sum())
        count["offroad_steps"]+=int((ev[alive]==2).sum())
        count["incident_without_goal"]+=int(((ev!=0)&~t&alive).sum())
        count["goal_and_incident_same_step"]+=int(((ev!=0)&t&alive).sum())
        count["term_trunc_same_step"]+=int((t&u&alive).sum())
        for lane in np.flatnonzero((ev!=0)&t&alive):
            together.append(dict(scenario_id=str(data["scenario_id"][lane]),tick=tick,event=int(ev[lane]),
                                 independently_observed_reached_goal=bool(reached[lane])))
    count["native_goal_mismatches"]=0
    count["archive_reward_observation_mismatches"]=0
    return dict(count),together


@torch.no_grad()
def continuation(data,env,agent,bellman,rows):
    snapshot,err0,err1=env_prefix(env,data,rows)
    lanes=list(snapshot)
    by_lane={r["lane"]:r for r in rows}
    rng=env.rng.bit_generator.state
    libc=rng_copy()
    out=[]
    for h in HORIZONS:
        seq=np.stack([data["action"][lane,by_lane[lane]["tick"]:by_lane[lane]["tick"]+h] for lane in lanes])
        tap=Tap(env,record=True)
        results,signature=run_branch(agent,tap,snapshot,libc,rng,h,seq)
        for i,lane in enumerate(lanes):
            meta=results[i]
            n=meta["executed_steps"]
            if n<=h:
                out.append(dict(scenario_id=by_lane[lane]["scenario_id"],state_id=by_lane[lane]["state_id"],
                    horizon=h,included=False,executed_steps=n,reason="episode ends on/before Critic H state"))
                continue
            # Returned next_obs is the outgoing observation, even if native
            # runtime has already reset its internal observation buffers.
            x=np.stack((tap.obs_history[h-1][lane],tap.obs_history[n-1][lane]))
            z=bellman.encode(torch.tensor(x,device="cuda"))
            a=bellman.actor(z)
            q,qc=(x.cpu().numpy() for x in bellman.heads(z,a))
            rv=np.array(tap.reward_history)[h:n,lane].astype(np.float64)
            cv=np.array(tap.event_history)[h:n,lane]!=0
            r=float(rv@(agent.discount**np.arange(n-h)))
            c=float(cv@(agent.cost_discount**np.arange(n-h)))
            end="terminated" if meta["success"] else "truncated"
            observed_steps=n-h
            row=dict(scenario_id=by_lane[lane]["scenario_id"],state_id=by_lane[lane]["state_id"],horizon=h,included=True,
                executed_steps=n,stratum=end,overlap_flags=bool(meta["success"] and meta["truncated"]),
                q_reward=float(q[0]),q_cost=float(qc[0]),native_reward=r,native_cost=c,tail_steps=observed_steps,
                timeout_bootstrap_reward=r+agent.discount**observed_steps*float(q[1]) if end=="truncated" else None,
                timeout_bootstrap_cost=c+agent.cost_discount**observed_steps*float(qc[1]) if end=="truncated" else None)
            out.append(row)
    return out


def main():
    assert read(RESULTS/"step4_0_stage1_reward_attribution.json")["status"]=="PASS"
    t=time.perf_counter()
    agent,net,_,_=agent_and_partner()
    torch.set_float32_matmul_precision("high")  # Historical native PPO replay precision.
    bellman=FrozenBellman(agent,net)
    anchors=anchors_by_offset(io.read_anchors())
    network=None
    total=defaultdict(int)
    collision_goal=[]
    cal=[]
    archive_rows=[]
    for path in ARCHIVES:
        offset=int(path.stem.rsplit("-",1)[1])
        with np.load(path) as f:
            data=dict(f)
        env=make_env(agent,data,network)
        try:
            network=env.network
            counts,ambiguous=check_archive(data,env)
            for k,v in counts.items():
                total[k]+=v
            collision_goal.extend(ambiguous)
        finally:
            env.close()
        if offset in anchors:
            env=make_env(agent,data,network)
            try:
                cal+=continuation(data,env,agent,bellman,anchors[offset])
            finally:
                env.close()
        archive_rows.append(dict(offset=offset,episodes=len(data["length"]),**counts))
        print(f"Verified and calibrated archive offset {offset:03}, elapsed {time.perf_counter()-t:.1f}s",flush=True)
    grouped={}
    for h in HORIZONS:
        for name in ("terminated","truncated"):
            r=[x for x in cal if x["horizon"]==h and x["included"] and x["stratum"]==name]
            for channel in ("reward","cost"):
                q=[x[f"q_{channel}"] for x in r]
                actual=[x[f"native_{channel}"] for x in r]
                field=dict(finite_return=score(q,actual),finite_actual_mean=float(np.mean(actual)) if r else None)
                if name=="truncated":
                    field["bootstrap_consistency"]=score(q,[x[f"timeout_bootstrap_{channel}"] for x in r])
                grouped[f"{h}/{name}/{channel}"]=field
    save(RESULTS/"step4_1_native_semantics.json",dict(status="PASS",archives=archive_rows,episodes=256,
        transitions=total,same_step_goal_and_incident=collision_goal,critic_calibration=grouped,calibration_rows=cal,
        note="Native terminal equals the separately observed goal. An incident alone never sets it; same-tick goal and incident are permitted. Strata give goal priority when both native done flags are set.",
        elapsed_seconds=time.perf_counter()-t))


if __name__=="__main__":
    main()
