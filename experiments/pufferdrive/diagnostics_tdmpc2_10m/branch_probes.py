"""Uniform hazard-state sampling and same-snapshot, common-random-number five-step forks."""
from collections import defaultdict
import json
import sys

from diagnostic_io import (ROOT, RAW, EXP, IDS, SEED, GROUP, array, atomic_json, atomic_csv,
                           make_agent, make_env, np, read_group, rng_copy, torch)
from common import math as tm
from event_windows import windows
sys.path.append(str(EXP/"native_multiagent_tdmpc2/diagnostics/low_speed_1m"))
from diag_env import DiagnoseBatch

NAMES = ("mppi", "actor", "brake", "ppo")
STRATA = ("collision","offroad")
SAMPLE_SEED = 20261119
H = 5
HEADS = (0,1)


def select_anchors():
    pools = {k:[] for k in STRATA}
    for offset in range(0,len(IDS),GROUP):
        d = read_group(offset)
        for lane,mid in enumerate(d["map_id"]):
            n = int(d["length"][lane])
            event = d["collision"][lane,:n].astype(np.int8) + 2*d["offroad"][lane,:n].astype(np.int8)
            hazard,_ = windows(event,d["goal"][lane,:n])
            # Official observation 2 is signed speed / 100 m/s under Classic dynamics.
            speed = d["obs"][lane,:n,2]*100.
            for tag in STRATA:
                for t in np.flatnonzero((hazard[tag]>0)&(speed>=0)):
                    pools[tag].append(dict(stratum=tag,offset=offset,lane=lane,map_id=int(mid),t=int(t),
                        lead_steps=int(hazard[tag][t]),signed_speed_mps=float(speed[t])))
    rng = np.random.default_rng(SAMPLE_SEED)
    out=[]
    for tag, pool in pools.items():
        ii = np.sort(rng.choice(len(pool),size=min(100,len(pool)),replace=False))
        out.extend(pool[i] for i in ii)
    for i,s in enumerate(out):s["state_id"]=i
    atomic_csv(RAW/"branch_states.csv",out)
    return out, {k:len(v) for k,v in pools.items()}


def capture(env):
    return dict(slots=[DiagnoseBatch.capture_slot(env,i) for i in range(env.size)],
                lives=env.dense.life.copy(),libc=rng_copy())


def restore(env, snap):
    for lane,state in enumerate(snap["slots"]):
        DiagnoseBatch.restore_slot(env,lane,state)
    env.dense.life[:]=snap["lives"]
    rng_copy(snap["libc"])


def actions_at(d, t, anchors, name):
    actions = d["mppi"][:,t].copy()
    ix = [s["lane"] for s in anchors]
    if name == "brake":
        actions[ix,0] = -1.
    else:
        actions[ix] = d[name][ix,t]
    return actions


@torch.no_grad()
def run():
    anchors, pools = select_anchors()
    indexed = defaultdict(lambda: defaultdict(list))
    for s in anchors:indexed[s["offset"]][s["t"]].append(s)
    agent = make_agent()
    # The validation planner and lane-specific candidate stream are the same on every fork.
    agent.batch_plan = torch.compile(agent._plan_batch, options={"triton.cudagraphs": False})
    records = []
    background = None
    max_prefix_obs = max_prefix_r = max_control_r = max_control_obs = 0.
    for offset, ticks in sorted(indexed.items()):
        data=read_group(offset)
        ids=data["map_id"].tolist()
        rng_copy(data["setup_rng"].tobytes())
        origin=make_env(agent,ids,background)
        background=origin.network
        after_init=rng_copy()
        fork=make_env(agent,ids,background)
        rng_copy(after_init)
        try:
            for t in range(max(ticks)+1):
                alive = t<data["length"]
                obs_error = np.max(np.abs(origin.obs[alive]-data["obs"][alive,t]))
                max_prefix_obs=max(max_prefix_obs,float(obs_error))
                if obs_error>1e-6:raise ValueError(f"Prefix state mismatch {offset}/{t}: {obs_error}")
                if t in ticks:
                    selected=ticks[t]
                    snap=capture(origin)
                    z=agent.model.encode(torch.as_tensor(origin.obs,device="cuda"),None)
                    for name in NAMES:
                        restore(fork,snap)
                        active=alive.copy()
                        warm=torch.as_tensor(data["warm_after"][:,t].transpose(1,0,2).copy(),device="cuda")
                        a0=actions_at(data,t,selected,name)
                        q=tm.two_hot_inv(agent.model.Q(z,torch.as_tensor(a0,device="cuda"),None,
                                                        return_type="all"),agent.cfg)[:,: ,0]
                        heads=array(q[list(HEADS)]).T
                        ret=np.zeros(GROUP,np.float64)
                        counts=np.zeros(GROUP,int)
                        col=np.zeros(GROUP,bool); off=np.zeros(GROUP,bool)
                        for j in range(min(H,origin.max_steps-t)):
                            if j==0:
                                a=a0
                            else:
                                torch.manual_seed(SEED+offset*1000+t+j)
                                a=agent.act_batch(fork.obs,np.zeros(GROUP,bool),evaluation=True,previous=warm)
                            nxt,rew,term,trunc=fork.step(a,active)
                            if name=="mppi":
                                rerr=float(np.max(np.abs(rew[active]-data["r_ddr"][active,t+j])))
                                oerr=float(np.max(np.abs(nxt[active]-data["obs"][active,t+j+1])))
                                max_control_r=max(max_control_r,rerr)
                                max_control_obs=max(max_control_obs,oerr)
                                if rerr>1e-6 or oerr>1e-5 or not np.array_equal(term[active],data["terminated"][active,t+j]) or not np.array_equal(trunc[active],data["truncated"][active,t+j]):
                                    raise RuntimeError(f"Control trajectory differs after snapshot restore at {offset}/{t}+{j}: r={rerr},obs={oerr}")
                            ret[active]+=(agent.discount**j)*rew[active].astype(np.float64)
                            counts+=active
                            col|=active&(fork.stats["event"]==1)
                            off|=active&(fork.stats["event"]==2)
                            active&=~(term|trunc)
                            if not active.any():break
                        for s in selected:
                            i=s["lane"]
                            records.append(dict(**s,action=name,longitudinal=float(a0[i,0]),steering=float(a0[i,1]),
                                q0=float(heads[i,0]),q1=float(heads[i,1]),q=float(heads[i].mean()),
                                discounted_ddr=float(ret[i]),executed_steps=int(counts[i]),
                                collision=bool(col[i]),offroad=bool(off[i]),incident=bool(col[i]|off[i])))
                    rng_copy(snap["libc"])
                if t<max(ticks):
                    _,r,_,_=origin.step(data["mppi"][:,t],alive)
                    error=float(np.max(np.abs(r[alive]-data["r_ddr"][alive,t])))
                    max_prefix_r=max(max_prefix_r,error)
                    if error>1e-7:raise ValueError("Native DDR history differs in replay prefix")
        finally:
            fork.close()
            origin.close()
        print(f"Native forks {len(records)}/{4*len(anchors)} | maps {offset+GROUP}/256",flush=True)
    atomic_csv(RAW/"branch_results.csv",records)
    result=dict(eligible_nonreverse=pools,sample_seed=SAMPLE_SEED,heads=list(HEADS),gamma=agent.discount,
                short_horizon=H,threshold="strict > for both observed and predicted ordering; exact ties counted separately",
                groups={},checks=dict(max_prefix_obs=max_prefix_obs,max_prefix_ddr=max_prefix_r,
                max_control_next_obs=max_control_obs,max_control_ddr=max_control_r))
    for tag in STRATA:
        rows=[r for r in records if r["stratum"]==tag]
        by={(r["state_id"],r["action"]):r for r in rows}
        ids=sorted({r["state_id"] for r in rows})
        group=dict(sampled=len(ids),unique_maps=len({r["map_id"] for r in rows}),actions={})
        for name in NAMES:
            values=[by[i,name] for i in ids]
            mppi=[by[i,"mppi"] for i in ids]
            win=np.array([a["discounted_ddr"]>b["discounted_ddr"] for a,b in zip(values,mppi)])
            ties=sum(a["discounted_ddr"]==b["discounted_ddr"] for a,b in zip(values,mppi))
            higher=np.array([a["q"]>b["q"] for a,b in zip(values,mppi)])
            group["actions"][name]=dict(n=len(ids),q=float(np.mean([r["q"] for r in values])),
                q0=float(np.mean([r["q0"] for r in values])),q1=float(np.mean([r["q1"] for r in values])),
                return_5=float(np.mean([r["discounted_ddr"] for r in values])),
                incident_5=int(sum(r["incident"] for r in values)),incident_rate=float(np.mean([r["incident"] for r in values])),
                strict_better_than_mppi=int(win.sum()),true_return_ties_vs_mppi=int(ties),
                correct_higher_q_when_better=int((win&higher).sum()),
                rank_accuracy=float(higher[win].mean()) if win.any() else None)
        result["groups"][tag]=group
    atomic_json(ROOT/"branches.json",result)
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=="__main__":
    run()
