"""Shared, fixed-cohort evaluation in an RNG-isolated CUDA process."""
import argparse
import csv
from io import StringIO
import json
import sys
from time import perf_counter

from runtime import ARMS, HERE, PROTOCOL, assets, atomic, configure_device, make, write_json
from native_reward_env import DenseBatch
from replay4 import history_np
from trips import Trips
import numpy as np
import torch


METRICS=("safe_success","success","collision_rate","offroad_rate","timeout_rate",
         "episode_cost","discounted_episode_cost","route_completion","average_speed",
         "ddr_episode_return","native_episode_return")


def frozen_cohort():
    path=HERE/"configs/validation_cohort.json"
    expected=assets.read(assets.PHYS/"stage6_hybrid_phys_mppi/configs/cohorts.json")["history"]
    assert len(expected)==len({(r["scenario_id"],r["target_track_id"]) for r in expected})==256
    assert sum(r["start_goal_distance"]>=2 for r in expected)==224
    if path.exists():
        assert assets.read(path)==expected
    else:
        write_json(path,expected)
    return expected


@torch.no_grad()
def rollout(agent,mode,group,offset,create_context):
    cfg=agent.cfg
    env=DenseBatch(cfg.drive_validation_dir,len(group),PROTOCOL["evaluation"]["seed"],cfg.drive_workers,
                   map_ids=[r["map_id"] for r in group],evaluation=True)
    try:
        trips=Trips(env)
        active=np.ones(env.size,bool)
        prior=np.zeros((env.size,2),np.float32)
        obs_before=env.obs.copy()
        warm=torch.zeros((cfg.horizon,env.size,2),device=agent.device)
        totals=np.zeros((env.size,4),np.float64)
        metrics=[]
        for lane,row in enumerate(group):
            ident=env.identity(lane)
            assert all(ident[k]==row[k] for k in ("map_id","scenario_id","target_track_id"))
            assert abs(trips.origins[lane]["start_goal_distance"]-row["start_goal_distance"])<1e-4
        for tick in range(env.max_steps):
            torch.manual_seed(PROTOCOL["evaluation"]["seed"]+1000*offset+tick)
            x=torch.as_tensor(env.obs,device=agent.device)
            first=torch.as_tensor(trips.length==0,device=agent.device)
            if mode=="actor_only":
                z=agent.model.encode(x,None)
                _,pi=agent.model.pi(z,None)
                a=pi["mean"]
                accept=np.zeros(env.size)
            else:
                if create_context:
                    hist,has=history_np(obs_before,env.obs,prior,active&(trips.length>0))
                    h,m=[torch.as_tensor(v,device=agent.device) for v in (hist,has)]
                    agent.context=create_context(agent,agent.partner,"P1",x,h,m,
                                                 torch.as_tensor(prior,device=agent.device),~first)
                a,warm,tele,failed,_,_=agent._plan_spowl(x,first,warm,True)
                if failed.cpu().numpy()[active].any():
                    raise FloatingPointError(f"nonfinite policy or value in evaluation offset={offset}, tick={tick}")
                accept=tele[:,8].cpu().numpy()
            obs_before=env.obs.copy()
            prior=a.cpu().numpy().copy()
            if not np.isfinite(prior[active]).all():
                raise FloatingPointError("nonfinite selected action during evaluation")
            _,reward,term,trunc=env.step(prior,active)
            trips.observe(env,active)
            event=np.isin(env.stats["event"],[1,2]).astype(float)
            totals[active]+=np.stack((event,event*agent.cost_discount**tick,reward,accept),1)[active]
            for i in np.flatnonzero(active&(term|trunc)):
                r=trips.result(env,i,term[i],trunc[i])
                r.update(episode_cost=int(totals[i,0]),discounted_episode_cost=float(totals[i,1]),
                         ddr_episode_return=float(totals[i,2]),
                         plan_acceptance=float(totals[i,3]/trips.length[i]) if mode!="actor_only" else None,
                         safe_success=bool(r["success"] and not (r["collision_rate"] or r["offroad_rate"])))
                metrics.append(r)
            active &= ~(term|trunc)
            if not active.any():
                break
        assert len(metrics)==len(group) and not active.any()
        return metrics
    finally:
        env.close()


def aggregate(rows):
    values={k:float(np.mean([r[k] for r in rows])) for k in METRICS}
    values["scenes"]=len(rows)
    values["n_reached"]=sum(r["success"] for r in rows)
    values["n_safe_success"]=sum(r["safe_success"] for r in rows)
    return values


def evaluate(arm,step,mode):
    configure_device()
    out=HERE/ARMS[arm]/"evaluations"/f"{step:08d}"/mode
    out.mkdir(parents=True,exist_ok=True)
    complete=out/"summary.json"
    if complete.exists():
        return
    agent,_=make(arm,fused=False)
    path=HERE/ARMS[arm]/"checkpoints"/f"step-{step:08d}.pt"
    state=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    assert state["protocol"]==PROTOCOL and state["step"]==step and state["arm"]==arm
    agent.model.load_state_dict(state["model"],strict=True)
    agent.model.requires_grad_(False).eval()
    create_context=None
    if mode=="implicit_h3":
        assert arm=="A"
        agent.cfg.horizon=3
    if mode=="p1_safe_mppi":
        stage=assets.PHYS/"stage5_mppi_and_critic_cal"
        sys.path.insert(0,str(stage))
        from planner import install,Transition
        create_context=Transition
        agent.partner=assets.frozen_partner(agent.device)
        agent.physical=assets.physical_model(agent.device)
        install(agent,"P1",True,5)
    pool=frozen_cohort()
    start=perf_counter()
    merged=[]
    for offset in range(0,len(pool),16):
        shard=out/"blocks"/f"{offset:03d}.json"
        if shard.exists():
            ret=json.loads(shard.read_text())
        else:
            ret=rollout(agent,mode,pool[offset:offset+16],offset,create_context)
            write_json(shard,ret)
        merged.extend(ret)
        print(f"eval {arm} @{step:,} {mode} {min(offset+16,256)}/256",flush=True)
    assert len(merged)==256
    keyed={(r["scenario_id"],r["target_track_id"]):r for r in merged}
    ids=[(r["scenario_id"],r["target_track_id"]) for r in pool]
    assert len(keyed)==256 and set(keyed)==set(ids)
    ordered=[keyed[key] for key in ids]
    outside=[r for r in ordered if not r["starts_inside_goal_radius"]]
    assert len(outside)==224
    stream=StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(ordered[0]))
    writer.writeheader()
    writer.writerows(ordered)
    atomic(out/"per_scene.csv",lambda f:f.write(stream.getvalue().encode()))
    write_json(complete,dict(arm=arm,step=step,mode=mode,eta_seconds_current_process=perf_counter()-start,
                             seed=PROTOCOL["evaluation"]["seed"],all=aggregate(ordered),outside=aggregate(outside),
                             scenarios=ordered))
    print(arm,step,mode,"safe_success outside",sum(r["safe_success"] for r in outside),"/224",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=tuple(ARMS))
    p.add_argument("step",type=int)
    p.add_argument("mode",choices=("actor_only","p1_safe_mppi","implicit_h3"))
    args=p.parse_args()
    evaluate(args.arm,args.step,args.mode)
