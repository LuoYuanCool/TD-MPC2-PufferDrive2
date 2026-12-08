"""Five-head old-500K calibration on native trajectories and archived replay."""
from collections import defaultdict
import json
import warnings

from common_v2 import (EVAL_SEED, OLD, OLD_REPLAY, REPORTS, SHARED, atomic, configure_device,
                       old_learner, text, write_json, frozen_cohort, assets)
from common import math
from evaluate_stage8 import rollout, aggregate
from lifecycle05 import LifecycleBatch
from trips import Trips
import numpy as np
from scipy.stats import pearsonr,spearmanr,rankdata
import torch


RFIELDS=("scene","progress","distance","speed","r","c","success","incident","timeout")


def pdf(p):
    m=p["distance"]
    return dict(n=len(m),min=float(m.min()),max=float(m.max()))


@torch.no_grad()
def score(a,obs,act):
    outputs=[]
    for o,u in zip(np.array_split(obs,max(1,(len(obs)+511)//512)),
                   np.array_split(act,max(1,(len(act)+511)//512)),strict=True):
        x=torch.as_tensor(o,device=a.device)
        action=torch.as_tensor(u,device=a.device)
        z=a.model.encode(x,None)
        q=math.two_hot_inv(a.model.Q(z,action,None,return_type="all"),a.cfg).squeeze(-1).T
        c=math.two_hot_inv(a.predictions(z,action,"cost_values"),a.cfg).squeeze(-1).T
        outputs.append(torch.stack((q,c),1).cpu().numpy())
    return np.concatenate(outputs,axis=0)


def discount(x,gamma):
    values=np.zeros(len(x),dtype=np.float64)
    running=0.
    for j in range(len(x)-1,-1,-1):
        running=float(x[j])+gamma*running
        values[j]=running
    return values


def rows(ident,start,obs,act,reward,event,outcome):
    instant=np.isin(event,(1,2))
    distance=np.linalg.norm(obs[:,:2],axis=-1)*200.
    return dict(scene=np.repeat(ident,len(obs)),distance=distance,
                progress=np.clip(1-distance/max(float(start),1e-6),0.,1.),
                speed=np.abs(obs[:,2])*100.,reward_step=reward, event=event,
                obs=obs,act=act,r=discount(reward,.95),c=discount(instant,.997),
                starts_outside=np.full(len(obs),float(start)>=2),
                success=np.full(len(obs),outcome[0],bool),
                incident=np.full(len(obs),outcome[1],bool),
                timeout=np.full(len(obs),outcome[2],bool))


def concatenate(agent,source):
    data={k:np.concatenate([r[k] for r in source]) for k in source[0]}
    obs=data.pop("obs"); act=data.pop("act")
    data["q_and_cv"]=score(agent,obs,act)
    return data


@torch.no_grad()
def native(agent):
    pool=frozen_cohort()
    all_rows=[]
    for offset in range(0,256,16):
        group=pool[offset:offset+16]
        cfg=agent.cfg
        env=LifecycleBatch(cfg.drive_validation_dir,len(group),EVAL_SEED,cfg.drive_workers,
                           map_ids=[m["map_id"] for m in group],evaluation=True)
        states=[[] for _ in group]; acts=[[] for _ in group]
        rewards=[[] for _ in group]; events=[[] for _ in group]
        active=np.ones(len(group),bool)
        trips=Trips(env)
        try:
            for i,m in enumerate(group):
                ident=env.identity(i)
                assert all(ident[k]==m[k] for k in ("scenario_id","map_id","target_track_id"))
                assert abs(trips.origins[i]["start_goal_distance"]-m["start_goal_distance"])<1e-4
            for tick in range(env.max_steps):
                torch.manual_seed(EVAL_SEED+offset*1000+tick)
                assert env.first_lifecycle[active].all()
                obs=env.obs.copy()
                z=agent.model.encode(torch.from_numpy(obs).to(agent.device),None)
                a=agent.model.pi(z,None)[1]["mean"].cpu().numpy()
                _,rd,term,trunc=env.step(a,active)
                trips.observe(env,active)
                for i in np.flatnonzero(active):
                    states[i].append(obs[i]); acts[i].append(a[i].copy())
                    rewards[i].append(float(rd[i])); events[i].append(int(env.stats["event"][i]))
                for i in np.flatnonzero(active&(term|trunc)):
                    outcome=trips.result(env,i,term[i],trunc[i])
                    assert bool(term[i])==outcome["success"]
                    all_rows.append(rows(group[i]["scenario_id"],group[i]["start_goal_distance"],
                        np.asarray(states[i]),np.asarray(acts[i]),np.asarray(rewards[i]),np.asarray(events[i]),
                        (outcome["success"],outcome["collision_rate"] or outcome["offroad_rate"],outcome["timeout_rate"])))
                active &= ~(term|trunc)
                if not active.any(): break
            assert not active.any()
        finally:
            env.close()
    assert len(all_rows)==256
    return concatenate(agent,all_rows)


def replay(agent):
    s=torch.load(OLD_REPLAY,mmap=True,map_location="cpu",weights_only=False)
    assert s["step"]==500000
    store=s["buffer"]["buffer"]["_storage"]["_storage"]
    boundaries=s["buffer"]["episode_boundaries"]
    meta={}
    with (OLD/"logs/episodes.jsonl").open() as fh:
        for line in fh:
            item=json.loads(line)
            i=int(item["replay_episode"])
            if i>=len(boundaries):break
            meta[i]=item
    ids=np.random.default_rng(EVAL_SEED).choice(len(boundaries),768,replace=False)
    dataset=[]
    for e in sorted(ids):
        start,n=map(int,boundaries[e])
        if n<2:continue
        m=meta[e]
        assert (store["episode"][start:start+n]==e).all()
        assert not (store["terminated"][start+1:start+n-1].bool()|store["truncated"][start+1:start+n-1].bool()).any()
        obs=store["obs"][start:start+n-1].numpy()
        pre=store["anchor_first_lifecycle"][start:start+n-1]
        first=store["first_lifecycle"][start+1:start+n]
        assert torch.equal(pre,first)
        selection=slice(start+1,start+n)
        dataset.append(rows(m["scenario_id"],m["start_goal_distance"],obs,store["action"][selection].numpy(),
                            store["reward"][selection].numpy(),store["event"][selection].numpy(),
                            (m["success"],m["collision_rate"] or m["offroad_rate"],m["timeout_rate"])))
    return concatenate(agent,dataset)


def correlation(x,y):
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:return [None,None]
    return [float(pearsonr(x,y).statistic),float(spearmanr(x,y).statistic)]


def cal(x,y):
    diff=x-y
    pearson,spearman=correlation(x,y)
    return dict(pearson=pearson,spearman=spearman,bias=float(diff.mean()),mae=float(abs(diff).mean()),
                rmse=float(np.sqrt(np.mean(diff**2))),pred_mean=float(x.mean()),target_mean=float(y.mean()))


def auc(y,score):
    p=int(y.sum())
    n=len(y)-p
    if not p or not n:return [None,None]
    auc_value=(rankdata(score)[y].sum()-p*(p+1)/2)/(p*n)
    order=np.argsort(-score,kind="stable")
    yy=y[order]
    scores=score[order]
    cut=np.r_[np.flatnonzero(scores[1:]!=scores[:-1]),len(scores)-1]
    cumul=yy.cumsum()[cut]
    ap=(np.diff(np.r_[0,cumul])*cumul/(cut+1)).sum()/p
    return [float(auc_value),float(ap)]


def ranked_boot(y,score,ids,rep=2000):
    unique,inv=np.unique(ids,return_inverse=True)
    p=int(y.sum()); n=len(y)-p
    if not p or not n:return dict(AUROC=None,scene_bootstrap_95=None)
    m=len(unique)
    order=np.argsort(score,kind="stable")
    y=y[order]
    ix=inv[order]
    starts=np.r_[0,np.flatnonzero(np.diff(score[order]))+1]
    rng=np.random.default_rng(EVAL_SEED)
    values=[]
    means=[]
    medians=[]
    uniq_score=score[order][starts]
    def med(x,counts):
        cumulative=np.cumsum(x,axis=1)
        i=(cumulative<=(counts[:,None]-1)//2).sum(1)
        j=(cumulative<=counts[:,None]//2).sum(1)
        return (uniq_score[i]+uniq_score[j])/2
    for lo in range(0,rep,20):
        counts=rng.multinomial(m,np.full(m,1./m),size=min(20,rep-lo))
        weights=counts[:,ix]
        pos=np.add.reduceat(weights*y,starts,axis=1)
        neg=np.add.reduceat(weights*(~y),starts,axis=1)
        dp=pos.sum(1)*neg.sum(1)
        ok=dp>0
        a=(pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(1)
        values.extend((a[ok]/dp[ok]).tolist())
        pboot,nboot=pos[ok],neg[ok]
        pc,nc=pboot.sum(1),nboot.sum(1)
        means.extend(((pboot@uniq_score)/pc-(nboot@uniq_score)/nc).tolist())
        medians.extend((med(pboot,pc)-med(nboot,nc)).tolist())
    interval=lambda rows: np.quantile(rows,[.025,.975]).tolist() if rows else None
    v=score[order]
    return dict(AUROC=auc(y,v)[0],scene_bootstrap_95=interval(values),
                success_minus_timeout_mean=float(v[y].mean()-v[~y].mean()),
                success_minus_timeout_median=float(np.median(v[y])-np.median(v[~y])),
                mean_difference_scene_bootstrap_95=interval(means),
                median_difference_scene_bootstrap_95=interval(medians),
                bootstrap_draws=rep,valid_draws=len(values),scenes=m)


def context_groups(d):
    p=d["progress"]
    limits=np.quantile(p,[0,.25,.5,.75,1.])
    quart=np.searchsorted(limits[1:-1],p,side="right")
    boundaries=np.array([2.,5.,8.])
    speed=np.searchsorted(boundaries,d["speed"],side="right")
    return limits,quart,speed


def analyze(d):
    scene=d["scene"]
    bounds,quart,speed=context_groups(d)
    out=dict(states=len(scene),scenes=len(np.unique(scene)),future_event_states=int((d["c"]>0).sum()),
             progress_cutpoints=bounds.tolist(),speed_bins_mps=[0,2,5,8,"Inf"],reward={},cost={})
    for i,label in enumerate(["head"+str(j) for j in range(1,6)]+["decoded_mean"]):
        v=d["q_and_cv"][:,:,i] if i<5 else d["q_and_cv"].mean(-1)
        q,c=v.T
        r=out["reward"][label]=cal(q,d["r"])
        r["progress_speed"]=[]
        r["distance_bins"]=[]
        r["clean_success_vs_clean_timeout"]=[]
        cstat=out["cost"][label]=cal(c,d["c"])
        cstat["future_event_auroc"],cstat["future_event_pr_auc"]=auc(d["c"]>0,c)
        for k in range(4):
            for j in range(4):
                mask=(quart==k)&(speed==j)
                pc,sc=correlation(q[mask],d["r"][mask])
                r["progress_speed"].append(dict(quartile=k+1,speed=j,n=int(mask.sum()),pearson=pc,spearman=sc))
            which=(quart==k)&d["starts_outside"]&~d["incident"]&(d["success"]|d["timeout"])
            y=d["success"][which]; value=q[which]
            p=value[y]; n=value[~y]
            r["clean_success_vs_clean_timeout"].append(dict(quartile=k+1,success_n=len(p),timeout_n=len(n),
                  success_mean=float(p.mean()) if len(p) else None,success_median=float(np.median(p)) if len(p) else None,
                  timeout_mean=float(n.mean()) if len(n) else None,timeout_median=float(np.median(n)) if len(n) else None,
                  **ranked_boot(y,value,scene[which])))
        for lo,hi in zip((0,2,15,30,60),(2,15,30,60,np.inf)):
            mask=(d["distance"]>=lo)&(d["distance"]<hi)
            r["distance_bins"].append(dict(lower_m=lo,upper_m=hi if np.isfinite(hi) else None,
                n=int(mask.sum()),q_p10_p50_p90=np.quantile(q[mask],[.1,.5,.9]).tolist() if mask.any() else None))
    for family in ("reward","cost"):
        group=out[family]
        group["head_mean_and_sd"]={k:[float(np.mean(vals)),float(np.std(vals))]
            for k in ("pearson","spearman","bias","mae","rmse","future_event_auroc","future_event_pr_auc")
            if (vals:=[group["head"+str(i)][k] for i in range(1,6) if group["head"+str(i)].get(k) is not None])}
    return out


def history():
    from common_v2 import assets
    from evaluate_stage8 import frozen_cohort
    pool=frozen_cohort()
    orig=assets.SPOWL
    results={}
    for s in (100000,200000,500000):
        p=orig/"checkpoints"/f"step-{s:08d}.pt"
        if not p.exists():
            results[str(s)]={"status":"missing_historical_checkpoint"}
            continue
        previous=orig/"evaluations/actor_only"/f"step-{s:08d}.json"
        if previous.is_file():
            rows=json.loads(previous.read_text())["scenarios"]
        else:
            agent=old_learner(p)
            rows=[r for offset in range(0,256,16) for r in rollout(agent,"actor_only",pool[offset:offset+16],offset,None)]
        assert {(r["scenario_id"],r["target_track_id"]) for r in rows}=={(m["scenario_id"],m["target_track_id"]) for m in pool}
        results[str(s)]=dict(status="complete",metrics=aggregate(rows),outside=aggregate([r for r in rows if r["start_goal_distance"]>=2]),
                             scenarios=rows,seed=EVAL_SEED)
    write_json(REPORTS/"historical_spowl_actor_only_ref.json",results)


def main():
    configure_device()
    pred=old_learner()
    pred.model.requires_grad_(False).eval()
    for name,collect in (("validation_actor",native),("archived_replay_behavior",replay)):
        p=SHARED/f"critic_{name}.json"
        if p.exists():continue
        data=collect(pred)
        atomic(SHARED/f"critic_{name}_rows.npz",lambda f:np.savez_compressed(f,**data))
        result=analyze(data)
        write_json(p,result)
        print(name,result["states"],"states",result["scenes"],"scenes",
              "Q",result["reward"]["decoded_mean"]["pearson"],"C",result["cost"]["decoded_mean"]["pearson"],flush=True)
    if not (REPORTS/"historical_spowl_actor_only_ref.json").is_file():
        history()


if __name__=="__main__":
    main()
