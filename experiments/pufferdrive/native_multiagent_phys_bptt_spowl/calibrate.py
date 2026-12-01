"""Use disjoint training maps to freeze smoother scales and physical tolerances."""
from dataclasses import asdict

import numpy as np
import torch

from experiment_io import CALIBRATION_SEED, OUT, SPOWL, dump, model, physical, read, write_csv
from differentiate import geometry, mean_actor
from native_probe import ProbeBatch
from phys_world_model import SmoothParams

CONFIG=OUT/"configs/calibrated_phys_params.json"
DATA=OUT/"results/calibration_states.npz"


def motion(before, after):
    theta = before[:,2].astype(np.float64)
    diff = after[:,:2].astype(np.float64)-before[:,:2].astype(np.float64)
    dx=diff[:,0]*np.cos(theta)+diff[:,1]*np.sin(theta)
    dy=-diff[:,0]*np.sin(theta)+diff[:,1]*np.cos(theta)
    yaw=(after[:,2].astype(np.float64)-theta+np.pi)%(2*np.pi)-np.pi
    v=np.copysign(np.linalg.norm(after[:,3:5].astype(np.float64),axis=1),
                  np.sum(after[:,3:5]*after[:,5:7],axis=1))
    return np.stack((v,dx,dy,yaw),axis=1)


def body_velocity(states):
    c,s=states[...,5],states[...,6]
    vx,vy=states[...,3],states[...,4]
    return np.stack((c*vx+s*vy,-s*vx+c*vy),axis=-1)


@torch.no_grad()
def collect():
    agent,layout=model()
    cfg=agent.cfg
    validate={r["scenario_id"] for r in read(SPOWL/"evaluations/full_spowl/step-10000000.json")["scenarios"]}
    rng=np.random.default_rng(CALIBRATION_SEED)
    maps=rng.permutation(10_000)
    records=[]
    network=None
    global_count=0
    for start in range(0, min(256,len(maps)),16):
        group=maps[start:start+16].tolist()
        env=ProbeBatch(cfg.drive_map_dir,len(group),CALIBRATION_SEED,cfg.drive_workers,map_ids=group,network=network)
        try:
            network=env.network
            scene=[env.identity(i)["scenario_id"] for i in range(len(group))]
            active=np.array([s not in validate for s in scene])
            start_distance=np.linalg.norm(env.obs[:,:2],axis=1)*200.
            active &= start_distance>=2.
            previous=np.zeros((env.size,2),np.float32)
            history=np.zeros(env.size,bool)
            for t in range(env.max_steps):
                lanes=np.flatnonzero(active)
                if not len(lanes):
                    break
                pre=env.obs.copy()
                before,pids=env.measure(lanes)
                o=torch.as_tensor(pre,device=agent.device)
                action=mean_actor(agent,agent.model.encode(o,None)).cpu().numpy()
                action=np.clip(action+rng.normal(0,.16,action.shape).astype(np.float32),-1.,1.)
                _,r,term,trunc=env.step(action,active)
                post=env.dense.post.copy()
                moved=env.dense.motion.copy()
                assert np.all(env.dense.marker[active]>0)
                _,after_ids=env.measure(np.flatnonzero(active & ~(term|trunc)))
                lead,edge=geometry(pre,layout)
                stable=(pids==after_ids).all(1) & (before[:,9]==moved[:,9]) & (before[:,9]>=0)
                ordinary=active & stable & ~(term|trunc) & (pre[:,5]==0) & (post[:,5]==0) & (pre[:,6]==0)
                for i in lanes:
                    records.append(dict(map_id=group[i],scenario_id=scene[i],tick=t,pre=pre[i].copy(),post=post[i].copy(),
                        before=before[i].copy(),moved=moved[i].copy(),action=action[i].copy(),previous=previous[i].copy(),
                        history=bool(history[i]),native_ddr=float(r[i]),event=int(env.stats["event"][i]),
                        done=bool(term[i] or trunc[i]),ordinary=bool(ordinary[i]),lead=float(lead[i]),edge=float(edge[i])))
                global_count+=int(ordinary.sum())
                previous[:]=action
                history[active]=True
                active &= ~(term|trunc)
            print(f"Train-only calibration collection {start+len(group)} maps, {global_count} stable normal transitions",flush=True)
            if start>=48 and global_count>=1400:
                break
        finally:
            env.close()
    arrays={k:np.array([r[k] for r in records]) for k in records[0]}
    assert arrays["ordinary"].sum()>=1000
    assert not set(arrays["scenario_id"]) & validate
    np.savez_compressed(DATA,**arrays)


def select(data):
    rng=np.random.default_rng(CALIBRATION_SEED+1)
    tracks={}
    for i,(s,t) in enumerate(zip(data["scenario_id"],data["tick"])):
        tracks.setdefault(s,{})[t]=i
    known=set()
    anchors=[]
    for tag,condition in (("traffic",data["lead"]<10.),("boundary",data["edge"]<2.5)):
        pool={}
        for i in np.flatnonzero(condition & (data["pre"][:,6]==0)):
            key,t=data["scenario_id"][i],data["tick"][i]
            lookahead = [tracks[key].get(t+j) for j in range(5)]
            if key not in known and None not in lookahead:
                pool.setdefault(key,[]).append(lookahead)
        if len(pool)<16:
            raise ValueError(f"Insufficient train-only {tag} anchors: {len(pool)}")
        for key in rng.choice(list(pool),16,replace=False):
            anchors.append((tag,pool[key][rng.integers(len(pool[key]))]))
            known.add(key)
    return anchors


def t(x,device):
    return torch.as_tensor(x,device=device)


def choose_params(agent,data,anchors):
    idx=np.asarray([a for _,a in anchors]).T
    device=agent.device
    start=t(data["pre"][idx[0]],device)
    sequence=t(data["action"][idx],device)
    previous=t(data["previous"][idx[0]],device)
    history=t(data["history"][idx[0]],device)
    physical_obs=t(data["post"][idx],device)
    actual_vel=t(body_velocity(data["moved"][idx]),device)
    rows=[]
    for radius in (.12,.24,.4):
        params=SmoothParams(radius,radius,radius*2,.03,.05)
        wm=physical(asdict(params),device)
        predicted=wm.rollout(start,3,gamma=agent.discount,actions=sequence,previous=previous,history=history)
        actor_reward=torch.zeros_like(start[:,0])
        actor_risk=torch.zeros_like(actor_reward)
        pre=start
        for k in range(3):
            r,c=wm.costs(pre,physical_obs[k],sequence[k],previous if k==0 else sequence[k-1],
                         history if k==0 else torch.ones_like(history),actual_vel[k])
            actor_reward += agent.discount**k*r/3
            actor_risk += agent.discount**k*c/3
            pre=physical_obs[k]
        reward_error=float((predicted[0]-actor_reward).abs().mean())
        risk_error=float((predicted[1]-actor_risk).abs().mean())
        labels=t((data["event"][idx[:3]]!=0).any(axis=0),device)
        separation=float(actor_risk[labels].mean()-actor_risk[~labels].mean()) if labels.any() and (~labels).any() else 0.
        score=reward_error/.025 + risk_error - .35*separation
        rows.append(dict(params=asdict(params),training_same_objective_reward_mae=reward_error,
                         training_same_objective_risk_mae=risk_error,training_risk_event_separation=separation,score=score))
    params=min(rows,key=lambda x:x["score"])["params"].copy()
    wm=physical(params,device)
    a=sequence[:3].detach().requires_grad_()
    r,c=wm.rollout(start,3,gamma=agent.discount,actions=a,previous=previous,history=history)
    rg=torch.autograd.grad(r.sum(),a,retain_graph=True)[0]
    cg=torch.autograd.grad(c.sum(),a)[0]
    if not torch.isfinite(rg).all() or not torch.isfinite(cg).all():
        raise ValueError("Nonfinite training-anchor physics gradient")
    rms_r=rg.square().mean().sqrt()
    rms_c=cg.square().mean().sqrt()
    params["w_geo"]=float((rms_r/rms_c.clamp_min(1e-8)).clamp(.005,.2))
    direction=rg/(rg.transpose(0,1).flatten(1).norm(dim=1)[None,:,None]+1e-12)
    candidates=[]
    with torch.no_grad():
        for radius in (.02,.05,.10):
            u=(a+radius*direction).clamp(-1,1)
            v=(a-radius*direction).clamp(-1,1)
            up=wm.rollout(start,3,gamma=agent.discount,actions=u,previous=previous,history=history)[0]
            dn=wm.rollout(start,3,gamma=agent.discount,actions=v,previous=previous,history=history)[0]
            linear=(rg*(u-v)).sum((0,2))
            agreement=float(((up-dn).sign()==linear.sign()).float().mean())
            effect=float((up-dn).abs().median())
            candidates.append(dict(delta=radius,model_linear_agreement=agreement,median_reward_change=effect))
    params["delta"]=max(candidates,key=lambda x:(x["model_linear_agreement"]>=.85,x["median_reward_change"]))["delta"]
    items=[dict(stratum=tag,map_id=int(data["map_id"][ix[0]]),scenario_id=str(data["scenario_id"][ix[0]]),
                tick=int(data["tick"][ix[0]]),event_in_3=bool((data["event"][ix[:3]]!=0).any())) for tag,ix in anchors]
    return params,dict(anchors=items,scale_candidates=rows,delta_candidates=candidates,
                       reward_gradient_rms=float(rms_r),risk_gradient_rms=float(rms_c))


@torch.no_grad()
def reconstruction(agent,data,wm):
    indices=np.flatnonzero(data["ordinary"])
    assert len(indices)>=1000
    obs_errors=[]
    errors=[]
    paths=[]
    for ids in np.array_split(indices,max(1,len(indices)//128)):
        x=t(data["pre"][ids],agent.device)
        a=t(data["action"][ids],agent.device)
        y=t(data["post"][ids],agent.device)
        predicted,_,delta=wm.step(x,a)
        truth=motion(data["before"][ids],data["moved"][ids])
        actual_z=agent.model.encode(y,None)
        predicted_z=agent.model.encode(predicted,None)
        actual_a=mean_actor(agent,actual_z)
        predicted_a=mean_actor(agent,predicted_z)
        dif=predicted-y
        errors.append(np.abs(delta.cpu().numpy()-truth))
        obs_errors.append(dif.cpu().numpy())
        for i,j in enumerate(ids):
            paths.append(dict(scenario_id=str(data["scenario_id"][j]),map_id=int(data["map_id"][j]),tick=int(data["tick"][j]),
                obs_l2=float(dif[i].norm()),ego_l2=float(dif[i,:8].norm()),partner_l2=float(dif[i,8:225].norm()),
                road_l2=float(dif[i,225:].norm()),latent_l2=float((predicted_z[i]-actual_z[i]).norm()),
                actor_l2=float((predicted_a[i]-actual_a[i]).norm()),
                speed_error=float(abs(delta[i,0].item()-truth[i,0])),
                x_error=float(abs(delta[i,1].item()-truth[i,1])),
                y_error=float(abs(delta[i,2].item()-truth[i,2])),
                yaw_error=float(abs(delta[i,3].item()-truth[i,3]))))
    pred_error=np.concatenate(errors)
    real=motion(data["before"][indices],data["moved"][indices])
    spacing=np.spacing(np.abs(data["before"][indices,:2])).astype(np.float64)
    # Intermediate C state uses world float32 x,y. Allow two neighboring ULPs,
    # plus the small extra roundoff from two coordinate rotations.
    xy_tol=np.maximum(2e-5,2*np.linalg.norm(spacing,axis=1)+1e-6)
    thresholds=np.stack((np.full(len(real),2e-4),xy_tol,xy_tol,np.full(len(real),2e-5)),axis=1)
    names=("speed_mps","local_x_m","local_y_m","yaw_rad")
    statistics={k:dict(mae=float(pred_error[:,i].mean()),max=float(pred_error[:,i].max()),
                       normalized_mae=float(pred_error[:,i].mean()/max(np.abs(real[:,i]).mean(),1e-8)),
                       acceptable=int((pred_error[:,i]<=thresholds[:,i]).sum()),
                       largest_tolerance=float(thresholds[:,i].max())) for i,k in enumerate(names)}
    values={k:np.asarray([r[k] for r in paths]) for k in ("obs_l2","ego_l2","partner_l2","road_l2","latent_l2","actor_l2")}
    triple={k:dict(mean=float(v.mean()),median=float(np.median(v)),p95=float(np.percentile(v,95)),max=float(v.max()))
            for k,v in values.items()}
    # Predeclared operational tolerance for the same frozen policy's normalized
    # action: 95% should differ by no more than 0.05 in L2 across two controls.
    okay=bool((pred_error<=thresholds).all() and triple["actor_l2"]["p95"]<=.05)
    write_csv(OUT/"results/reconstruction.csv",paths)
    return dict(transitions=len(real),kinematic=statistics,reconstruction=triple,passed=okay,
                actor_l2_p95_max=.05,stable_definition="same native road grid and ordered 31 neighbor IDs; no transition event, reset or goal",
                observation_normalized_rmse=float(np.square(np.concatenate(obs_errors)).mean()**.5))


def main():
    if (OUT/"results/stage0_summary.json").is_file() and CONFIG.is_file():
        return
    if not DATA.is_file():
        collect()
    agent,_=model()
    with np.load(DATA) as file:
        data=dict(file)
    anchors=select(data)
    params,calibration=choose_params(agent,data,anchors)
    if CONFIG.exists() and read(CONFIG)!=params:
        raise RuntimeError("Calibration is frozen and differs from newly computed parameters")
    if not CONFIG.exists():
        dump(CONFIG,params)
    wm=physical(params,agent.device)
    result=reconstruction(agent,data,wm)
    dump(OUT/"results/stage0_summary.json",dict(seed=CALIBRATION_SEED,training_only=True,parameters=params,
         calibration=calibration,**result))
    print(f"Frozen train-only calibration: {params}, native/observer gate={result['passed']}",flush=True)


if __name__ == "__main__":
    main()
