"""Create fixed paired interventions, without accessing any C branch outcomes."""
from collections import Counter
import argparse
import numpy as np
import torch
from setup4 import OUT,RESULTS,DATA,ARCHIVES,HORIZONS,MAIN,SEED,read,save,agent_and_partner
from objective4 import FrozenBellman,METHODS
from engineering41 import dev_inputs,inputs,tensor_input,quant
from native4_helpers import io,anchor_input,anchors_by_offset,file_at


def holdout_data(dev):
    from differentiate import geometry
    layout=dict(ego_features=8,max_partner_objects=31,partner_features=7,road_features=7)
    forbidden={r["scenario_id"] for r in dev}
    outside=[]
    excluded=Counter()
    strata=("pre_collision","pre_offroad","near_lead","near_edge","normal","other_outside_goal")
    for file in ARCHIVES:
        offset=int(file.stem.rsplit("-",1)[1])
        with np.load(file) as d:
            for i,n in enumerate(d["length"]):
                scene=str(d["scenario_id"][i])
                if d["start"][i]<2:
                    excluded["starts_inside_2m"]+=1
                    continue
                if scene in forbidden:
                    excluded["development_scene"]+=1
                    continue
                if n<3:
                    excluded["fewer_than_3_archived_transitions"]+=1
                    continue
                obs=d["obs"][i,:n]
                event=d["event"][i,:n]
                lead,edge=geometry(obs,layout)
                by_stratum={k:[] for k in strata}
                for t in range(int(n)-2):
                    if obs[t,6] or obs[t,2]<0 or np.linalg.norm(obs[t,:2])*200.<2.:
                        continue
                    urgent=event[t:t+3]
                    was_unsafe=bool(t and event[t-1])
                    if urgent.any() and not was_unsafe:
                        kind="pre_collision" if urgent[np.flatnonzero(urgent)[0]]==1 else "pre_offroad"
                    elif lead[t]<12 and not was_unsafe:
                        kind="near_lead"
                    elif edge[t]<2.5 and not was_unsafe:
                        kind="near_edge"
                    elif not event.any() and lead[t]>=15 and edge[t]>=3 and obs[t,2]>.015:
                        kind="normal"
                    else:
                        kind="other_outside_goal"
                    by_stratum[kind].append(t)
                possible=next(((k,t[0]) for k,t in by_stratum.items() if t),None)
                if possible is None:
                    excluded["no_nonterminal_forward_active_anchor"]+=1
                    continue
                k,t=possible
                outside.append(dict(state_id=len(outside),offset=offset,lane=i,tick=t,stratum=k,scenario_id=scene,
                    target_track_id=int(d["track_id"][i]),start_distance_m=float(d["start"][i])))
    unique={r["scenario_id"] for r in outside}
    assert len(outside)==len(unique) and not (forbidden&unique)
    assert sum(excluded.values())+len(outside)==256
    joined=[]
    for offset,items in anchors_by_offset(outside).items():
        with np.load(file_at(offset)) as f:
            joined.append(anchor_input(f,items,3))
    data={name:np.concatenate([t[name] for t in joined]) for name in joined[0]}
    return data,outside,dict(n=len(outside),excluded=dict(excluded),
           strata=dict(Counter(r["stratum"] for r in outside)),overlap_dev=0,
           name="场景级原生 C 干预留出确认集",
           historical_exposure="Fixed validation and historical trajectory/selection exposure is possible; no Step 4 intervention/development scene overlap.")


def clip_match(base,g,start,d):
    """Match both side radii across feasible methods only. Keep all ITT rows."""
    n=np.linalg.norm(g.reshape(*g.shape[:2],-1),axis=-1)
    active=n>d["near_zero_gradient"]
    u=np.divide(g,np.maximum(n[...,None,None],1e-30))
    raw=np.stack((base+d["nominal_perturbation_l2"]*u,base-d["nominal_perturbation_l2"]*u))
    bounded=np.clip(raw,-1,1)
    displaced=bounded-base
    reach=np.linalg.norm(displaced.reshape(2,*g.shape[:2],-1),axis=-1)
    ok=active&(reach.min(0)>=d["nominal_perturbation_l2"]*d["minimum_fraction_executable_radius"])&start[None]
    minreach=np.min(np.where(ok,reach,np.inf),axis=1)
    minreach=np.where(np.isfinite(minreach),minreach,0.)
    scales=np.where(ok[None],minreach[:,None]/np.maximum(reach,1e-30),0.)
    action=np.asarray(base+scales[...,None,None]*displaced,dtype=np.float32)
    achieved=np.linalg.norm((action-base).reshape(2,*g.shape[:2],-1),axis=-1)
    assert np.max(abs(achieved-minreach[:,None]*ok[None]))<1e-6
    return action,dict(norm=n,nonzero=active,executable=ok,clipped=(raw!=bounded).any(axis=(0,-1,-2)),
                        plus_radius=achieved[0],minus_radius=achieved[1],box_blocked=active&~ok&start[None])


def native_modes(phase):
    allm=tuple(METHODS) if phase=="dev80" else (*MAIN,"implicit_full","B_phys")
    res=[]
    for n in allm:
        directions=METHODS[n][3]
        # Joint is its own main method for C-RC / D-RC, not a fourth
        # implicit benchmark direction. Implicit reports R and C separately.
        if n=="implicit_full":
            directions=("reward","cost")
        res.extend((n,chan) for chan in directions)
    return res


def direction_grad(bell,b,h,modes,old_pairs=None):
    g={}
    a=b["base"][:,:h].detach().requires_grad_()
    for ptype in ("P0","P1","implicit"):
        candidates=[(name,chan) for name,chan in modes if METHODS[name][0]==ptype]
        path=bell.roll(ptype,b["x"],h,actions=a,proxy=any(name in ("B_phys","GeoRisk + Q_C","smooth_reward + Q")
                         for name,_ in candidates),**inputs(b))
        out=bell.bellman(path)
        for m,ch in candidates:
            val=bell.returns(out,m,ch)
            grad=torch.autograd.grad(val.sum(),a,retain_graph=True,allow_unused=True)[0]
            assert grad is not None and torch.isfinite(grad).all()
            g[m,ch]=grad.detach().cpu().numpy()
        # For the old two-head comparator only alter the reward terminal read;
        # cost heads remain all 5. No extra C intervention is run.
        if ptype=="implicit" and old_pairs is not None:
            vp=bell.bellman(path,pair=old_pairs)
            value=bell.returns(vp,"implicit_full","reward")
            old=torch.autograd.grad(value.sum(),a,retain_graph=False)[0].detach().cpu().numpy()
    return g,old if old_pairs is not None else None


def create(phase):
    if phase=="dev80":
        data,rows=dev_inputs()
        cohort=dict(n=len(rows),strata=dict(Counter(x["stratum"] for x in rows)))
    else:
        assert (OUT/"configs/frozen_step4_gates.json").exists()
        hold_config=read(OUT/"configs/frozen_step4_gates.json")
        assert hold_config["frozen_before_holdout"]
        assert not (RESULTS/"step4_3_holdout_summary.json").exists()
        data,rows,cohort=holdout_data(io.read_anchors())
    d=read(OUT/"configs/design.json")
    agent,net,_,_=agent_and_partner()
    bell=FrozenBellman(agent,net)
    b=tensor_input(data)
    base_modes=native_modes(phase)
    active=bell.phys.active(b["x"]).cpu().numpy()
    neigh=b["x"][:,8:225].unflatten(-1,(31,7))
    _,_,mover=net.initial(b["x"],b["hist"],b["has"],torch.zeros_like(b["has"]))
    moving_scene=((neigh[...,3]>1e-6)&((neigh[...,6].abs()>.0025)|mover)).any(-1).cpu().numpy()
    for i,r in enumerate(rows):
        r["active_start"]=bool(active[i])
        r["active_moving_neighbor"]=bool(moving_scene[i])
    dest=DATA/phase
    dest.mkdir(exist_ok=True)
    exact_h=HORIZONS if phase=="dev80" else (3,)
    shape_notes={}
    compliance={}
    for h in exact_h:
        fixed=torch.as_tensor([[r["q_head_0"],r["q_head_1"]] for r in rows],device="cuda") if phase=="dev80" else None
        analytic,old=direction_grad(bell,b,h,base_modes,fixed)
        mode_order=base_modes+[(f"random_{r+1}","random") for r in range(8)]
        vectors=[analytic[m] for m in base_modes]
        for k in range(8):
            vectors.append(np.stack([np.random.default_rng(SEED+71*r["state_id"]+997*h+ 33013*k)
                          .standard_normal((h,2)).astype(np.float32) for r in rows]))
        v=np.stack(vectors)
        base=data["base"][:,:h]
        pert,diag=clip_match(base,v,active,d)
        np.savez(dest/f"h{h}.npz",base=base,action=pert,directions=v,
                 names=np.array([x[0] for x in mode_order]),channels=np.array([x[1] for x in mode_order]),**diag)
        shape_notes[h]=list(pert.shape)
        if old is not None:
            five=analytic["implicit_full","reward"]
            n0=np.linalg.norm(five.reshape(len(five),-1),axis=-1)
            n1=np.linalg.norm(old.reshape(len(old),-1),axis=-1)
            valid=(n0*n1)>1e-20
            cs=(five*old).sum((1,2))[valid]/(n0[valid]*n1[valid])
            compliance[h]=dict(two_vs_five_reward_gradient_cosine=quant(cs),
                               five_gradient_norms=quant(n0),fixed_pair_gradient_norms=quant(n1),n=int(valid.sum()))
    save(dest/"plan.json",dict(cohort=cohort,anchors=rows,horizons=exact_h,shape_by_horizon=shape_notes,
                               historical_fixed_two_head=compliance,active=int(active.sum()),
                               active_moving_neighbor=int(moving_scene.sum()),
                               random_directions=8))
    print(f"{phase} frozen {len(rows)} scenarios, {int(active.sum())} active, {len(base_modes)+8} method-directions.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("dev80","holdout"))
    create(p.parse_args().phase)
