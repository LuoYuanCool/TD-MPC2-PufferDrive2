"""Materialize matched, scenario-disjoint supervised windows from the frozen source."""
from collections import defaultdict
from hashlib import blake2b
from pathlib import Path
import sys
import numpy as np
from stage1_paths import OUT,RESULTS,DATA,SEED,STAGE0,read,save,read_rows,open_snapshot
from association import MATCH,matcher,probe,associations,steps

PHYSISKEYS=("links","speed","position","heading","heading_classic")
FIELDS={"obs":(np.float32,(1121,)),"act":(np.float32,(2,)),"track":(np.int64,(31,)),
        "truth_track":(np.int32,(31,)),"history":(np.float32,(31,4)),"has":(bool,(31,)),
        "target":(np.float32,(31,7)),"delta":(np.float32,(31,4)),"old_speed":(np.float32,(31,)),
        "prior":(np.float32,(31,2)),"prior_yaw":(np.float32,(31,)),"current_has":(bool,(31,)),
        "match":(bool,(31,)),"kind":(np.uint8,(31,)),"valid":(bool,()),
        "ego_has":(bool,()),"ego_prior":(np.float32,(2,))}
FRAME={"obs","track","truth_track"}
STEP=set(FIELDS)-FRAME-{"history","has","ego_has","ego_prior","kind"}


def empty(n,h):
    d={}
    for key,(dt,dims) in FIELDS.items():
        m=(h+1,) if key in FRAME else (h,) if key in STEP else ()
        d[key]=np.zeros((n,*m,*dims),dt)
    d["track"].fill(-1)
    d["truth_track"].fill(-1)
    return d


def unique_ids(pairs,par,episode,first):
    h=len(pairs)
    ids=np.full((h+1,31),-1,dtype=np.int64)
    def birth(t):
        # Hash absolute sequence identity and Hungarian track birth ordinal.
        # Never reseed from the frame's reordered native slot index.
        new=np.flatnonzero((par[t,:,3]>1e-6)&(ids[t]<0))
        for i,slot in enumerate(new):
            value=blake2b(f"{episode}:{first}:{t}:{i}".encode(),digest_size=8).digest()
            ids[t,slot]=int.from_bytes(value,"little") & 0x7fffffff
    birth(0)
    for t,match in enumerate(pairs):
        for j,k in match.items():
            ids[t+1,k]=ids[t,j]
        birth(t+1)
    for t in range(h):
        assert len(set(ids[t,ids[t]>=0]))==(ids[t]>=0).sum()
    return ids


def encode(dest,index,obs,action,motion,n,h,episode,first,*,previous=None,ground=None,kind=None):
    par=probe.partner(obs)
    pairs=[associations(par[t],par[t+1],motion[t])[0] for t in range(n)]
    uid=unique_ids(pairs,par,episode,first)
    d={key:array[index] for key,array in dest.items()}
    d["obs"][:n+1]=obs
    d["act"][:n]=action
    d["track"][:n+1]=uid
    if ground is not None:
        d["truth_track"][:n+1]=ground
        d["kind"][:]=kind
    d["valid"][:n]=True
    if previous is not None:
        x,u,em=previous
        dest["ego_has"][index]=True
        d["ego_prior"][:]=u
        prev=probe.partner(x)
        prev_match=associations(prev,par[0],em)[0]
        for j,k in prev_match.items():
            d["history"][k]=steps(prev[j],par[0,k],em)[1]
            d["has"][k]=True
    past=d["history"].copy()
    has=d["has"].copy()
    # Rollout slots remain in anchor order. At every true step look up that
    # trajectory's current native slot before building a supervised target.
    cursor=np.arange(31)
    active=uid[0]>=0
    for t in range(n):
        if ground is None:
            lut=pairs[t]
        else:
            after={x:j for j,x in enumerate(ground[t+1]) if x>=0}
            lut={j:after[x] for j,x in enumerate(ground[t]) if x in after}
        for j in np.flatnonzero(active):
            cur=cursor[j]
            if cur not in lut:
                active[j]=False
                continue
            nxt=lut[cur]
            p,q=par[t,cur],par[t+1,nxt]
            current,arrival=steps(p,q,motion[t])
            mover=has[j] and abs(p[6])*100<1e-4 and np.linalg.norm(past[j,:2])>TAU
            d["current_has"][t,j]=has[j]
            d["prior"][t,j]=past[j,:2] if mover else (p[6]*10.,0.)
            d["prior_yaw"][t,j]=past[j,2] if mover else 0.
            d["old_speed"][t,j]=p[6]*100.
            d["delta"][t,j]=current
            d["target"][t,j]=q
            d["match"][t,j]=True
            if ground is None:
                assert uid[t+1,nxt]==uid[0,j]
            cursor[j]=nxt
            past[j]=arrival
            has[j]=True


def valid_masks(d):
    base=d["match"] & d["valid"][...,None]
    speed_ok=np.abs(d["delta"][...,3])<=.45
    pos_ok=(np.linalg.norm(d["delta"][...,:2],axis=-1)<=4.) & (
        np.linalg.norm(d["delta"][...,:2]-d["prior"],axis=-1)<=2.)
    yaw_ok=np.abs(d["delta"][...,2])<=1.2
    final=base & speed_ok & pos_ok & yaw_ok
    return base,speed_ok,pos_ok,yaw_ok,final


def quant(x):
    x=np.asarray(x)
    keys=("p50","p90","p95","p99","max")
    return dict(n=len(x),**dict(zip(keys,map(float,np.percentile(x,[50,90,95,99,100]))))) if len(x) else dict(n=0,**{k:None for k in keys})


def stats(d):
    base,speed,pos,yaw,final=valid_masks(d)
    initial=d["obs"][:,0,8:225].reshape(-1,31,7)[...,3]>1e-6
    candidates=initial[:,None,:] & d["valid"][...,None]
    masks=(candidates,base,base&speed,base&speed&pos,final)
    counts={}; h=d["valid"].shape[1]
    for k in range(h):
        counts[str(k+1)]={a:int(b[:,k].sum()) for a,b in zip(
            ("anchor_tracks_at_live_step","hungarian_chain","after_speed","after_position","after_heading"),masks,strict=True)}
    return counts


def persist(name,d,metadata):
    folder=DATA/name
    folder.mkdir(exist_ok=True)
    for key,a in d.items():
        np.save(folder/f"{key}.npy",a,allow_pickle=False)
    save(folder/"manifest.json",metadata)


def load_cache(name):
    folder=DATA/name
    return {key:np.load(folder/f"{key}.npy",mmap_mode="r") for key in FIELDS}


def draw(sampler,rows,limit,seed):
    allowed={int(row["episode_id"]):row for row in rows}
    ep=np.asarray([i for i in sampler.eligible if int(sampler.eid[i]) in allowed])
    rng=np.random.default_rng(seed)
    by_scene=defaultdict(list)
    for i in ep:
        by_scene[allowed[int(sampler.eid[i])]["scenario_id"]].append(i)
    keys=set()
    selected=[]
    def append(i,j):
        if (i,j) not in keys:
            keys.add((i,j))
            selected.append((i,j))
    # Ensure every eligible scene is represented once in the fixed sample.
    for scene,items in sorted(by_scene.items()):
        i=int(rng.choice(items))
        append(i,int(rng.integers(sampler.kept[i],sampler.end[i]-1)))
    while len(selected)<limit:
        chosen=rng.choice(ep,size=min(2048,limit-len(selected)))
        offsets=rng.integers(sampler.count[chosen])+sampler.kept[chosen]
        for i,j in zip(chosen,offsets,strict=True):append(int(i),int(j))
    rng.shuffle(selected)
    return selected,allowed


def replay(name,saved,h,n,seed):
    sys.path.insert(0,str(STAGE0))
    from replay_audit import EpisodeSequenceSampler
    s=EpisodeSequenceSampler.from_state(saved,1)
    selected,allowed=draw(s,read_rows(DATA/f"{name}_episodes.csv"),n,seed)
    d=empty(n,h)
    metadata=[]
    for j,(i,r) in enumerate(selected):
        end=min(r+h+1,s.end[i])
        p=np.arange(r,end)%s.capacity
        obs=s.a["obs"][p]
        action=s.a["action"][p[1:]]
        nstep=len(p)-1
        moves=[matcher.ego_replay(obs[t],action[t]) for t in range(nstep)]
        prev=None
        if r-1>=s.kept[i]:
            x=s.a["obs"][(r-1)%s.capacity]
            u=s.a["action"][p[0]]
            prev=(x,u,matcher.ego_replay(x,u))
        episode=int(s.eid[i])
        encode(d,j,obs,action,moves,nstep,h,episode,r,previous=prev)
        metadata.append(dict(episode_id=episode,scenario_id=allowed[episode]["scenario_id"],anchor=r,nstep=nstep))
        if (j+1)%4096==0:
            print(f"{name}: {j+1}/{n} frozen matched windows",flush=True)
    summary=dict(sequences=n,scenarios=len({x["scenario_id"] for x in metadata}),legal_horizon={k:int(d["valid"][:,k-1].sum()) for k in range(1,h+1)},
                 filtering=stats(d),anchor_ego_history=probe.rate(d["ego_has"].sum(),n),windows=metadata)
    persist(name,d,summary)
    return d,summary


def native_probe():
    data=probe.probe_data()
    next(data)
    groups=[(row,d) for row,d in data if row["scenario_id"] in set(MATCH["holdout_scenarios"])]
    n=sum(probe.valid_steps(d).sum() for _,d in groups)
    h=5
    out=empty(n,h)
    j=0
    labels={"vehicle":1,"pedestrian":2,"cyclist":3,"expert_static":4,"static":6}
    metadata=[]
    for row,d in groups:
        valid=probe.valid_steps(d)
        for t in np.flatnonzero(valid):
            k=1
            while k<h and t+k<len(valid) and valid[t+k]:
                k+=1
            xs=d["obs"][t:t+k+1]
            ms=[matcher.ego_truth(d["world"][z,0],d["world"][z+1,0]) for z in range(t,t+k)]
            prev=None
            if t and valid[t-1]:
                old_obs,old_action=d["obs"][t-1],d["action"][t-1]
                prev=(old_obs,old_action,matcher.ego_replay(old_obs,old_action))
            kind=np.zeros(31,np.uint8)
            cur,nxt=probe.worlds(d,t),probe.worlds(d,t+1)
            for uid,slot in probe.seen(d,t).items():
                a,b=cur[uid],nxt.get(uid)
                kind[slot]=labels[probe.group(a)]
                if kind[slot]==4 and b is not None and b[4] and np.linalg.norm(a[9:11]-b[9:11])>.01:
                    kind[slot]=5
            encode(out,j,xs,d["action"][t:t+k],ms,k,h,row["scenario_id"],int(t),previous=prev,
                   ground=d["slot"][t:t+k+1],kind=kind)
            metadata.append(dict(scenario_id=row["scenario_id"],anchor=int(t),nstep=k))
            j+=1
    assert j==n
    summary=dict(sequences=j,scenarios=len(groups),scenarios_with_valid_steps=len({x["scenario_id"] for x in metadata}),
                 legal_horizon={k:int(out["valid"][:,k-1].sum()) for k in range(1,h+1)},
                 groups={str(v):k for k,v in labels.items()}|{"5":"moving_expert_static","4":"stationary_expert_static"},
                 windows=metadata)
    persist("probe",out,summary)
    return summary


def bounds(d):
    _,_,_,_,okay=valid_masks(d)
    mover=(d["current_has"] & (np.abs(d["old_speed"])<1e-4) & (np.linalg.norm(d["prior"],axis=-1)>TAU))
    keep=okay&mover
    prior=d["prior"][keep]
    py=d["prior_yaw"][keep]
    target=d["delta"][keep]
    assert len(target)>100
    residual=target[...,:2]-prior
    dyaw=target[...,2]-py
    dyaw=np.arctan2(np.sin(dyaw),np.cos(dyaw))
    pos=quant(np.abs(residual).max(-1))
    ang=quant(np.abs(dyaw))
    stop=quant(np.abs(prior).max(-1))
    stop_yaw=quant(np.abs(py))
    r=1.05*max(pos["p99"],stop["p99"])
    psi=1.05*max(ang["p99"],stop_yaw["p99"])
    assert r>0 and psi>0
    row=dict(r_max=r,psi_max=psi,used_split="train only",n=int(len(target)),tau_move=TAU,
             residual_position_inf_m=pos,residual_position_l2_m=quant(np.linalg.norm(residual,axis=-1)),
             residual_yaw_abs_rad=ang,stopping_required_position_inf=stop,zero_heading_required_yaw=stop_yaw,
             residual_above_bound=probe.rate((np.abs(residual).max(-1)>r).sum(),len(target)),
             yaw_above_bound=probe.rate((np.abs(dyaw)>psi).sum(),len(target)),
             stop_expressible=probe.rate((np.abs(prior).max(-1)<=r).sum(),len(target)),
             zero_yaw_expressible=probe.rate((np.abs(py)<=psi).sum(),len(target)))
    save(OUT/"configs/frozen_residual_bounds.json",row)
    print(f"Training-only frozen bounds r_max={r:.6f}, psi_max={psi:.6f}, n={len(target)}",flush=True)
    return row


TAU=None

def main():
    global TAU
    assert read(RESULTS/"gate1_1_audit.json")["status"]=="PASS"
    TAU=read(OUT/"configs/frozen_tau.json")["tau_move"]
    protocol=read(OUT/"configs/protocol.json")
    saved=open_snapshot()
    d,t=replay("train",saved,3,protocol["train_max_windows"],SEED)
    r=bounds(d)
    del d
    _,v=replay("holdout",saved,5,protocol["replay_holdout_max_windows"],SEED+1)
    p=native_probe()
    save(RESULTS/"gate1_2_dataset.json",dict(train={k:v for k,v in t.items() if k!="windows"},
        replay_holdout={k:w for k,w in v.items() if k!="windows"},
        probe_holdout={k:w for k,w in p.items() if k!="windows"},bounds=r))


if __name__=="__main__":
    main()
