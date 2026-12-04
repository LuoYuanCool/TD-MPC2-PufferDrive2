"""Read final-round candidates from logged states, then run exactly 16 native forks per anchor."""
from collections import defaultdict
from stage_common import *
from event_windows import windows
from diagnostic_io import make_env,rng_copy
from branch_probes import capture,restore

TAGS=("collision","offroad")
METHODS=("original","q0","q02","oracle")


def ranks(values):
    x=np.asarray(values);u,inv,counts=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts-1)*.5)[inv]


def spearman(x,y):
    a,b=ranks(x),ranks(y)
    if np.ptp(a)==0 or np.ptp(b)==0:return None
    return float(np.corrcoef(a,b)[0,1])


def flip_table():
    past=scene_table(DDR/"per_scene_10m_mppi.csv");now=scene_table(OLD/"replay_scenes.csv")
    pairs={k:[] for k in ("both","neither","archive_only","replay_only")}
    flips=[]
    for m in IDS:
        a,b=past[m],now[m]
        assert all(a[k]==b[k] for k in ("scenario_id","target_track_id","target_entity_index","start_goal_distance"))
        if float(a["start_goal_distance"])<2:continue
        x,y=clean(a),clean(b)
        key=("both" if x and y else "archive_only" if x else "replay_only" if y else "neither")
        pairs[key].append(a["scenario_id"])
        if x!=y:
            flags3=lambda row:tuple(int(flags(row[k])) for k in ("success","collision_rate","offroad_rate"))
            flips.append(dict(map_id=m,scenario_id=a["scenario_id"],target_track_id=int(a["target_track_id"]),
                  direction=key,historical=flags3(a),replay=flags3(b)))
    assert len(pairs["both"])+len(pairs["archive_only"])==47 and len(pairs["both"])+len(pairs["replay_only"])==41
    atomic_csv(RAW/"scene_flips.csv",flips)
    return dict(n=224,counts={k:len(v) for k,v in pairs.items()},flip_flags=["arrived","collision","offroad"],
                changed=flips,attribution="Matched target, initial distance and seed. The archive has episode outcomes, not per-step random draws/candidate banks; the two end-to-end runs alone cannot identify CUDA Graph versus numerical or MPPI sampling effects.")


def anchors():
    by_tag={k:[] for k in TAGS}
    for off in range(0,256,GROUP):
        d=read_group(off)
        for lane,mid in enumerate(d["map_id"]):
            n=int(d["length"][lane])
            ev=d["collision"][lane,:n].astype(int)+2*d["offroad"][lane,:n].astype(int)
            danger,_=windows(ev,d["goal"][lane,:n])
            for k in TAGS:
                for t in np.flatnonzero((danger[k]>0)&(d["obs"][lane,:n,2]>=0)):
                    by_tag[k].append(dict(tag=k,offset=off,lane=lane,map_id=int(mid),t=int(t),lead=int(danger[k][t])))
    rng=np.random.default_rng(SEED)
    selected=[]
    for k in TAGS:
        selected.extend(by_tag[k][i] for i in np.sort(rng.choice(len(by_tag[k]),50,replace=False)))
    assert len(set((r["map_id"],r["t"]) for r in selected))==100
    for i,r in enumerate(selected):r["state_id"]=i
    return selected,{k:len(v) for k,v in by_tag.items()}


def representatives(seq,scores,dppo,db,rng):
    ids=[];tags=[];keys=set()
    def take(pool,count,tag):
        start=len(ids)
        for i in pool:
            trajectory=seq[i]
            key=np.where(trajectory==0,np.float32(0),trajectory).tobytes()
            if key in keys:continue
            keys.add(key);ids.append(int(i));tags.append(tag)
            if len(ids)==start+count:return
        raise RuntimeError(f"Insufficient unique plans for {tag}")
    take(np.argsort(-scores,kind="stable"),4,"top_score")
    prior_order=rng.permutation(24)
    # Prefer four different prior trajectories. If the frozen Actor produces aliases,
    # keep four distinct prior IDs and link them to their identical simulated controls.
    prior_requests=[]
    for i in prior_order:
        key=np.where(seq[i]==0,np.float32(0),seq[i]).tobytes()
        if key in keys:continue
        keys.add(key);ids.append(int(i));tags.append("actor_prior");prior_requests.append(int(i))
        if len(prior_requests)==4:break
    available=len(prior_requests)
    prior_requests.extend(int(i) for i in prior_order if i not in prior_requests)
    prior_requests=prior_requests[:4]
    take(np.argsort(dppo,kind="stable"),2,"closest_ppo")
    take(np.argsort(db,kind="stable"),2,"closest_brake")
    take(rng.permutation(len(seq)),4,"random")
    if available<4:take(rng.permutation(len(seq)),4-available,"unique_backfill")
    aliases=[next(j for j in ids if np.array_equal(seq[i],seq[j])) for i in prior_requests]
    return ids,tags,prior_requests,aliases,available


@torch.no_grad()
def export_banks(agent,states):
    obs=FinalRound(agent,full=True)
    bankdata={};cover=[]
    rng=np.random.default_rng(SEED+1)
    indexed=defaultdict(lambda:defaultdict(list))
    for s in states:indexed[s["offset"]][s["t"]].append(s)
    for off,ticks in sorted(indexed.items()):
        d=read_group(off)
        for t,selected in sorted(ticks.items()):
            torch.manual_seed(SEED+off*1000+t)
            a,_,picked,_=obs(*block_inputs(d,t))
            lanes=[s["lane"] for s in selected]
            np.testing.assert_array_equal(array(picked)[lanes],d["plan"][lanes,t])
            for s in selected:
                lane=s["lane"];key=s["state_id"]
                plan=array(obs.bank[lane]);j=array(obs.J[lane]);boot=array(obs.terminal_boot[lane])
                ref=d["ppo"][lane,t];br=np.array([-1,d["mppi"][lane,t,1]],np.float32)
                dp=np.linalg.norm(plan[:,0]-ref,axis=1);db=np.linalg.norm(plan[:,0]-br,axis=1)
                idx,tags,prior_requests,aliases,available=representatives(plan,j,dp,db,rng)
                rank=(ranks(-j)-1)/511
                c=dict(**s,distinct_prior_after_top4=available,prior_backfill=4-available,actor_median_rank_percent=float(100*np.median(rank[:24])))
                for name,dist in (("ppo",dp),("brake",db)):
                    c.update({name+"_min":float(dist.min()),name+"_within_025":float((dist<.25).mean()),
                              name+"_within_05":float((dist<.5).mean())})
                cover.append(c)
                bankdata[key]=dict(seq=plan,J=j,boot=boot,alive=array(obs.all_alive[lane]),indices=idx,tags=tags,
                                  requested_prior_ids=prior_requests,prior_simulated_as=aliases,distinct_prior_after_top4=available,selected=int(obs.chosen_idx[lane]),ppo=ref,brake=br,actor_percentiles=100*rank[:24])
    order=[bankdata[i] for i in range(len(states))]
    np.savez_compressed(RAW/"final_512_candidates.npz",**{k:np.stack([r[k] for r in order]) for k in order[0]},
                        actor_prior=np.arange(512)<24)
    atomic_csv(RAW/"coverage_per_state.csv",sorted(cover,key=lambda s:s["state_id"]))
    # Full candidate export above makes no environment calls.
    return bankdata,cover,indexed,obs.plain


@torch.no_grad()
def branch(agent,bankdata,indexed,baseline):
    agent.batch_plan=baseline
    records=[];background=None;prefix_err=0.
    for off,ticks in sorted(indexed.items()):
        d=read_group(off);ids=d["map_id"].tolist()
        rng_copy(d["setup_rng"].tobytes())
        origin=make_env(agent,ids,background);background=origin.network
        before=rng_copy();fork=make_env(agent,ids,background);rng_copy(before)
        try:
            for t in range(max(ticks)+1):
                alive=t<d["length"]
                prefix_err=max(prefix_err,float(np.max(np.abs(origin.obs[alive]-d["obs"][alive,t]))))
                if prefix_err>1e-6:raise ValueError("Native prefix changed")
                if t in ticks:
                    selected=ticks[t];lanes=[s["lane"] for s in selected]
                    snap=capture(origin)
                    for k in range(16):
                        restore(fork,snap)
                        active=np.zeros(GROUP,bool);active[lanes]=True
                        warm=torch.as_tensor(d["warm_after"][:,t].transpose(1,0,2).copy(),device="cuda")
                        seq=np.zeros((3,GROUP,2),np.float32)
                        for s in selected:
                            b=bankdata[s["state_id"]];ci=b["indices"][k]
                            seq[:,s["lane"]]=b["seq"][ci]
                        ret=np.zeros(GROUP);col=np.zeros(GROUP,bool);road=col.copy();steps=np.zeros(GROUP,int)
                        for h in range(min(5,origin.max_steps-t)):
                            if h:
                                torch.manual_seed(SEED+off*1000+t+h)
                                actions=agent.act_batch(fork.obs,np.zeros(GROUP,bool),evaluation=True,previous=warm)
                            if h<3:actions=seq[h]
                            _,r,te,tr=fork.step(actions,active)
                            ret[active]+=.95**h*r[active].astype(float);steps+=active
                            col|=active&(fork.stats["event"]==1);road|=active&(fork.stats["event"]==2)
                            active&=~(te|tr)
                            if not active.any():break
                        for s in selected:
                            lane=s["lane"];b=bankdata[s["state_id"]];ci=b["indices"][k]
                            j=float(b["J"][ci]);boot=float(b["boot"][ci])
                            records.append(dict(**s,candidate=ci,group=b["tags"][k],actor_prior=ci<24,
                                actual_chosen=ci==b["selected"],original=j,q0=j-boot,q02=j-.8*boot,
                                oracle=float(ret[lane]),steps=int(steps[lane]),incident=bool(col[lane] or road[lane]),
                                collision=bool(col[lane]),offroad=bool(road[lane])))
                    rng_copy(snap["libc"])
                if t<max(ticks):
                    _,rewards,_,_=origin.step(d["mppi"][:,t],alive)
                    np.testing.assert_array_equal(rewards[alive],d["r_ddr"][alive,t])
        finally:
            fork.close();origin.close()
        print(f"Candidate forks {len(records)}/1600",flush=True)
    assert len(records)==1600 and len(set((r["state_id"],r["candidate"]) for r in records))==1600
    atomic_csv(RAW/"candidate_branches.csv",records)
    return records,prefix_err


def summarize(states,bank,coverage,records):
    cover={};out={}
    for tag in TAGS:
        cs=[r for r in coverage if r["tag"]==tag]
        cover[tag]={k:float(np.mean([r[k] for r in cs])) for k in cs[0] if k.startswith(("ppo_","brake_"))}
        for action in ("ppo","brake"):
            for threshold,key in ((.25,"025"),(.5,"05")):
                cover[tag][action+"_states_within_"+key]=sum(r[action+"_min"]<threshold for r in cs)
        cover[tag]["states_needing_prior_backfill"]=sum(r["prior_backfill"]>0 for r in cs)
        cover[tag]["total_unique_backfill"]=sum(r["prior_backfill"] for r in cs)
        cover[tag]["actor_median_rank_percent"]=float(np.median(np.concatenate([bank[s["state_id"]]["actor_percentiles"] for s in cs])))
        cover[tag]["actor_mean_state_median_rank_percent"]=float(np.mean([r["actor_median_rank_percent"] for r in cs]))
        stat={}
        for key in METHODS:
            G=[];incident=[];sp=[];gaps=[];nties=0
            for state in (s for s in states if s["tag"]==tag):
                rows=sorted((r for r in records if r["state_id"]==state["state_id"]),key=lambda r:r["candidate"])
                scores=np.array([r[key] for r in rows]);true=np.array([r["oracle"] for r in rows])
                best=int(np.argmax(scores))
                nties+=int(np.sum(scores==scores[best])>1)
                G.append(true[best]);incident.append(rows[best]["incident"]);gaps.append(true.max()-true[best])
                corr=spearman(scores,true)
                if corr is not None:sp.append(corr)
            stat[key]=dict(states=len(G),top1_true_G5=float(np.mean(G)),incident_rate=float(np.mean(incident)),
                top1_incidents=int(sum(incident)),mean_state_spearman=float(np.mean(sp)) if sp else None,rankable_states=len(sp),
                top1_ties=nties,regret_within_16=float(np.mean(gaps)))
        out[tag]=stat
    return cover,out


def main():
    assert (ROOT/"latent.json").is_file()
    flips=flip_table()
    states,pools=anchors();atomic_csv(RAW/"oracle_states.csv",states)
    agent=make_agent()
    bank,cover,indexed,plain=export_banks(agent,states)
    rec,prefix=branch(agent,bank,indexed,plain)
    coverage,top=summarize(states,bank,cover,rec)
    oracle=dict(coverage=coverage,top1=top,flips=flips,eligible_states=pools,branches=len(rec),seed=SEED,
        max_prefix_obs_error=prefix,prior_candidates=24,gaussian_candidates=488,bank_size=512,representatives=16,
        ranking="0th percentile = highest predicted J; median over all 24 prior ranks across each stratum, mean of per-state distance minima and candidate proportions. Equal scores take midranks.",
        selection="Unique entire 3x2 sequences. Top4, four prior IDs, favoring distinct plans; exact aliases refer to the same simulated sequence; missing distinct slots are supplemented by unused uniformly sampled sequences, two nearest each reference, four random remaining. Top-1 score ties choose lowest original candidate index. Oracle is the best of these 16 by actual discounted DDR only.",
        continuation="Three forced candidate actions, followed by original MPPI at ticks 4/5. Same evaluation lane/tick RNG across alternatives; shadow replanning at ticks 2/3 maintains time-aligned warm start. Stop on true termination or time limit. Background frozen deterministic PPO throughout.")
    atomic_json(ROOT/"oracle.json",oracle)
    atomic_json(ROOT/"stage2_probes.json",dict(latent=read(ROOT/"latent.json"),oracle=oracle))
    print("Stage 2 complete",flush=True)

if __name__=="__main__":
    main()
