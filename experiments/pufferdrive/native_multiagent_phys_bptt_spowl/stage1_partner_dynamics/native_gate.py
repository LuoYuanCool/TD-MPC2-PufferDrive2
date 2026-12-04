"""Run the original 80-anchor native C protocol with a frozen offline Pareto selection."""
from collections import defaultdict
import csv
import sys
import time
import numpy as np
import torch

from stage1_paths import OUT,PHYS,RESULTS,CHECKPOINT,read,save,open_snapshot,phys_params
from association import associations,probe,matcher,steps
from gray_rollout import PartnerRollout
from evaluate_offline import checkpoint

CHANNELS=("reward","cost")
HORIZONS=(1,3,5)
NBOOT=20000


def prefix(env,data,anchors):
    from mixed_env import rng_copy
    from simulate import capture
    max_tick=max(r["tick"] for r in anchors)
    tracker={}
    old_obs={}
    old_motion={}
    replay_error=0.
    reward_error=0.
    motion_error=0.
    rng_copy(data["rng_after"].tobytes())
    for tick in range(max_tick+1):
        active=tick<data["length"]
        replay_error=max(replay_error,float(np.max(abs(env.obs[active]-data["obs"][active,tick]))))
        assert replay_error<=1e-5
        at=[r for r in anchors if r["tick"] in (tick,tick+1)]
        if at:
            lanes=[r["lane"] for r in at]
            motion,_=env.measure(lanes)
        for r in sorted(at,key=lambda r:r["state_id"]):
            lane=r["lane"]
            if r["tick"]==tick+1:
                old_obs[lane]=env.obs[lane].copy()
                old_motion[lane]=motion[lane].copy()
                continue
            assert env.identity(lane)["scenario_id"]==r["scenario_id"]
            assert env.identity(lane)["target_track_id"]==r["target_track_id"]
            h=np.zeros((31,4),np.float32)
            mask=np.zeros(31,bool)
            if tick>0:
                prev=old_motion[lane]
                curr=motion[lane]
                true_motion=matcher.rotate(curr[:2].astype(np.float64)-prev[:2],-float(prev[2])),float(curr[2]-prev[2])
                em=matcher.ego_replay(old_obs[lane],data["action"][lane,tick-1])
                motion_error=max(motion_error,float(np.linalg.norm(em[0]-true_motion[0])))
                p,q=probe.partner(old_obs[lane]),probe.partner(env.obs[lane])
                for j,k in associations(p,q,em)[0].items():
                    h[k]=steps(p[j],q[k],em)[1]
                    mask[k]=True
            tracker[lane]=(capture(env,lane),h,mask)
        if tick==max_tick:
            break
        _,reward,term,trunc=env.step(data["action"][:,tick],active)
        reward_error=max(reward_error,float(np.max(abs(reward[active]-data["reward"][active,tick]))))
        assert reward_error<=1e-6
        assert np.array_equal(env.stats["event"][active],data["event"][active,tick])
        assert np.array_equal(term[active],data["term"][active,tick])
        assert np.array_equal(trunc[active],data["trunc"][active,tick])
    assert len(tracker)==len(anchors)
    return tracker,replay_error,reward_error,motion_error


def implicit_short(agent,obs,action,h):
    from differentiate import local
    z=agent.model.encode(obs,None).detach()
    alive=torch.ones_like(obs[:,0],dtype=torch.bool)
    reward=torch.zeros_like(obs[:,0])
    cost=torch.zeros_like(reward)
    for t in range(h):
        a=action[:,t]
        r,c=local(agent,z,a)
        reward=reward+agent.discount**t*torch.where(alive,r,0.)
        cost=cost-agent.cost_discount**t*torch.where(alive,c,0.)
        z=agent.model.next(z,a,None)
        alive=alive&(agent.model.termination(z,None).detach().squeeze(-1)<=.5)
    return torch.stack((reward,cost),-1)


def get_gradients(agent,x,base,ego_prior,ego_has,wms):
    h=base.shape[1]
    results={}
    for name in (*wms,"implicit_short"):
        a=base.detach().requires_grad_()
        if name=="implicit_short":
            val=implicit_short(agent,x,a,h)
        else:
            r,g=wms[name].rollout(x,h,gamma=agent.discount,actions=a.transpose(0,1),
                                    previous=ego_prior,history=ego_has)
            val=torch.stack((r,-g),dim=-1)
        results[name]=np.stack([torch.autograd.grad(val[:,k].sum(),a,retain_graph=k==0)[0].cpu().numpy() for k in range(2)])
    return results


@torch.no_grad()
def modeled(agent,wm,x,seq,prior,history):
    s=torch.tensor(seq,device=agent.device)
    if wm is None:
        return implicit_short(agent,x,s,seq.shape[1]).cpu().numpy()
    r,g=wm.rollout(x,seq.shape[1],gamma=agent.discount,actions=s.transpose(0,1),previous=prior,history=history)
    return torch.stack((r,-g),-1).cpu().numpy()


def block(agent,env,anchors,data,models,settings):
    from mixed_env import rng_copy
    from gradient_gate import FIELDS,setup_observations,native,reference_gradient,cosine,matched,as_number
    tracker,obs_error,rew_error,motion_error=prefix(env,data,anchors)
    snapshots={k:v[0] for k,v in tracker.items()}
    by_lane={r["lane"]:r for r in anchors}
    rows=[by_lane[i] for i in snapshots]
    obs,acts,prior,has,_=setup_observations(rows,data)
    assert np.array_equal(obs,np.stack([s["obs"] for s in snapshots.values()]))
    tensor=lambda y:torch.as_tensor(y,device=agent.device)
    x,iprior,ihas=map(tensor,(obs,prior,has))
    ph=tensor(np.stack([v[1] for v in tracker.values()]))
    mh=tensor(np.stack([v[2] for v in tracker.values()]))
    starting=agent.physical.active(x).cpu().numpy()
    mapset={}
    mapset["P0"]=PartnerRollout(agent.physical,None)
    for key,model in models.items():
        mapset[key]=PartnerRollout(agent.physical,model,ph,mh)
        if model.use_history:
            mapset[key+"__no_history"]=PartnerRollout(agent.physical,model,torch.zeros_like(ph),torch.zeros_like(mh))
    libc=rng_copy()
    rng=env.rng.bit_generator.state
    results=[]
    for horizon in HORIZONS:
        seq=np.array(acts[:,:horizon],copy=True)
        grads=get_gradients(agent,x,tensor(seq),iprior,ihas,mapset)
        for ri in range(2):
            grads[f"random_{ri+1}"]=np.stack([np.stack([np.random.default_rng(
                20261201+r["state_id"]*31+horizon*997+ri*10001+ci*100003).standard_normal((horizon,2))
                for r in rows]).astype(np.float32) for ci in range(2)])
        # Preserve shared deterministic references and deterministic tail. All
        # methods receive exactly the same executable perturbation radius.
        ref,signature=native(agent,agent.physical,env,snapshots,libc,rng,seq,prior,has)
        actual=reference_gradient(agent,agent.physical,env,snapshots,libc,rng,seq,prior,has,settings["delta"]/2)
        for ci,ch in enumerate(CHANNELS):
            dirs=np.stack([v[ci] for v in grads.values()])
            perturb,clipped,valid,radius=matched(seq,dirs,settings["delta"])
            valid &= starting
            memo={}
            def execute(actions):
                key=actions.tobytes()
                if key not in memo:
                    memo[key]=native(agent,agent.physical,env,snapshots,libc,rng,actions,prior,has)[0]
                return memo[key]
            for mi,(name,g) in enumerate(grads.items()):
                dp,dm=perturb[:,mi]
                pos,neg=execute(dp),execute(dm)
                model=mapset.get(name)
                mean_def=mapset["P0"] if name.startswith("random_") else model
                finite=modeled(agent,mean_def,x,dp,iprior,ihas)[:,ci]-modeled(agent,mean_def,x,dm,iprior,ihas)[:,ci]
                measured=(pos[:,ci]-neg[:,ci])*(1 if ci==0 else -1)
                angle=cosine(g[ci],actual[ci])
                tangent=(g[ci]*(dp-dm)).sum((-1,-2))
                for i,r in enumerate(rows):
                    row=dict(state_id=r["state_id"],scenario_id=r["scenario_id"],target_track_id=r["target_track_id"],
                             stratum=r["stratum"],tick=r["tick"],historical_matched_slots=int(mh[i].sum()),
                             horizon=horizon,channel=ch,method=name,valid=bool(valid[i]),clipped=bool(clipped[mi,i]),
                             realized_plus_norm=float(radius[0,i]) if valid[i] else 0.,
                             realized_minus_norm=float(radius[1,i]) if valid[i] else 0.,
                             true_cosine=as_number(angle[i]),model_linear=float(tangent[i]),model_fd=float(finite[i]),
                             same_native_fd=float(measured[i]))
                    for k,field in enumerate(FIELDS):
                        row.update({f"{v}_{field}":float(z[i,k]) for v,z in (("plus",pos),("minus",neg),("base",ref))})
                    results.append(row)
        duplicate,replayed=native(agent,agent.physical,env,snapshots,libc,rng,seq,prior,has)
        assert replayed==signature and np.array_equal(duplicate,ref)
    return results,dict(anchors=len(rows),identical_control_branches=3*len(rows),observations_max_error=obs_error,
                        rewards_max_error=rew_error,
                        observable_ego_displacement_error_max_m=motion_error)


def summarize(records,models,graph):
    from gate_report import mean,make_gate
    lookup=defaultdict(dict)
    for r in records:
        key=(r["horizon"],r["channel"],r["method"])
        assert r["state_id"] not in lookup[key]
        lookup[key][r["state_id"]]=r
    n=80
    rng=np.random.default_rng(20261202)
    picks=rng.integers(n,size=(NBOOT,n))
    draw=np.bincount((picks+n*np.arange(NBOOT)[:,None]).ravel(),minlength=NBOOT*n).reshape(NBOOT,n).astype(float)
    def table(h,channel,mode):
        rows=[lookup[h,channel,mode][i] for i in range(n)]
        return lambda key:np.asarray([r[key] if r[key] is not None else np.nan for r in rows],dtype=float)
    def signed(row):
        mdl,real=row("model_fd"),row("same_native_fd")
        good=row("valid").astype(bool)&(abs(mdl)>1e-7)&(abs(real)>1e-7)
        return good,(np.sign(mdl)==np.sign(real)).astype(float)
    settings=read(PHYS/"results/stage0_summary.json")
    tests=read(PHYS/"results/unit_tests.json")
    output={}
    for mode in models:
        comp={}
        for h in HORIZONS:
            for channel in CHANNELS:
                row=table(h,channel,mode)
                base=table(h,channel,"P0")
                implicit=table(h,channel,"implicit_short")
                random=(table(h,channel,"random_1"),table(h,channel,"random_2"))
                valid=row("valid").astype(bool)
                for ref in (base,implicit,*random):
                    assert np.array_equal(valid,ref("valid").astype(bool))
                ok,correct=signed(row)
                iok,icorrect=signed(implicit)
                bok,bcorrect=signed(base)
                internal=valid&(abs(row("model_linear"))>1e-7)&(abs(row("model_fd"))>1e-7)
                task={}
                versus_p0={}
                for f in ("native_ddr","native_cost","full_native_ddr","full_native_cost","collision","offroad"):
                    v=row("plus_"+f)
                    randomized=.5*(random[0]("plus_"+f)+random[1]("plus_"+f))
                    task[f]=dict(plus_vs_random=mean(v-randomized,valid,draw),
                                 plus_vs_base=mean(v-row("base_"+f),valid,draw))
                    versus_p0[f]=mean(v-base("plus_"+f),valid,draw)
                comp[f"{h}-{channel}"]=dict(valid=int(valid.sum()),direction_pairs=int(ok.sum()),
                    directional_accuracy=mean(correct,ok,draw),
                    internal_sign_agreement=mean((np.sign(row("model_linear"))==np.sign(row("model_fd"))).astype(float),internal,draw),
                    native_cosine=mean(row("true_cosine"),valid,draw),
                    comparators={"implicit_short":dict(direction_paired_delta=mean(correct-icorrect,ok&iok,draw),
                        cosine_paired_delta=mean(row("true_cosine")-implicit("true_cosine"),valid,draw)),
                        "P0":dict(direction_paired_delta=mean(correct-bcorrect,ok&bok,draw),
                        cosine_paired_delta=mean(row("true_cosine")-base("true_cosine"),valid,draw),task=versus_p0)},
                    task=task)
        oracle_mode=mode.split("__")[0]
        same_tests=dict(tests)
        same_tests["passed"]=tests["passed"] and graph[oracle_mode]["status"]=="PASS"
        decision=make_gate(settings,same_tests,comp)
        decision["legacy_actor_reconstruction_reference"]=decision.pop("actor_reconstruction")
        output[mode]=dict(horizons=comp,gate=decision)
    return output


def main():
    t=time.perf_counter()
    pick=read(OUT/"configs/Pstar.json")
    assert not pick["fixed_validation_used_for_selection"]
    saved=open_snapshot()
    io,settings=phys_params()
    from continue_training import construction
    from spowl_agent import initialize
    from mixed_env import rng_copy
    import native_probe
    # Use the original measurement-only bridge and compile a stage-local copy.
    native_probe.OUT=OUT
    initialize()
    _,agent=construction(saved,settings,"both",0.,False,compile=False)
    agent.model.eval().requires_grad_(False)
    models={k:checkpoint(k) for k in pick["candidates"]}
    anchors=io.read_anchors()
    groups=defaultdict(list)
    for row in anchors:
        groups[row["offset"]].append(row)
    worker=len(sys.argv)>1 and sys.argv[1]=="--upper-offset-worker"
    network=None
    checks,rows=[],[]
    slices=sorted(groups.items())
    if worker:
        slices=slices[len(slices)//2:]
    for i,part in slices:
        dest=RESULTS/f"c_branches_{i:03}.json"
        if dest.exists():
            cache=read(dest)
            checks.append(cache["check"])
            rows.extend(cache["rows"])
            continue
        with np.load(io.DIAG/f"raw/validation-{i:03}.npz") as f:
            data=dict(f)
        rng_copy(data["rng_before"].tobytes())
        env=native_probe.ProbeBatch(agent.cfg.drive_validation_dir,len(data["map_id"]),io.EVAL_SEED,agent.cfg.drive_workers,
                                    map_ids=data["map_id"].tolist(),network=network,evaluation=True)
        try:
            network=env.network
            tr,checked=block(agent,env,part,data,models,settings)
            checked["offset"]=i
            if worker:
                # Publish a complete unique block, without replacing a block if
                # the primary process happened to finish the same offset.
                worker_file=RESULTS/f"parallel-{i:03}.json"
                save(worker_file,dict(check=checked,rows=tr))
                try:
                    dest.hardlink_to(worker_file)
                except FileExistsError:
                    pass
                worker_file.unlink()
            else:
                save(dest,dict(check=checked,rows=tr))
            checks.append(checked)
            rows.extend(tr)
        finally:
            env.close()
        print(f"Native C snapshot protocol: {sum(s['anchors'] for s in checks)}/80, {time.perf_counter()-t:.1f}s",flush=True)
    if worker:
        return
    allm=list(dict.fromkeys(row["method"] for row in rows if row["method"] not in ("random_1","random_2","implicit_short")))
    graph=read(RESULTS/"gate1_3_graph.json")
    result=summarize(rows,allm,graph)
    assert sum(r["anchors"] for r in checks)==80
    hist={s["state_id"]:s for s in rows if s["method"]=="P0" and s["horizon"]==1 and s["channel"]=="reward"}
    assert len(hist)==80 and all(r["historical_matched_slots"]==0 for r in hist.values() if r["tick"]==0)
    with (RESULTS/"gate1_3_native_branches.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save(RESULTS/"gate1_3_native.json",dict(status="PASS",snapshot_checks=checks,bootstrap=NBOOT,anchors=80,
         source_checkpoint=str(CHECKPOINT),source_step=saved["step"],horizons=HORIZONS,models=result,
         history=dict(nonzero_tick=sum(r["tick"]>0 for r in hist.values()),
                      matched_history_at_anchor=sum(r["historical_matched_slots"]>0 for r in hist.values())),
         common_perturbation_radius=True,fixed_validation_used_only_after_selection=True,
         note="Original frozen smooth objectives, central finite differences, native DDR/Event Cost, common deterministic post-H Actor and six gate conditions. Implicit-short and seeded random are reproduced; no terminal-value comparator is activated.",
         elapsed_seconds=time.perf_counter()-t))


if __name__=="__main__":
    main()
