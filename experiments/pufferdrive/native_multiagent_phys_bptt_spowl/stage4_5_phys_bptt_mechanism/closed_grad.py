"""Draw the original Replay windows, differentiate each objective, and calibrate step lengths on Replay only."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import numpy as np
import torch
from protocol import (CACHE, COHORT, DESIGN, FAIR, METHODS, RES, SEED, STAGE0, TARGETS, W,
                      csvrows, phash, read, save)
from physics45 import Recipe, agent_and_partner, cosine, numerical, vector
from gradient_checks import packed_source
from replay_mix import UpdateBatches
from temporal_ablation import original_gradient,guard_state
from offline_common import restore_rng
from spowl_agent import CostReplay
from common import math

def policy_dist(pi,z,model):
    mean,ls=pi(z).chunk(2,-1)
    return mean,math.log_std(ls,model.log_std_min,model.log_std_dif)

def metrics(old,new):
    m,l=map(torch.Tensor.double,old);v,s=map(torch.Tensor.double,new)
    d=2*(l-s)
    per_state=.5*(torch.expm1(d)-d+(v-m).square()*(-2*s).exp()).sum(-1)
    return float(per_state.mean()),float((m.tanh()-v.tanh()).square().mean().sqrt())

def copy_from(pi,flat):
    # Copy into an isolated nn.Module with separate storages, never mutate the source Actor.
    copy=deepcopy(pi).eval().requires_grad_(False)
    offset=0
    with torch.no_grad():
        for name,p in copy.named_parameters():
            k=p.numel()
            p.copy_(flat[offset:offset+k].view_as(p));offset+=k
    assert offset==len(flat)
    return copy

@torch.no_grad()
def calibrate(agent,z,dirs):
    pi=agent.model._pi
    original=vector(pi.parameters()).detach()
    sha=phash(pi)
    baseline=policy_dist(pi,z,agent.model)
    theta_norm=float(original.double().norm())
    configs=[]
    for name,direction in dirs.items():
        assert abs(float(direction.double().norm())-1)<1e-5
        def at(alpha):
            copy=copy_from(pi,original-alpha*direction)
            kl,rms=metrics(baseline,policy_dist(copy,z,agent.model))
            dr=float((vector(copy.parameters()).double()-original.double()).norm()/theta_norm)
            return kl,rms,dr
        for family,target in FAIR:
            if family=="param":
                alpha=target*theta_norm
            else:
                lo=0.; hi=theta_norm*.001
                for _ in range(35):
                    if at(hi)[0]>=target:break
                    hi*=2
                else: raise RuntimeError("Unable to bracket Replay KL")
                for _ in range(42):
                    mid=(lo+hi)/2
                    kl=at(mid)[0]
                    if abs(kl/target-1)<DESIGN["kl_relative_tolerance"]*.25: break
                    if kl<target:lo=mid
                    else:hi=mid
                alpha=mid
            kl,rms,dr=at(alpha)
            if family=="kl" and abs(kl/target-1)>=DESIGN["kl_relative_tolerance"]:
                # A float32 Actor with narrow Gaussians can have a small jump at
                # the binary-search crossing. Keep the direction fixed and search
                # neighboring representable step lengths using Replay only.
                best=(abs(kl-target),alpha,kl,rms,dr)
                for fraction in np.linspace(-.012,.012,401):
                    candidate=mid*(1+fraction)
                    ck,cr,cp=at(candidate)
                    best=min(best,(abs(ck-target),candidate,ck,cr,cp))
                    if best[0]/target < DESIGN["kl_relative_tolerance"]*.5:break
                _,alpha,kl,rms,dr=best
            assert phash(pi)==sha
            assert abs((kl if family=="kl" else dr)/target-1)<DESIGN["kl_relative_tolerance"],(name,family,target,alpha,kl,dr)
            configs.append(dict(direction=name,step_family=family,step_target=target,alpha=alpha,relative_change=dr,
                                replay_kl=kl,replay_action_rms=rms,actor_sha=sha))
    return configs

def main():
    assert read(CACHE/"engineering.json")["status"]=="PASS"
    agent,net,state,_=agent_and_partner()
    pi=agent.model._pi
    agent.model.requires_grad_(False);pi.requires_grad_(True)
    rec=Recipe(agent,net)
    sha=phash(pi)
    mutations=guard_state(agent)+[(p,p._version) for p in net.parameters()]
    replay=CostReplay(agent.cfg);replay.restore(state);restore_rng(state["rng"])
    raw,hist,available,count=packed_source(state,replay)
    ids=set(raw["episode"][:,0].flatten().cpu().tolist())
    metadata={int(r["episode_id"]):r["scenario_id"] for f in ("replay_train_episodes.csv","replay_holdout_episodes.csv") for r in csvrows(STAGE0/"data"/f)}
    scene_set={metadata[i] for i in ids}
    overlaps=scene_set&{r["scenario_id"] for r in COHORT}
    assert not overlaps
    sampler_hash=hashlib.sha256(raw["obs"][:,0].cpu().contiguous().numpy().tobytes()).hexdigest()
    batches=UpdateBatches(raw,replay)
    params=tuple(pi.parameters())
    sums={}; records=defaultdict(list); pairs=defaultdict(list);components=defaultdict(list);zs=[]
    old=read(STAGE0/"results/stage0_gradient_factorial.json")["per_batch"]
    hist_errors=[]
    for j in range(32):
        obs,act,*_=batches.sample()
        agent.model.train()
        ref=original_gradient(agent,obs,act,params).double()
        hist_errors.append(abs(float(ref.norm())-old[j]["original_temporal_statistics"]["norms"]["spowl"]))
        agent.model.eval()
        b=dict(x=obs[0].detach(),hist=torch.as_tensor(hist[j],device="cuda"),
               has=torch.as_tensor(available[j],device="cuda"))
        with torch.no_grad():zs.append(rec.enc(b["x"]))
        gradients={}
        for method in METHODS:
            outs=rec.returns(b,method)
            cost=vector(torch.autograd.grad(outs["GeoRisk"].mean(),params,retain_graph=True)).detach().double()
            reward=vector(torch.autograd.grad(outs["smooth_reward"].mean(),params)).detach().double()
            wc=W*cost
            components[method].append(dict(batch=j,weighted_cost_to_reward=float(wc.norm()/reward.norm()),
                                           reward_cost_cosine=cosine(reward,wc)))
            for target,g in zip(TARGETS,(cost,reward,reward+wc),strict=True):
                assert torch.isfinite(g).all()
                key=method+"/"+target
                gradients[key]=g
                sums[key]=sums.get(key,0.)+g/32
                norm=float(g.norm())
                records[key].append(dict(batch=j,gradient_norm=norm,would_clip=norm>20,nonfinite=0,
                                         cosine_spowl=cosine(g,ref)))
        for full,local in ((METHODS[0],METHODS[1]),(METHODS[2],METHODS[3])):
            for target in TARGETS:
                g=gradients[full+"/"+target];gl=gradients[local+"/"+target]
                pairs[full+"/"+target].append(dict(batch=j,local_temporal_cosine=cosine(gl,g-gl),
                                                        full_local_cosine=cosine(g,gl),temporal_l2=float((g-gl).norm())))
        if j%8==7: print(f"Replay physical gradients {j+1}/32",flush=True)
    directions={k:(v/v.norm()).float() for k,v in sums.items()}
    for i in range(4):
        rng=torch.Generator(device="cpu").manual_seed(SEED+29431*(i+1))
        g=torch.randn(len(next(iter(sums.values()))),generator=rng,device="cpu").double()
        directions["random_"+str(i+1)]=(g/g.norm()).float().cuda()
    tmp=CACHE/"unit_directions.tmp"
    with tmp.open("wb") as f:np.savez(f,**{k:v.cpu().numpy() for k,v in directions.items()})
    tmp.replace(CACHE/"unit_directions.npz")
    assert all(p.grad is None for p in (*agent.model.parameters(),*net.parameters()))
    assert all(p._version==v for p,v in mutations) and phash(pi)==sha
    np.save(CACHE/"replay_kl_latents.npy",torch.cat(zs).cpu().numpy())
    tails={}
    for target in TARGETS:
        for a,b in ((METHODS[0],METHODS[2]),(METHODS[1],METHODS[3])):
            one=np.array([r["gradient_norm"] for r in records[a+"/"+target]])
            two=np.array([r["gradient_norm"] for r in records[b+"/"+target]])
            tails[b+"/"+target]={f"p{q}_ratio":float(np.percentile(two,q)/np.percentile(one,q)) for q in (50,95,99,100)}
    def summarize(records,fields):
        return {k:{f:numerical([r[f] for r in rows]) for f in fields} for k,rows in records.items()}
    save(RES/"step4_5b_closedloop_grads.json",dict(
        batches=32,windows_per_batch=256,history_anchors=count,replay_anchor_sha256=sampler_hash,
        replay_scenarios=len(scene_set),replay_scene_ids=sorted(scene_set),eval_overlap_ids=sorted(overlaps),
        frozen_actor_sha256=sha,grad_clip_norm=20,nonfinite_entries=0,all_source_versions_unchanged=True,
        source_sampler="Stage1 packed_source starting from original 10M RNG; same initial observations as original sampled indices",
        spowl_norm_max_abs_vs_historical=max(hist_errors),directions_dtype="FP64 mean of batch gradients, FP32 unit direction",
        loss_sign="all stored as descent losses: +GeoRisk, -smooth_reward, -smooth_reward + w_geo*GeoRisk",
        summaries=summarize(records,("gradient_norm","cosine_spowl","would_clip")),
        temporal=summarize(pairs,("local_temporal_cosine","full_local_cosine","temporal_l2")),
        joint_components=summarize(components,("weighted_cost_to_reward","reward_cost_cosine")),
        P1_over_P0_gradient_tails=tails,per_batch=dict(records),pair_per_batch=dict(pairs),components_per_batch=dict(components)))
    print(f"Frozen gradient means for {len(scene_set)} Replay scenes; evaluation overlap 0",flush=True)
    configs=calibrate(agent,torch.cat(zs),directions)
    save(CACHE/"virtual_configs.json",configs)
    print(f"Calibrated {len(configs)} Replay-only settings",flush=True)
if __name__=="__main__": main()

