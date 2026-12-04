"""Run actual native C interventions from historical snapshots. One resumable 16-scene block per output."""
import argparse
from copy import deepcopy
import hashlib
import pickle
import random
import time
from types import SimpleNamespace
import numpy as np
import torch
from protocol import CACHE, COHORT, DESIGN, METHODS, RADII, RES, TARGETS, phash, read, save
from physics45 import agent_and_partner, vector
from native4_helpers import file_at, anchors_by_offset
from collect import make_env
from simulate import capture, collect_slots, restore, run_branch
from mixed_env import rng_copy
from closed_grad import copy_from,policy_dist

def py_rng():
    return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state())
def rng_restore(s):
    random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2]);torch.cuda.set_rng_state(s[3])
def check_rng(s):
    t=py_rng()
    assert t[0]==s[0] and t[1][0]==s[1][0] and np.array_equal(t[1][1],s[1][1]) and t[1][2:]==s[1][2:]
    assert torch.equal(t[2],s[2]) and torch.equal(t[3],s[3])

class Meter:
    def __init__(self,env):
        self.env=env
        self.ddr=np.zeros(env.size,dtype=float)
        self.sat=np.zeros((env.size,2),dtype=int)
    def __getattr__(self,k): return getattr(self.env,k)
    def step(self,acts,active):
        obs,r,t,u=self.env.step(acts,active)
        self.ddr[active]+=r[active];self.sat[active]+=(abs(acts[active])>=.99)
        return obs,r,t,u

def key_data(row):
    return {k:row[k] for k in ("state_id","scenario_id","target_track_id","stratum","active_moving_neighbor")}

def intervention(agent,env,raw,group,plan):
    slots,e1,e2=collect_slots(env,raw,group)
    selected={r["lane"]:r for r in group}
    rows=[selected[lane] for lane in slots]
    idx=[r["state_id"] for r in rows]
    base=np.stack([raw["action"][r["lane"],r["tick"]:r["tick"]+3] for r in rows])
    libc=rng_copy();rng=deepcopy(env.rng.bit_generator.state)
    control,signature=run_branch(agent,env,slots,libc,rng,3,base)
    cache={base.tobytes():control}
    def real(a):
        key=a.tobytes()
        if key not in cache: cache[key]=run_branch(agent,env,slots,libc,rng,3,a)[0]
        return cache[key]
    fields=("reward","cost","prefix_reward","prefix_cost")
    names=("full_native_ddr","full_native_cost","native_ddr","native_cost")
    output=[]
    blocked_real_mismatches=0
    for (target,delta),schedule in plan.items():
        assert np.array_equal(base,schedule["base"][idx])
        for m,method in enumerate(schedule["names"].tolist()):
            ap=schedule["action"][0,m,idx]
            am=schedule["action"][1,m,idx]
            yp,ym=real(ap),real(am)
            for i,r in enumerate(rows):
                j=idx[i]
                row=dict(**key_data(r),tick=r["tick"],method=method,target=target,delta=delta)
                for k,data in schedule.items():
                    if k in ("base","action","names"):continue
                    v=data[m,j].item()
                    row[k]=v if np.isfinite(v) else None
                # The identical real baseline is the ITT outcome for a null intervention.
                if not row["executable"]:
                    assert np.array_equal(ap[i],base[i]) and np.array_equal(am[i],base[i])
                    blocked_real_mismatches+=int(any(y[i][f]!=control[i][f] for y in (yp,ym) for f in fields))
                for k,f in zip(names,fields,strict=True):
                    val=control[i][f]
                    row["base_"+k]=val
                    row["plus_"+k]=yp[i][f] if row["executable"] else val
                    row["minus_"+k]=ym[i][f] if row["executable"] else val
                output.append(row)
    again,check=run_branch(agent,env,slots,libc,rng,3,base)
    assert check==signature and again==control
    return output,dict(prefix_obs_max_abs=e1,prefix_reward_max_abs=e2,repeated_baseline_exact=True,branches=len(cache)+1,
            baseline_signature=signature,zero_mixed_batch_outcome_discrepancies=blocked_real_mismatches)

@torch.no_grad()
def evaluate_actor(agent,env,raw,group,configs,directions,original,version):
    reset_rows=[dict(r,tick=0) for r in group]
    slots,e1,e2=collect_slots(env,raw,reset_rows)
    rng=deepcopy(env.rng.bit_generator.state);libc=rng_copy()
    source=agent.model._pi; sha=phash(source)
    assert sha==configs[0]["actor_sha"] and all(s["tick"]==0 for s in slots.values())
    py=py_rng()
    by={r["lane"]:r for r in group};rows=[by[i] for i in slots]
    initial=torch.as_tensor(np.stack([s["obs"] for s in slots.values()]),device=agent.device)
    z=agent.model.encode(initial,None)
    ref=policy_dist(source,z,agent.model)
    def measure(copy):
        proxy=SimpleNamespace(device=agent.device,discount=agent.discount,cost_discount=agent.cost_discount,
                model=SimpleNamespace(encode=agent.model.encode,_pi=copy))
        meter=Meter(env)
        res,sha_out=run_branch(proxy,meter,slots,libc,rng,0,None)
        pm,ps=(v.double() for v in policy_dist(copy,z,agent.model))
        m,l=(v.double() for v in ref);d=2*(l-ps)
        kl=.5*(d.expm1()-d+((pm-m)*(-ps).exp()).square()).sum(-1)
        msd=(pm.tanh()-m.tanh()).square().mean(-1)
        result=[]
        for i,(lane,r) in enumerate(zip(slots,res,strict=True)):
            result.append(dict(ddr=float(meter.ddr[lane]),discounted_ddr=r["reward"],cost_to_go=r["cost"],
                   episode_cost=r["collision_steps"]+r["offroad_steps"],safe_success=int(r["success"] and not r["incident"]),
                   success=int(r["success"]),collision=int(r["collision_steps"]>0),offroad=int(r["offroad_steps"]>0),
                   saturation_long_count=int(meter.sat[lane,0]),saturation_steer_count=int(meter.sat[lane,1]),
                   steps=r["executed_steps"],first_observation_action_msd=float(msd[i]),first_observation_kl=float(kl[i])))
        return result,sha_out
    original_out,d0=measure(source)
    baseline=dict(direction="original",step_family="none",step_target=0.,alpha=0.,relative_change=0.,replay_action_rms=0.,replay_kl=0.,actor_sha=sha)
    output=[key_data(r)|baseline|y for r,y in zip(rows,original_out,strict=True)]
    restore(env,slots,libc,rng);check_rng(py)
    for config in configs:
        assert sha==phash(source) and config["actor_sha"]==sha
        copy=copy_from(source,original-config["alpha"]*directions[config["direction"]])
        results,_=measure(copy)
        output.extend(key_data(r)|config|y for r,y in zip(rows,results,strict=True))
        del copy
        restore(env,slots,libc,rng)
        # Neither native evaluation nor this deterministic Actor should consume
        # training RNG. Verify it before and after restoring the saved state.
        check_rng(py);rng_restore(py);check_rng(py)
        assert sha==phash(source) and all(p._version==v for p,v in version)
    again,d1=measure(source)
    assert d1==d0 and again==original_out
    restore(env,slots,libc,rng);check_rng(py)
    return output,dict(prefix_obs_max_abs=e1,prefix_reward_max_abs=e2,branches=len(configs)+2,
             repeated_baseline_exact=True,baseline_signature=d0,original_actor_sha=sha,model_rng_restored_per_evaluation=True)

def run(phase,blocks):
    assert read(CACHE/"engineering.json")["status"]=="PASS"
    if any(i!=0 for i in blocks):
        assert read(RES/"step4_5_0_preflight.json")["status"]=="PASS"
    agent,net,state,_=agent_and_partner();del state,net
    torch.set_float32_matmul_precision("high")
    agent.model.requires_grad_(False).eval()
    if phase=="a":
        plan={(t,d):dict(np.load(CACHE/f"{t}-{d}.npz")) for t in TARGETS for d in RADII}
    else:
        configs=read(CACHE/"virtual_configs.json")
        with np.load(CACHE/"unit_directions.npz") as d:
            directions={k:torch.as_tensor(d[k],device=agent.device) for k in d.files}
        original=vector(agent.model._pi.parameters()).detach()
        version=[(p,p._version) for p in agent.model.parameters()]
    net_bg=None
    for block in blocks:
        out=CACHE/f"native_{phase}_{block:02}.json"
        if out.exists():continue
        t0=time.perf_counter()
        cohort=COHORT[16*block:16*(block+1)]
        assert len(cohort)==16
        allrows=[];checks=[]
        for off,group in anchors_by_offset(cohort).items():
            dst=CACHE/f"native_{phase}_{block:02}_offset_{off:03}.json"
            if not dst.exists():
                t=time.perf_counter()
                with np.load(file_at(off)) as data: raw=dict(data)
                rng_copy(raw["rng_before"].tobytes())
                env=make_env(agent.cfg,raw["map_id"].tolist(),net_bg)
                try:
                    net_bg=env.network
                    if phase=="a":record,check=intervention(agent,env,raw,group,plan)
                    else:record,check=evaluate_actor(agent,env,raw,group,configs,directions,original,version)
                finally:env.close()
                save(dst,dict(rows=record,check=check,seconds=time.perf_counter()-t))
                print(f"{phase} block {block} archive offset {off}: {len(group)} scenarios, {check['branches']} branches, {time.perf_counter()-t:.1f}s",flush=True)
            cached=read(dst);allrows+=cached["rows"];checks.append(dict(**cached["check"],seconds=cached["seconds"],offset=off))
        summed=sum(c["seconds"] for c in checks)
        save(out,dict(block=block,scenario_ids=[r["scenario_id"] for r in cohort],checks=checks,scenes=16,records=len(allrows),
                      total_compute_seconds=summed,wall_seconds=time.perf_counter()-t0))
        print(f"{phase} block {block}: 16 scenarios complete, {summed:.1f}s",flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["a","b"]);parser.add_argument("blocks",nargs="+",type=int)
    args=parser.parse_args();run(args.phase,args.blocks)

