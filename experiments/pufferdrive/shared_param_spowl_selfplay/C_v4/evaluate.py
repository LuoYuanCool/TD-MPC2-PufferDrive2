"""Fixed first-life C_v4 evaluation. Each mode runs in its own CUDA process."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parent
SELFPLAY = ROOT.parent
sys.path.insert(0, str(SELFPLAY))
MILESTONES = (0,10_000,50_000,100_000,200_000,500_000,1_000_000,2_000_000,3_000_000,4_000_000,5_000_000)
MODES = {
    "default_actor": ("default", "actor_only"),
    "heterogeneous_actor": ("all_random", "actor_only"),
    "target_efficiency": ("target_efficiency", "actor_only"),
    "target_default": ("target_default", "actor_only"),
    "target_conservative": ("target_conservative", "actor_only"),
    "target_reward_mppi": ("target_default", "reward_mppi"),
    "target_safe_mppi": ("target_default", "full_spowl"),
}
BASE_FIELDS = ("goal_distance", "displacement", "speed", "event", "goal", "term", "trunc", "v1", "v2", "v3", "native",
               "lead_gap", "comfort", "risk", "threat", "abs_jerk", "abs_steer_change", "ttc", "time_limit")


def milestone_modes(step):
    modes = ["default_actor"]
    if step in (1_000_000,3_000_000,5_000_000):
        modes.extend(("heterogeneous_actor","target_efficiency","target_default","target_conservative"))
    if step == 5_000_000:
        modes.extend(("target_reward_mppi","target_safe_mppi"))
    return modes


def longest_run(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return int((bounds[1::2] - bounds[::2]).max()) if bounds.size else 0


def first_life(identity, condition, frame, dt):
    f = lambda k: frame[:, BASE_FIELDS.index(k)]
    if not len(frame) or not np.isfinite(np.delete(frame,BASE_FIELDS.index("lead_gap"),axis=1)).all():
        raise ValueError(f"Invalid native first life {identity}")
    d = f("goal_distance")
    v = f("speed")
    e = f("event")
    previous = np.r_[0,e[:-1]]
    cf, of = int((e==1).sum()), int((e==2).sum())
    ce, oe = int(((e==1)&(e!=previous)).sum()), int(((e==2)&(e!=previous)).sum())
    success = bool(f("goal")[-1])
    timeout = bool(f("time_limit")[-1] and not success)
    if not (f("term")[-1] or f("trunc")[-1]) or success != bool(f("term")[-1]):
        raise ValueError(f"Unclosed or mislabeled first life {identity}")
    start = float(identity["start_goal_distance"])
    min_d = min(start,float(d.min()))
    near = (d>=2)&(d<3)
    gap=f("lead_gap")
    if np.isinf(gap).any() or (gap[np.isfinite(gap)]<0).any():
        raise ValueError("Native longitudinal bumper gap is negative or infinite")
    lead=gap[np.isfinite(gap)]
    run_s = dt * longest_run(v < 0.5)
    length=len(v)
    return dict(**identity, w_progress=float(condition[0]), w_comfort=float(condition[1]), w_risk=float(condition[2]),
                starts_inside_goal_radius=bool(start<2),success=success, safe_success=bool(success and cf+of==0),
                dnf=bool(not success and cf+of==0),timeout=timeout,collision=cf>0,offroad=of>0,episode_length=length,
                collision_frames=cf,offroad_frames=of,collision_events=ce,offroad_events=oe,
                episode_cost=cf+of,average_speed=float(v.mean()),distance_m=float(f("displacement").sum()),
                route_completion=1. if success else float(np.clip(1-d[-1]/max(start,1.e-6),0,1)),
                min_goal_distance=min_d,end_goal_distance=float(d[-1]),entered_5m=bool(min_d<5),entered_3m=bool(min_d<3),
                timeout_2_3m=bool(timeout and 2<=d[-1]<3),frames_2_3m=int(near.sum()),speed_sum_2_3m=float(v[near].sum()),
                near_low_speed_seconds=float(dt*((v<1)&(d<3)).sum()),longest_stationary_s=float(run_s),
                long_stationary=bool(run_s>=3),stationary_eligible=bool(length*dt>=3),
                stationary_frames=int((v<0.5).sum()),lead_gap_sum_m=float(lead.sum()),lead_frames=len(lead),
                mean_lead_gap_m=float(lead.mean()) if len(lead) else None,
                threat_frames=int(f("threat").sum()),ttc_under_1s_frames=int((f("ttc")<1).sum()),
                risk_sum=float(f("risk").sum()),comfort_sum=float(f("comfort").sum()),
                abs_jerk_sum=float(f("abs_jerk").sum()),abs_steer_change_sum=float(f("abs_steer_change").sum()),
                ddr_v1_return=float(f("v1").sum()),ddr_v2_return=float(f("v2").sum()),
                ddr_v3_return=float(f("v3").sum()),native_return=float(f("native").sum()))


def summarize(rows):
    def total(k):
        return sum(r[k] for r in rows)
    def ratio(a,b):
        return a/b if b else None
    n=len(rows)
    frames=total("episode_length")
    km=total("distance_m") / 1000
    entrants=total("entered_3m")
    near_goals=sum(r["success"] and r["entered_3m"] for r in rows)
    data=dict(n_vehicles=n,n_scenes=len({r["scenario_id"] for r in rows}),frames=frames,distance_km=km,
              collisions_per_km=ratio(total("collision_events"),km),offroads_per_km=ratio(total("offroad_events"),km),
              n_entered_5m=total("entered_5m"),n_entered_3m=entrants,n_entered_3m_and_reached=near_goals,
              near_goal_completion_rate=ratio(near_goals,entrants),n_timeout_2_3m=total("timeout_2_3m"),
              frames_2_3m=total("frames_2_3m"),speed_2_3m=ratio(total("speed_sum_2_3m"),total("frames_2_3m")),
              long_stationary_eligible=total("stationary_eligible"),long_stationary_rate_among_eligible=ratio(total("long_stationary"),total("stationary_eligible")),
              stationary_frame_rate=total("stationary_frames")/frames,lead_frames=total("lead_frames"),
              lead_coverage=total("lead_frames")/frames,mean_lead_gap_m=ratio(total("lead_gap_sum_m"),total("lead_frames")),
              mean_ttc_risk=total("risk_sum")/frames,threat_rate=total("threat_frames")/frames,
              ttc_under_1s_rate=total("ttc_under_1s_frames")/frames,mean_comfort_cost=total("comfort_sum")/frames,
              mean_abs_jerk=total("abs_jerk_sum")/frames,mean_abs_steer_change=total("abs_steer_change_sum")/frames)
    for key,name in (("success","reached"),("safe_success","safe_success"),("collision","collision"),("offroad","offroad"),
                     ("timeout","timeout"),("dnf","dnf"),("long_stationary","long_stationary")):
        data[f"n_{name}"] = int(total(key))
        data[f"{name}_rate"] = total(key)/n
    for k in ("route_completion","average_speed","end_goal_distance","min_goal_distance","near_low_speed_seconds",
              "episode_cost","ddr_v1_return","ddr_v2_return","ddr_v3_return","native_return"):
        data[k] = total(k)/n
    for k in ("collision_frames","offroad_frames","collision_events","offroad_events"):
        data[k] = int(total(k))
    data["reward_components_mean_episode"] = {k[10:]: total(k)/n for k in rows[0] if k.startswith("component_")}
    return data


def eval_mode(step,mode,checkpoint,output,smoke=False):
    import torch
    from common_sp import EVAL_SEED, VAL_MAP_IDS_PATH, atomic_write_json, enforce_strict_fp32, read_json, ensure_cache_env
    ensure_cache_env()
    from environment import CV4Env
    from model import create_agent, policy_actions
    from spowl_agent import TELEMETRY
    from spowl_agent import layout_for_loading
    path = output / str(step)
    path.mkdir(parents=True,exist_ok=True)
    out=path/f"{mode}.json"
    vehicle_csv=path/f"{mode}_all_vehicles.csv"
    target_csv=path/f"{mode}_targets.csv"
    if out.is_file() and vehicle_csv.is_file() and target_csv.is_file():
        return
    start_time=monotonic()
    precision=enforce_strict_fp32(EVAL_SEED,label=f"C_v4/eval/{step}/{mode}")
    cm,planner=MODES[mode]
    checkpoint=checkpoint.resolve()
    saved=torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=False)
    updates=int(saved.get("gradient_updates",step))
    if not smoke and updates!=step:
        raise ValueError(f"Requested step {step} but checkpoint records {updates}")
    agent,cfg,_=create_agent(layout_for_loading(saved["native_layout"]),compile_flag=(planner!="actor_only"),seed=EVAL_SEED)
    agent.load(saved)
    agent.scale.load_state_dict(saved["scale"])
    budget=float(saved["cost_limit"])
    if planner=="full_spowl":
        if not np.isfinite(budget) or budget<0:
            raise ValueError("Invalid checkpoint safety budget for final evaluation")
        agent.model.cost_limit.fill_(budget)
        agent.safe["cost_limit"]=budget
    del saved
    agent.model.eval()
    maps=read_json(VAL_MAP_IDS_PATH)
    if len(maps)!=256 or len(set(maps))!=256:
        raise ValueError("Expected 256 unique fixed validation maps")
    if smoke:
        maps = maps[:2 if planner=="actor_only" else cfg.drive_envs]
    rows=[]
    planning=[]
    for offset in range(0,len(maps),cfg.drive_envs):
        group=maps[offset:offset+cfg.drive_envs]
        env=CV4Env(cfg.drive_validation_dir,len(group),EVAL_SEED,cfg.drive_workers,map_ids=group,
                   load_ppo_background=False,evaluation=True,condition_mode=cm)
        try:
            active=env.active_mask.astype(bool).copy()
            current=active.copy()
            condition=env.conditions.copy()
            identities={(i,s):env.slot_identity(i,s) for i,s in zip(*np.nonzero(active))}
            dt=float(env.cfg["dt"])
            lens=np.zeros_like(active,dtype=np.int32)
            cells=np.empty((env.max_steps,*active.shape,len(BASE_FIELDS)),dtype=np.float32)
            components={}
            first=np.ones(env.size,dtype=bool)
            lane=np.arange(env.size)
            agent.plan_mean.zero_()
            for tick in range(env.max_steps):
                lanes=current.any(axis=1)
                if not lanes.any():
                    break
                torch.manual_seed(EVAL_SEED+offset*1000+tick)
                acted=active & lanes[:,None]
                packed=env.actor_observations()
                actions=np.zeros((*active.shape,2),np.float32)
                actor_mask=acted.copy()
                if planner!="actor_only":
                    if smoke and env.size != cfg.drive_envs:
                        raise ValueError("Planner verification needs its native fixed batch size")
                    actor_mask[lane,env.targets]=False
                    acts,mean,stats,bad,_=agent.step_actions(packed[lane,env.targets],first,mode=planner,evaluation=True)
                    tracked=current[lane,env.targets]
                    if bad[lanes].any():
                        raise FloatingPointError(f"Nonfinite native planner action on maps {np.asarray(group)[lanes & bad]}")
                    agent.plan_mean.copy_(mean)
                    actions[lane,env.targets]=acts
                    if tracked.any() and planner=="full_spowl":
                        planning.append(stats[tracked])
                if actor_mask.any():
                    actions[actor_mask]=policy_actions(agent,packed[actor_mask],deterministic=True)
                if not np.isfinite(actions[acted]).all():
                    raise FloatingPointError("Nonfinite eval action")
                o=env.step_all_agents(actions,lanes)
                k=o["kinematics"]
                native=env.components
                first=(o["terminated"] | o["truncated"])[lane,env.targets].copy()
                cells[tick]=np.stack([k["goal_distance_m"],k["distance_m"],env.stats_all["speed"],o["events"],o["reached"],
                    o["terminated"],o["truncated"],o["rewards_ddr_v1"],o["rewards_ddr_v2"],o["rewards_ddr"],o["native_reward"],
                    k["lead_gap_m"],native[...,env.ix["comfort_cost"]],native[...,env.ix["risk_cost"]],native[...,env.ix["threat"]],
                    abs(native[...,env.ix["longitudinal_jerk"]]),abs(native[...,env.ix["steering_change"]]),
                    native[...,env.ix["ttc_capped_s"]],env.stats_all["time_limit"]],axis=-1)
                for name,value in o["reward_terms"].items():
                    if name not in components:
                        components[name]=np.zeros(active.shape,np.float64)
                    components[name][current]+=value[current]
                lens[current]+=1
                current &= ~(o["terminated"] | o["truncated"])
            if current.any():
                raise ValueError("Unfinished initial lives at native horizon")
            for (i,s), ident in identities.items():
                row=first_life(ident,condition[i,s],cells[:lens[i,s],i,s].astype(np.float64),dt)
                row.update({"component_"+name: float(values[i,s]) for name,values in components.items()})
                rows.append(row)
        finally:
            env.close()
        print(f"[{mode}] {min(offset+cfg.drive_envs,len(maps))}/{len(maps)} maps; {len(rows)} vehicles",flush=True)
    targets=[r for r in rows if r["is_target"]]
    outside=[r for r in rows if not r["starts_inside_goal_radius"]]
    tout=[r for r in targets if not r["starts_inside_goal_radius"]]
    if not smoke and (len(rows),len(targets),len(tout)) != (1802,256,224):
        raise ValueError("Fixed native fleet/target denominator mismatch")
    if len({(r["scenario_id"],r["track_id"]) for r in rows})!=len(rows):
        raise ValueError("Repeated scene and vehicle pair")
    data=dict(step=step, checkpoint_updates=updates, smoke=smoke, mode=mode, checkpoint=str(checkpoint), evaluation_seed=EVAL_SEED, precision=precision,
              condition_mode=cm,policy=planner,checkpoint_cost_budget=budget,
              planner_gate_semantics="Native AP compares to policy-prior returns/costs and ADM compares to actor ensemble bounds; the learned training budget is not a per-state threshold.",
              elapsed_seconds=monotonic()-start_time,
              definitions=dict(long_stationary="At least 3 consecutive seconds below 0.5 m/s in first life, across all vehicles; also conditional on a life >=3s.",
                  near_goal="Outside-start cohort, distance <3m including initial and final state; 2–3m denotes [2,3).",
                  following_gap="Frame-weighted native longitudinal bumper clearance in meters to nearest valid aligned lead within the native corridor. No lead excluded; joint coverage reported.",
                  cost="Native count of collision and offroad frames; onsets reported separately.",
                  native_speed="Mean native speed within each complete first life, then equal weight per vehicle.",
                  preference="All target preference contrasts use identical keyed mixed conditioned backgrounds. Preference held over each lifetime."),
              all_agents=summarize(rows),all_outside=summarize(outside),target_all=summarize(targets),
              target_outside=summarize(tout),planning={})
    if planning:
        arr=np.concatenate(planning)
        data["planning"]={n:float(np.nanmean(arr[:,i])) if np.isfinite(arr[:,i]).any() else None for i,n in enumerate(TELEMETRY)}
        data["planning"]["choices"]=len(arr)
    with TemporaryDirectory(dir=path) as folder:
        for dest, subset in ((vehicle_csv,rows),(target_csv,targets)):
            tmp=Path(folder)/dest.name
            with tmp.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(subset[0]))
                w.writeheader()
                w.writerows(subset)
            tmp.replace(dest)
        atomic_write_json(out,data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step",type=int,choices=MILESTONES,required=True)
    p.add_argument("--mode",choices=MODES)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    checkpoint=args.checkpoint or ROOT/"checkpoints"/f"step-{args.step:08d}.pt"
    output=args.output or (ROOT/"smoke/evaluations" if args.smoke else ROOT/"evaluations")
    if args.mode:
        eval_mode(args.step,args.mode,checkpoint,output,args.smoke)
    else:
        for mode in milestone_modes(args.step):
            cmd=[sys.executable,"-u",__file__,"--step",str(args.step),"--mode",mode,
                 "--checkpoint",str(checkpoint),"--output",str(output)]
            if args.smoke:
                cmd.append("--smoke")
            subprocess.run(cmd,check=True)
        if not args.smoke and output == ROOT/"evaluations":
            subprocess.run([sys.executable, str(ROOT/"eval_results.py"), "--progress"], check=True)


if __name__=="__main__":
    main()
