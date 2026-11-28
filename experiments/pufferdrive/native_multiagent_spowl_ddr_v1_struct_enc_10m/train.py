"""Run the native Structured SPOWL experiment from a fresh Seed 1."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from spowl_agent import (ROOT, BASE, VERSION, MODES, MILESTONES, TELEMETRY,
                         StructuredSPOWL, CostReplay, configuration, initialize,
                         DenseBatch, layout_of, atomic_json, read)
from offline_common import rng_state, restore_rng, state_dict, restore_agent, load
from training import Collector
from replay_mix import UpdateBatches
from trainer.pufferdrive import atomic_save, write_jsonl


def evaluation(root, step, modes):
    for mode in modes:
        path = root/"evaluations"/mode/f"step-{step:08d}.json"
        if not path.is_file():
            subprocess.run([sys.executable,"-u",str(ROOT/"evaluate.py"),str(step),mode],check=True)


def finite_values(value):
    a = np.asarray(value)
    return [float(x) if np.isfinite(x) else str(x) for x in a.ravel()]


def train(root, stop, smoke):
    if (root/"logs/complete.json").is_file():
        return True
    cfg,safety = configuration()
    initialize()
    for p in ("logs","checkpoints","configs","evaluations","results"):
        (root/p).mkdir(parents=True,exist_ok=True)
    env = DenseBatch(cfg.drive_map_dir,cfg.drive_envs,cfg.seed,cfg.drive_workers)
    try:
        agent = StructuredSPOWL(cfg,env.envs[0],safety)
        layout = layout_of(env.envs[0])
        assert (cfg.seed,cfg.steps,cfg.buffer_size,cfg.batch_size,cfg.horizon,cfg.drive_envs,cfg.seed_steps,
                cfg.lr,cfg.enc_lr_scale,cfg.grad_clip_norm,cfg.tau,cfg.num_q,agent.discount,
                env.max_steps,layout["obs_dim"],layout["action_dim"]) == (
                1,10_000_000,1_000_000,256,3,16,1000,0.0003,.3,20,.01,5,.95,90,1121,2)
        baseline = read(BASE/"configs/resolved.json")
        config = dict(version=VERSION,spowl=safety,source=str(BASE/"configs/resolved.json"),
                      native_layout=layout,tdmpc2=baseline["tdmpc2"]|dict(work_dir=str(root),drive_output=str(root)),
                      original_ddr_parameters=baseline["original_ddr_parameters"],ppo_checkpoint=baseline["ppo_checkpoint"],
                      smoke=smoke,stop=stop,gpu=torch.cuda.get_device_name(),milestones=list(MILESTONES))
        confpath = root/"configs/resolved.json"
        if confpath.exists() and read(confpath)!=config:
            raise ValueError("Resume configuration mismatch")
        atomic_json(confpath,config)
        atomic_json(root/"configs/validation-map-ids.json",read(BASE/"configs/validation-map-ids.json"))
        replay,coll = CostReplay(cfg),Collector(env)
        names = ("training","episodes","numeric_failures")
        with ((root/"logs/training.jsonl").open("a+",buffering=1) as train_log,
              (root/"logs/episodes.jsonl").open("a+",buffering=1) as ep_log,
              (root/"logs/numeric_failures.jsonl").open("a+",buffering=1) as failures):
            files = dict(zip(names,(train_log,ep_log,failures)))
            return loop(root,stop,smoke,cfg,config,agent,env,replay,coll,files)
    finally:
        env.close()


def loop(root,stop,smoke,cfg,config,agent,env,replay,coll,files):
    resume = root/"checkpoints/resume.pt"
    step = updates = total_cost = errors = elapsed = eval_time = 0
    metrics = {}
    if resume.exists():
        saved = load(resume)
        assert saved["version"]==VERSION and saved["configuration"]==config
        restore_agent(agent,saved)
        if saved["episodes"]:
            replay.restore(saved)
        env.restore(saved["simulator"])
        agent.plan_mean.copy_(saved["plan_mean"])
        coll.trips.__dict__.update(saved["collector"]["trips"])
        for k,v in saved["collector"]["arrays"].items():
            setattr(coll,k,v)
        step,updates,total_cost,errors = (saved[k] for k in ("step","updates","actual_cost","numeric_failures"))
        elapsed,eval_time = saved["elapsed"],saved["evaluation_seconds"]
        assert env.measured_steps==step and agent.model.actor_update_count.item()==updates
        restore_rng(saved["rng"])
        for name,stream in files.items():
            if stream.tell()<saved["offsets"][name]:
                raise RuntimeError("Missing committed log data")
            stream.truncate(saved["offsets"][name])
            stream.seek(0,2)
        del saved
        print(f"Resumed {step:,} steps",flush=True)
    elif any(f.tell() for f in files.values()):
        for path in (root/"logs").glob("*.jsonl"):
            # Archive a partial pre-checkpoint attempt before starting fresh.
            if path.stem in files and path.stat().st_size:
                name = path.stem
                files[name].close()
                path.rename(path.with_name(f"{name}-interrupted-{path.stat().st_mtime_ns}.jsonl"))
                files[name] = path.open("a+",buffering=1)
    pending = dict(save=False,stop=False)

    def request(sig,_):
        pending["save"] = True
        pending["stop"] |= sig!=signal.SIGUSR1

    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGUSR1):
        signal.signal(sig,request)
    begin = perf_counter()-elapsed

    def weights():
        return dict(model=agent.model.state_dict(),version=VERSION,step=step,updates=updates,
                    native_layout=config["native_layout"],configuration=config)

    def save():
        for f in files.values():
            f.flush()
        model = weights()
        full = dict(model,optimizer=agent.optim.state_dict(),policy_optimizer=agent.pi_optim.state_dict(),
                    scale=agent.scale.state_dict(),actual_cost=total_cost,numeric_failures=errors,
                    elapsed=perf_counter()-begin,evaluation_seconds=eval_time,
                    episodes=replay.num_eps,episode_boundaries=list(replay.episodes),
                    total_replay_rows=replay.total_rows,buffer=replay._buffer.state_dict() if replay.num_eps else None,
                    simulator=env.save(),plan_mean=agent.plan_mean.cpu(),rng=rng_state(),
                    collector=dict(trips=vars(coll.trips),arrays={k:v for k,v in vars(coll).items() if k!="trips"}),
                    offsets={k:v.tell() for k,v in files.items()})
        atomic_save(full,resume)

    last = perf_counter()
    last_step,last_cost = step,total_cost
    planner = defaultdict(float)
    plans = consecutive = 0
    cadence = 100_000
    if not smoke:
        for mark in MILESTONES:
            if mark<=step:
                b=perf_counter()
                evaluation(root,mark,MODES if mark==stop else ("full_spowl",))
                eval_time += perf_counter()-b
    try:
        while step<stop:
            boundary = min(stop,(step//cadence+1)*cadence)
            count = min(env.size,boundary-step)
            if step < cfg.seed_steps:
                count = min(count,8,cfg.seed_steps-step)
                action = env.rng.uniform(-1,1,(env.size,2)).astype(np.float32)
                enabled = np.arange(env.size)<count
            else:
                first = coll.trips.length==0
                action,mean,stats,bad,diag = agent.step_actions(env.obs,first)
                active = np.arange(env.size)<count
                enabled = active & ~bad
                for i in np.flatnonzero(active & bad):
                    row = dict(**env.identity(i),ego_steps=step,native_tick=int(env.ticks[i]),
                               observation=finite_values(env.obs[i]),policy_action=finite_values(diag[0][i].cpu().numpy()),
                               plan_action=finite_values(diag[1][i].cpu().numpy()),
                               planning=dict(zip(TELEMETRY,finite_values(stats[i]))))
                    write_jsonl(files["numeric_failures"],row)
                    env.open(i)
                    coll.trips.begin(env,i)
                    coll.obs[i,0]=env.obs[i]
                    agent.plan_mean[:,i].zero_()
                    errors += 1
                idx = np.flatnonzero(enabled)
                agent.plan_mean[:,idx] = mean[:,idx]
                plans += count
                for col,key in enumerate(TELEMETRY):
                    column = stats[active,col]
                    finite = np.isfinite(column)
                    planner[key] += float(column[finite].sum())
                    planner[key+"_n"] += int(finite.sum())
            if not enabled.any():
                consecutive += 1
                if consecutive>=16:
                    raise RuntimeError("Persistent nonfinite policy on every active lane")
                continue
            consecutive = 0
            step += int(enabled.sum())
            coll.append(env,action,enabled,replay,files["episodes"],step)
            total_cost += int(np.isin(env.stats["event"][enabled],[1,2]).sum())
            if step>=cfg.seed_steps:
                while updates<step:
                    n = min(32,step-updates)
                    batches = UpdateBatches(replay.sample_updates(n),replay)
                    for _ in range(n):
                        metrics = agent.update(batches)
                    updates += n
            if env.measured_steps!=step:
                raise RuntimeError("Native target transition accounting changed")
            now = perf_counter()
            if now-last>=30 or step==boundary or step==cfg.seed_steps or pending["save"]:
                raw = {k:float(v) for k,v in metrics.items()}
                if not np.isfinite(list(raw.values())).all():
                    raise ValueError(f"Nonfinite training update at {step}")
                if metrics and int(raw["actor_update_count"])!=updates:
                    raise ValueError("Missing Adam or multiplier updates")
                means = {k:planner[k]/planner[k+"_n"] if planner[k+"_n"] else None for k in TELEMETRY}
                row = dict(ego_steps=step,updates=updates,elapsed_seconds=now-begin,
                           sps=(step-last_step)/(now-last),online_episodes=replay.num_eps,
                           mean_actual_cost=(total_cost-last_cost)/(step-last_step),
                           planning_rows=plans,planning=means,**raw)
                write_jsonl(files["training"],row)
                print(f"{step:,}/{stop:,} steps | {updates:,} updates | {row['sps']:.1f} SPS | "
                      f"lambda={raw.get('lagrange_multiplier')} mu={raw.get('penalty_multiplier')} "
                      f"accept={means['plan_accepted']}",flush=True)
                last,last_step,last_cost = now,step,total_cost
                planner.clear()
                plans=0
            if step in MILESTONES or step==stop:
                file = root/"checkpoints"/f"step-{step:08d}.pt"
                atomic_save(weights(),file)
                if step==stop:
                    atomic_save(weights(),root/"checkpoints/final.pt")
            if step==boundary or step==stop or pending["save"]:
                save()
                pending["save"] = False
                if pending["stop"]:
                    return False
            if not smoke and step in MILESTONES:
                b=perf_counter()
                evaluation(root,step,MODES if step==stop else ("full_spowl",))
                eval_time += perf_counter()-b
                last=perf_counter()
        atomic_json(root/"logs/complete.json",dict(steps=step,updates=updates,seconds=perf_counter()-begin,
                    evaluation_seconds=eval_time,actual_cost=total_cost,numeric_failures=errors,
                    ddr_component_means=dict(zip(env.columns,env.component_sum/step)),
                    gpu=config["gpu"],cost_limit=config["spowl"]["cost_limit"],
                    metrics={k:float(v) for k,v in metrics.items()}))
        return True
    finally:
        for f in files.values():
            if not f.closed:
                f.close()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    sys.exit(0 if train(ROOT/"smoke" if a.smoke else ROOT,2048 if a.smoke else 10_000_000,a.smoke) else 75)
