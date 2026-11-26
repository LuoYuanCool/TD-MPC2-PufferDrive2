import json
import os
import signal
from time import perf_counter

import numpy as np
import torch
from reward_protocol import ROOT, config, evaluate, training_environment
from protocol_native import (BATCH, MAPS, MILESTONES, PREVIOUS, START_LR, STEPS, TRAIN_ENVS,
                             atomic_json, initialize, load, read, restore_rng, rng_state, save,
                             target_network)
from recurrent_ppo import Rollout, update


def main():
    complete=ROOT/"logs/complete.json"
    if complete.exists():return True
    initialize()
    torch.backends.cudnn.deterministic=True
    env=training_environment()
    model=target_network(env.envs[0])
    optimizer=torch.optim.Adam(model.parameters(),lr=START_LR,eps=PREVIOUS["adam_eps"])
    collector=Rollout(env,model)
    ck=ROOT/"checkpoints";latest=ck/"resume.pt"
    spec=config(env)
    if (env.cfg["num_maps"]!=10000 or env.action_space.shape!=(2,)
        or not np.all(env.action_space.low==-1) or not np.all(env.action_space.high==1)
        or any(p.requires_grad for p in env.network.parameters()) or any(s%BATCH for s in MILESTONES)):
        raise ValueError("Unexpected native target/background configuration")
    cfg_path=ROOT/"configs/resolved.json"
    if cfg_path.exists() and read(cfg_path)!=json.loads(json.dumps(spec)):raise ValueError("Run configuration changed")
    atomic_json(cfg_path,spec);atomic_json(ROOT/"configs/validation-map-ids.json",MAPS)
    step=rollouts=0;metrics={};elapsed=training_seconds=0.
    log=(ROOT/"logs/rollouts.jsonl").open("a+",buffering=1)
    if latest.exists():
        s=load(latest)
        model.load_state_dict(s["model"]);optimizer.load_state_dict(s["optimizer"])
        env.restore(s["simulator"]);collector.h.copy_(s["target_h"]);collector.c.copy_(s["target_c"])
        restore_rng(s["rng"]);step=s["ego_steps"];rollouts=s["rollouts"];metrics=s["metrics"]
        elapsed=s["elapsed"];training_seconds=s["training_seconds"]
        if log.tell()<s["log_offset"]:raise ValueError("Missing committed rollout metrics")
        log.truncate(s["log_offset"]);log.seek(0,2)
        del s
    elif log.tell():
        # Retain any interrupted attempt that never reached its first checkpoint.
        log.close();path=ROOT/"logs/rollouts.jsonl";path.rename(path.with_name(f"uncommitted-{path.stat().st_mtime_ns}.jsonl"))
        log=path.open("a+",buffering=1)
    started=perf_counter()-elapsed
    pending={"save":False,"stop":False}
    def request(sig,frame):
        pending["save"]=True;pending["stop"]|=sig!=signal.SIGUSR1
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):signal.signal(sig,request)
    def checkpoint():
        log.flush()
        save(latest,dict(ego_steps=step,rollouts=rollouts,metrics=metrics,model=model.state_dict(),
            optimizer=optimizer.state_dict(),rng=rng_state(),simulator=env.save(),
            target_h=collector.h.cpu(),target_c=collector.c.cpu(),elapsed=perf_counter()-started,
            training_seconds=training_seconds,log_offset=log.tell()))
    def stage():
        if step not in MILESTONES:return
        dest=ck/f"step-{step:08d}.pt"
        if not dest.exists():
            save(dest,dict(ego_steps=step,rollouts=rollouts,model=model.state_dict(),metrics=metrics))
        if step==STEPS and not (ck/"final.pt").exists():os.link(dest,ck/"final.pt")
        evaluate(model,env.network,step)
    try:
        stage();last=perf_counter();last_step=step
        print(f"Starting at {step:,}/{STEPS:,} target steps, {TRAIN_ENVS} scenes, {BATCH} target-only rows/rollout",flush=True)
        while step<STEPS:
            tick=perf_counter()
            model.eval()
            before=env.component_sum.copy()
            batch=collector.collect(model)
            means=(env.component_sum-before)/BATCH
            if env.measured_steps!=step+BATCH or not np.isclose(
                    batch["reward_mean"],means[env.ix["training_reward"]],atol=2e-7):
                raise RuntimeError("Target rollout and pre-respawn DDR reward disagree")
            model.train()
            metrics=update(model,optimizer,batch,step)
            training_seconds+=perf_counter()-tick
            step+=BATCH;rollouts+=1
            row=dict(ego_steps=step,rollouts=rollouts,elapsed_seconds=perf_counter()-started,
                     training_seconds=training_seconds,background_actions=env.bg_actions,
                     native_mean_step_reward=means[env.ix["native_reward"]],
                     ddr_mean_step_reward=batch["reward_mean"],component_means=dict(zip(env.columns,means)),**metrics)
            log.write(json.dumps(row,allow_nan=False)+"\n")
            now=perf_counter()
            if now-last>=30 or rollouts==1 or step in MILESTONES:
                print(f"Target PPO {step:,}/{STEPS:,} | {(step-last_step)/max(now-last,1e-9):.0f} target SPS | "
                      f"lr {metrics['lr']:.5g} | KL {metrics['approx_kl']:.5g} | "
                      f"std {metrics['action_std_long']:.4f}/{metrics['action_std_steer']:.4f}",flush=True)
                last=now;last_step=step
            if step%100000==0 or step in MILESTONES or pending["save"]:
                checkpoint();pending["save"]=False
                if pending["stop"]:return False
            stage()
        atomic_json(complete,dict(ego_steps=step,rollouts=rollouts,optimizer_steps=rollouts*spec["update_epochs"]*spec["recurrent_minibatches"],
                    training_seconds=training_seconds,elapsed_with_checkpoints_evaluations_seconds=perf_counter()-started,
                    background_actions=env.bg_actions,ppo_trainable_parameters=sum(p.numel() for p in model.parameters()),
                    measured_target_steps=env.measured_steps,
                    component_means=dict(zip(env.columns,env.component_sum/env.measured_steps)),
                    final_checkpoint=str(ck/"final.pt"),resume=str(latest)))
        return True
    finally:env.close();log.close()

if __name__=="__main__":raise SystemExit(0 if main() else 75)

