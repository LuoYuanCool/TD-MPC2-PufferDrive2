"""Continue the 100k model only with complete windows from the sealed PPO teacher buffer."""
import os
import signal
from time import perf_counter
from offline_common import *
from replay_mix import FrozenReplay, UpdateBatches

CK=A/"checkpoints"
RESUME=CK/"resume.pt"

def run():
    if (A/"logs/complete.json").exists():return True
    initialize()
    src=PPR/"checkpoints/step-00100000.pt"
    start=load(src);end=load(PPR/"checkpoints/step-00500000.pt")
    origin,original_steps=start["updates"],start["step"]
    budget=end["updates"]-origin
    stages=(budget//8,3*budget//8,budget)
    cfg=config(A,ppr=True)
    agent=BatchedTDMPC2(cfg,cfg.drive_envs)
    if (cfg.batch_size,cfg.rho,cfg.horizon,cfg.seed,agent.discount)!=(256,.5,3,1,.95):raise ValueError("Unexpected base configuration")
    init_fields={k:k in start for k in ("optimizer","policy_optimizer","scale")}
    metadata=dict(source=str(src),start_updates=origin,end_updates=end["updates"],start_ego_steps=original_steps,
                  reference_end_ego_steps=end["step"],offline_update_budget=budget,offline_milestones=stages,
                  initialization_loaded=init_fields,source_config=str(PPR/"configs/resolved.json"),batch=256,
                  isolated_eval_seed=cfg.drive_eval_seed,ppo_buffer=str(OFFLINE/"manifest.json"),new_online_training_steps=0)
    atomic_json(A/"configs/experiment.json",metadata)
    del end
    replay=FrozenReplay(cfg,OFFLINE/"manifest.json",agent.device)
    log=(A/"logs/training.jsonl").open("a+",buffering=1)
    completed=0; elapsed=0.; update_seconds=0.
    if RESUME.exists():
        s=load(RESUME)
        restore_agent(agent,s); restore_rng(s["rng"])
        completed=s["offline_updates"];elapsed=s["elapsed_seconds"];update_seconds=s["update_seconds"]
        if log.tell()<s["log_offset"]:raise ValueError("Incomplete training log")
        log.truncate(s["log_offset"]);log.seek(0,2)
        del s
    else:
        restore_agent(agent,start)
    del start
    begun=perf_counter()-elapsed
    flags={"save":False,"stop":False}
    def request(sig,_):
        flags["save"]=True
        flags["stop"]|=sig!=signal.SIGUSR1
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):signal.signal(sig,request)
    def checkpoint():
        log.flush()
        state=dict(**state_dict(agent),offline_updates=completed,updates=origin+completed,
                   training_ego_steps=original_steps,rng=rng_state(),elapsed_seconds=perf_counter()-begun,
                   update_seconds=update_seconds,log_offset=log.tell())
        atomic_save(state,RESUME)
        if completed in stages:
            path=CK/f"update-{completed:06d}.pt"
            if not path.exists():
                atomic_save({k:v for k,v in state.items() if k not in ("rng","log_offset")},path)
            if completed==budget and not (CK/"final.pt").exists():os.link(path,CK/"final.pt")
    def stage():
        if completed in stages:
            if not (CK/f"update-{completed:06d}.pt").exists():checkpoint()
            evaluate(A,agent,cfg,None,f"mppi-{completed:06d}","offline_updates",completed,"MPPI")
    try:
        stage();last=perf_counter()
        while completed<budget:
            target=min(next(k for k in stages if k>completed),(completed//25000+1)*25000)
            tick=perf_counter()
            count=min(32,target-completed)
            batches=UpdateBatches(replay.sample_updates(count),replay)
            for _ in range(count):metrics=agent.update(batches)
            completed+=count
            now=perf_counter()
            update_seconds+=now-tick
            if now-last>=30 or completed==target or flags["save"]:
                row=dict(offline_updates=completed,cumulative_updates=origin+completed,training_ego_steps=original_steps,
                         elapsed_seconds=now-begun,**metrics)
                write_jsonl(log,row);print(f"Offline {completed:,}/{budget:,}, cumulative {origin+completed:,}",flush=True)
                last=now
            if completed==target or flags["save"]:
                checkpoint();flags["save"]=False
                if flags["stop"]:return False
                stage()
        evaluate(A,agent,cfg,None,"actor-final","offline_updates",budget,"Actor-only")
        atomic_json(A/"logs/complete.json",dict(**metadata,cumulative_updates=origin+completed,
                    training_ego_steps=original_steps,offline_updates=completed,update_loop_seconds=update_seconds,
                    elapsed_including_closed_loop_seconds=perf_counter()-begun))
        return True
    finally:log.close()

if __name__=="__main__":raise SystemExit(0 if run() else 75)

