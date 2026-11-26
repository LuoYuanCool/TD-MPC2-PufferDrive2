"""Native target collector, frozen multiagent PPO and vanilla TD-MPC2 with one DDR replay reward."""
import argparse
import os
import signal
import subprocess
import sys
from time import perf_counter
from native_reward_env import B, DenseBatch, PARAMS, HEADER
from offline_common import *
from training import Collector
from replay_mix import UpdateBatches
from trainer.pufferdrive import BatchedReplay

CK=B/"checkpoints";RESUME=CK/"resume.pt"
VERSION="native-multiagent-ddr-v1-online"
MILESTONES=(100000,250000,500000,1000000,2000000,2500000,3000000,5000000,8000000,10000000)

def run(stop):
    complete=B/"logs"/f"complete-{stop}.json"
    if complete.exists():return True
    extending=stop==10000000
    if extending and not (RESUME.is_file() and (CK/"resume-2m-backup.pt").is_file()):
        raise RuntimeError("The online 2M resume and its independent backup are required")
    if not (B/"logs/smoke.json").exists():raise RuntimeError("DDR lifecycle smoke not complete")
    initialize()
    cfg=config(B);env=DenseBatch(cfg.drive_map_dir,cfg.drive_envs,cfg.seed,cfg.drive_workers)
    if (env.observation_space.shape!=tuple(BASE["obs_shape"]["state"]) or cfg.steps!=10000000 or
            cfg.buffer_size!=1000000 or cfg.horizon!=3 or cfg.rho!=.5):raise ValueError("Native config differs")
    agent=BatchedTDMPC2(cfg,env.size)
    if agent.discount!=.95:raise ValueError("Unexpected native discount")
    record=dict(tdmpc2=dict(BASE,drive_output=str(B),work_dir=str(B),drive_reward_mode="ddr-v1"),source=str(NATIVE/"configs/resolved.json"),
                schedule_steps=cfg.steps,phase_stop=stop,replay_reward="DDR-v1",validation_return="PufferDrive native",
                milestones=MILESTONES,header=str(HEADER),original_ddr_parameters=read(PARAMS),ppo_weights=read(NATIVE/"configs/resolved.json")["ppo_checkpoint"],
                replay="single online FIFO",components=env.columns)
    atomic_json(B/"configs"/("resolved.json" if stop==2000000 else "extension.json"),record)
    buffer=BatchedReplay(cfg);collector=Collector(env)
    log_dir=B/"logs"/"extension" if extending else B/"logs"
    log_dir.mkdir(exist_ok=True)
    fs={k:(log_dir/(k+".jsonl")).open("a+",buffering=1) for k in ("training","episodes")}
    step=updates=0;elapsed=0.
    if RESUME.exists():
        s=load(RESUME)
        if s["version"]!=VERSION:raise ValueError("Unexpected snapshot")
        initial_extension=extending and s.get("log_phase")!="2m-to-10m"
        if initial_extension:
            if (s["step"],s["updates"])!=(2_000_000,2_000_000) or s["step"]<cfg.seed_steps:
                raise RuntimeError("Unexpected initial extension counters")
            if read(B/"configs/resolved.json")["original_ddr_parameters"]!=read(PARAMS):
                raise RuntimeError("DDR-v1 parameter mismatch")
        if extending:
            required=("model","optimizer","policy_optimizer","scale","buffer","simulator","collector","rng","plan_mean")
            if any(k not in s for k in required) or not s["episodes"] or not s["buffer"]:
                raise RuntimeError("Incomplete training checkpoint")
        restore_agent(agent,s)
        if s["episodes"]:buffer.restore(s)
        sim=s["simulator"]
        reset=any(key not in sim for key in ("h","c","ddr_lives"))
        if reset:
            if not initial_extension:raise RuntimeError("Missing interaction state beyond initial extension boundary")
            for i,map_id in enumerate(sim["maps"]):env.open(i,int(map_id))
            env.measured_steps=sim["measured_steps"]
            env.component_sum[:]=sim["component_sum"]
            env.rng.bit_generator.state=sim["rng"]
            env.bg_actions,env.bg_resets,env.map_switches=sim["counts"]
            collector=Collector(env)
        else:
            agent.plan_mean.copy_(s["plan_mean"]);env.restore(sim)
            collector.trips.__dict__.update(s["collector"]["trips"])
            for n,v in s["collector"]["arrays"].items():setattr(collector,n,v)
        step=s["step"];updates=s["updates"];elapsed=s["elapsed"];restore_rng(s["rng"])
        if initial_extension:
            saved_lr=[[g["lr"] for g in s[k]["param_groups"]] for k in ("optimizer","policy_optimizer")]
            live_lr=[[g["lr"] for g in opt.param_groups] for opt in (agent.optim,agent.pi_optim)]
            if (saved_lr!=live_lr or len(buffer._buffer._storage)!=cfg.buffer_size or
                not torch.equal(agent.scale.value.cpu(),s["scale"]["value"]) or
                not all(opt.state for opt in (agent.optim,agent.pi_optim))):
                raise RuntimeError("Optimizer, normalization or Replay restore failed")
            target={k:v for k,v in s["model"].items() if k.startswith("_target_Qs_params.") and torch.is_tensor(v)}
            live=agent.model.state_dict()
            if not target or any(not torch.equal(live[k].cpu(),v) for k,v in target.items()):
                raise RuntimeError("Target Q restore failed")
            receipt=dict(step=step,updates=updates,restored_elapsed=elapsed,environment_reset=reset,
                         lrs=live_lr,scale=agent.scale.value.item(),seed_steps=cfg.seed_steps,
                         replay_rows=len(buffer._buffer._storage),replay_episodes_retained=len(buffer.episodes),
                         committed_episodes=buffer.num_eps,lstm_shape=list(env.h.shape),
                         ddr_cache_shape=list(env.dense.life.shape),plan_shape=list(agent.plan_mean.shape),
                         simulator_lanes=env.size,restored_target_tensors=len(target))
            atomic_json(log_dir/"resume-2m.json",receipt)
            print("Restored 2M online training:",receipt,flush=True)
        for k,f in fs.items():
            offset=0 if initial_extension else s["offsets"][k]
            if f.tell()<offset:raise RuntimeError("Missing committed logs")
            if f.tell()!=offset:f.truncate(offset)
            f.seek(0,2)
        del s
    started=perf_counter()-elapsed
    pending={"save":False,"stop":False}
    def request(sig,_):
        pending["save"]=True;pending["stop"]|=sig!=signal.SIGUSR1
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):signal.signal(sig,request)
    def checkpoint():
        for f in fs.values():f.flush()
        state=dict(**state_dict(agent),version=VERSION,step=step,updates=updates,elapsed=perf_counter()-started,
                   episodes=buffer.num_eps,episode_boundaries=list(buffer.episodes),total_replay_rows=buffer.total_rows,
                   buffer=buffer._buffer.state_dict() if buffer.num_eps else None,simulator=env.save(),
                   collector=dict(trips=vars(collector.trips),arrays={k:v for k,v in vars(collector).items() if k!="trips"}),
                   rng=rng_state(),plan_mean=agent.plan_mean.cpu(),offsets={k:f.tell() for k,f in fs.items()})
        if extending:state["log_phase"]="2m-to-10m"
        atomic_save(state,RESUME)
        if step in MILESTONES:
            dest=CK/f"step-{step:08d}.pt"
            if not dest.exists():atomic_save(dict(model=state["model"],version=VERSION,step=step,updates=updates,gamma=agent.discount),dest)
            if extending:
                archive=CK/f"resume-{step:08d}.pt"
                if not archive.exists():os.link(RESUME,archive)
            if step in (2000000,10000000):
                final=CK/("final.pt" if step==2000000 else "final-10m.pt")
                archive=CK/f"resume-{step:08d}.pt"
                if not final.exists():os.link(dest,final)
                if not archive.exists():os.link(RESUME,archive)
        print(f"Full native DDR replay and simulator saved at {step:,}",flush=True)
    def validate(step, actor=False):
        label="actor" if actor else "mppi"
        tag=f"{label}-{step:08d}"
        if not extending:
            return evaluate(B,agent,cfg,env.network,tag,"ego_steps",step,"Actor-only" if actor else "MPPI")
        path=B/"evaluations"/(tag+".json")
        if not path.exists():
            subprocess.run([sys.executable,"-u",str(B/"evaluate_extension.py"),str(step),label],check=True)
        return read(path)["metrics"]

    def stage():
        if step in MILESTONES:
            if not (CK/f"step-{step:08d}.pt").exists():checkpoint()
            m=validate(step)
            if extending and step==2500000:
                print(f"2.5M fixed validation | success={m['successes']}/256 | outside={m['outside_successes']}/224 | collision={m['collision_rate']:.2%} | offroad={m['offroad_rate']:.2%} | native return={m['episode_reward']:.4f}",flush=True)
    try:
        stage();last=perf_counter();last_step=step
        slots=np.arange(env.size);last_sum=env.component_sum.copy();metrics={}
        # Keep the compiled planner kernels independent of the optimizer CUDA graph's
        # allocator on resume. Fixed-validation calls use the original execution path.
        resume_first=step if extending else None
        if extending and step<stop:
            agent.batch_plan=torch.compile(agent._plan_batch,options={"triton.cudagraphs":False})
        while step<stop:
            nxt=min(next(k for k in MILESTONES if k>step),(step//cfg.drive_checkpoint_freq+1)*cfg.drive_checkpoint_freq,stop)
            count=min(env.size,nxt-step)
            if step<cfg.seed_steps:
                count=min(count,8,cfg.seed_steps-step)
                actions=env.rng.uniform(-1,1,(env.size,2)).astype(np.float32)
            else:actions=agent.act_batch(env.obs,collector.trips.length==0,active=count)
            step+=count
            collector.append(env,actions,slots<count,buffer,fs["episodes"],step)
            check_cuda=extending and step<=resume_first+64
            if check_cuda:torch.cuda.synchronize()
            if step>=cfg.seed_steps:
                while updates<step:
                    n=min(32,step-updates)
                    batches=UpdateBatches(buffer.sample_updates(n),buffer)
                    if check_cuda:torch.cuda.synchronize()
                    for _ in range(n):
                        metrics=agent.update(batches)
                        if check_cuda:torch.cuda.synchronize()
                    updates+=n
            if env.measured_steps!=step:raise RuntimeError("Target reward and ego step counters differ")
            now=perf_counter()
            if now-last>=30 or step==nxt or step in (8,cfg.seed_steps) or pending["save"]:
                means=(env.component_sum-last_sum)/(step-last_step)
                row=dict(ego_steps=step,updates=updates,elapsed_seconds=now-started,sps=(step-last_step)/max(now-last,1e-9),
                         ddr_components=dict(zip(env.columns,means)),online_episodes=buffer.num_eps,ppo_background_actions=env.bg_actions)
                write_jsonl(fs["training"],dict(**row,**metrics));print(f"Native DDR {step:,}/{stop:,} | {updates:,} updates | {row['sps']:.1f} ego SPS",flush=True)
                last=now;last_step=step;last_sum=env.component_sum.copy()
            if step==nxt or step==cfg.seed_steps or pending["save"]:
                checkpoint();pending["save"]=False
                if pending["stop"]:return False
            stage()
        stage_duration=perf_counter()-started
        validate(stop,actor=True)
        atomic_json(complete,dict(step=step,updates=updates,schedule_steps=cfg.steps,elapsed_through_mppi_seconds=stage_duration,
                    elapsed_including_actor_eval_seconds=perf_counter()-started,online_episodes=buffer.num_eps,
                    measured_steps=env.measured_steps,component_means=dict(zip(env.columns,env.component_sum/env.measured_steps)),
                    final=str(CK/("final.pt" if stop==2000000 else "final-10m.pt")),resume=str(RESUME)))
        return True
    finally:
        for f in fs.values():f.close()
        env.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stop-at",type=int,choices=[2000000,10000000],default=2000000)
    raise SystemExit(0 if run(p.parse_args().stop_at) else 75)

