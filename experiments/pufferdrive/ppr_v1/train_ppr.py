import argparse
import json
import os
import random
import signal
from time import perf_counter
from unittest.mock import patch

from settings import *
from common.parser import cfg_to_dataclass
from common.seed import set_seed
from omegaconf import OmegaConf
from trainer.pufferdrive import BatchedTDMPC2, atomic_save, write_jsonl
from replay_mix import ReplaySource
import validation as native_validation

VERSION = "ppr-v1-permanent-128-128"
CKPT = ROOT / "checkpoints"
RESUME = CKPT / "resume.pt"
METRICS = ("positive", "goal", "far_clean_goal")

def format_counts(x):
    return {f"{source}_{metric}":float(x[i,j]) for i,source in enumerate(("ppo","online")) for j,metric in enumerate(METRICS)}

def publish_link(src,dest):
    tmp=dest.with_suffix(".link")
    tmp.unlink(missing_ok=True)
    os.link(src,tmp)
    tmp.replace(dest)

def train(budget):
    if budget not in (2_000_000,10_000_000): raise ValueError("Supported initial and extension budgets: 2M or 10M")
    stages=STAGES if budget==STAGES[-1] else (*STAGES,5_000_000,10_000_000)
    done_file=ROOT/"logs"/f"complete-{budget}.json"
    if done_file.exists(): return True
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high");torch.backends.cudnn.benchmark=True
    manifest=OFFLINE/"manifest.json"
    meta=json.loads(manifest.read_text())
    set_seed(BASE["seed"])
    env=MixedBatch(BASE["drive_map_dir"],BASE["drive_envs"],BASE["seed"],BASE["drive_workers"])
    settings=dict(BASE,steps=budget,obs_shape={"state":list(env.observation_space.shape)},action_dim=env.action_space.shape[0],
                  drive_output=str(ROOT),work_dir=str(ROOT),drive_eval_steps=list(stages),drive_validation_ids=str(ROOT/"configs/validation-map-ids.json"))
    cfg=cfg_to_dataclass(OmegaConf.create(settings))
    agent=BatchedTDMPC2(cfg,env.size)
    if cfg.batch_size!=256 or cfg.horizon!=3 or agent.discount!=.95 or cfg.seed_steps!=1000:raise ValueError("Native learner protocol mismatch")
    info=dict(REFERENCE,tdmpc2=settings,replay_version=VERSION,source_native_config=str(NATIVE/"configs/resolved.json"),
              offline_manifest=str(manifest),offline_transitions=meta["transitions"],offline_batch=128,online_batch=128,
              online_capacity=cfg.buffer_size,pretraining_updates=0)
    cfgpath=ROOT/"configs"/("resolved.json" if budget==2_000_000 else "extend-10m.json")
    if cfgpath.exists() and json.loads(cfgpath.read_text())!=info:raise ValueError("Different experiment configuration")
    atomic_json(cfgpath,info)
    source=ReplaySource(cfg,manifest);online=source.online
    collect=Collector(env)
    step=updates=0;elapsed=0.
    total=np.zeros((2,3),dtype=np.int64)
    files={k:(ROOT/"logs"/(k+".jsonl")).open("a+",buffering=1) for k in ("training","episodes","first-100")}
    if RESUME.is_file():
        s=torch.load(RESUME,mmap=True,map_location="cpu",weights_only=False)
        if s["version"]!=VERSION or s["offline_manifest"]!=str(manifest) or s["offline_transitions"]!=meta["transitions"]:
            raise ValueError("Cannot restore this mixed-replay run")
        agent.load(s);agent.optim.load_state_dict(s["optimizer"]);agent.pi_optim.load_state_dict(s["policy_optimizer"])
        agent.scale.load_state_dict(s["scale"])
        if s["episodes"]: online.restore(s)
        env.restore(s["simulator"]);agent.plan_mean.copy_(s["plan_mean"])
        collect.trips.__dict__.update(s["collector"]["trips"])
        for name,value in s["collector"]["arrays"].items():setattr(collect,name,value)
        step,updates,elapsed=s["step"],s["updates"],s["elapsed"];total[:]=s["window_totals"]
        random.setstate(s["python_rng"]);np.random.set_state(s["numpy_rng"])
        torch.set_rng_state(s["torch_rng"]);torch.cuda.set_rng_state(s["cuda_rng"])
        for k,f in files.items():
            pos=s["log_offsets"][k]
            if f.tell()<pos:raise ValueError("Missing committed log records")
            f.truncate(pos);f.seek(0,2)
        del s
        print("Resuming at",step,flush=True)
    elif any(f.tell() for f in files.values()):
        # Preserve only this run's interrupted pre-checkpoint attempt.
        for k,f in list(files.items()):
            f.close();path=ROOT/"logs"/(k+".jsonl");path.replace(path.with_name(f"{k}-interrupted-{path.stat().st_mtime_ns}.jsonl"))
            files[k]=path.open("a+",buffering=1)
    start=perf_counter()-elapsed
    marks={"save":False,"stop":False}
    def request(sig,frame):
        marks["save"]=True;marks["stop"]|=sig!=signal.SIGUSR1
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):signal.signal(sig,request)
    def finish_stage_weights():
        path=CKPT/f"step-{step:08d}.pt"
        if not path.exists():atomic_save(dict(model=agent.model.state_dict(),step=step,updates=updates,gamma=agent.discount,version=VERSION),path)
        if step in (2_000_000,10_000_000):
            publish_link(path,CKPT/("final.pt" if step==2_000_000 else "final-10m.pt"))
            publish_link(RESUME,CKPT/f"resume-{step:08d}.pt")
    def save():
        for f in files.values():f.flush()
        s=dict(version=VERSION,step=step,updates=updates,elapsed=perf_counter()-start,model=agent.model.state_dict(),
               optimizer=agent.optim.state_dict(),policy_optimizer=agent.pi_optim.state_dict(),scale=agent.scale.state_dict(),
               episodes=online.num_eps,episode_boundaries=list(online.episodes),total_replay_rows=online.total_rows,
               buffer=online._buffer.state_dict() if online.num_eps else None,window_totals=total.copy(),
               offline_manifest=str(manifest),offline_transitions=meta["transitions"],
               simulator=env.save(),collector=dict(trips=vars(collect.trips),arrays={k:v for k,v in vars(collect).items() if k!="trips"}),
               plan_mean=agent.plan_mean.cpu(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
               torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),log_offsets={k:f.tell() for k,f in files.items()})
        atomic_save(s,RESUME)
        if step in stages:finish_stage_weights()
        print(f"Saved mixed-replay state at {step:,} ego steps",flush=True)

    def validate():
        if step in stages:
            finish_stage_weights()
            # The native evaluator looks up its destination through module globals.
            # Scope these to this process and call its original evaluation function.
            with patch.object(native_validation,"ROOT",ROOT), patch.object(native_validation,"STAGES",stages):
                if not native_validation.validation_path(step).exists():
                    native_validation.evaluate(agent,cfg,env.network,step)
    try:
        validate()
        last_time,last_step,last_updates=perf_counter(),step,updates
        interval=np.zeros_like(total);last_metrics={}
        lanes=np.arange(env.size)
        print("Training from online step",step,"with 500,000 frozen PPO transitions; warmup",cfg.seed_steps,flush=True)
        while step<budget:
            next_stage=next(s for s in stages if s>step)
            backup=(step//cfg.drive_checkpoint_freq+1)*cfg.drive_checkpoint_freq
            count=min(env.size,next_stage-step,backup-step)
            if step<cfg.seed_steps:
                count=min(count,8,cfg.seed_steps-step)
                action=env.rng.uniform(-1,1,(env.size,2)).astype(np.float32)
            else:action=agent.act_batch(env.obs,collect.trips.length==0,active=count)
            step+=count
            collect.append(env,action,lanes<count,online,files["episodes"],step)
            if step>=cfg.seed_steps:
                while updates<step:
                    n=min(32,step-updates)
                    batches,hits=source.updates(n)
                    # Exactly n calls through the upstream public entry point, no extra optimizer or sampling passes.
                    for _ in range(n):last_metrics=agent.update(batches)
                    if updates<100:
                        prefix=hits[:min(n,100-updates)].cpu().numpy()
                        for i,row in enumerate(prefix):
                            write_jsonl(files["first-100"],dict(update=updates+i+1,ego_steps=step,ppo_windows=128,online_windows=128,**format_counts(row)))
                    inc=hits.sum(0).cpu().numpy()
                    total+=inc;interval+=inc;updates+=n
            now=perf_counter()
            if now-last_time>=30 or step in stages or step in (8,cfg.seed_steps) or step==backup or marks["save"]:
                n=updates-last_updates
                row=dict(ego_steps=step,updates=updates,elapsed_seconds=now-start,sps=(step-last_step)/max(now-last_time,1e-9),
                         replay_episodes=online.num_eps,background_actions=env.bg_actions,measured_updates=n,
                         ppo_windows_per_update=128 if n else 0,online_windows_per_update=128 if n else 0,
                         **format_counts(interval/max(n,1)),**last_metrics)
                write_jsonl(files["training"],row)
                print(f"PPR-v1 {step:,}/{budget:,} | {updates:,} updates | {row['sps']:.1f} ego SPS",flush=True)
                last_time,last_step,last_updates=now,step,updates; interval.fill(0)
            if step==backup or step in stages or step==cfg.seed_steps or marks["save"]:
                save();marks["save"]=False
                if marks["stop"]:return False
            validate()
        atomic_json(done_file,dict(ego_steps=step,updates=updates,elapsed_seconds=perf_counter()-start,replay_episodes=online.num_eps,
                                   window_totals=total.tolist(),window_means=format_counts(total/updates),resume=str(RESUME),
                                   model=str(CKPT/("final.pt" if budget==2_000_000 else "final-10m.pt"))))
        return True
    finally:
        env.close()
        for f in files.values():f.close()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=2_000_000)
    raise SystemExit(0 if train(parser.parse_args().steps) else 75)
