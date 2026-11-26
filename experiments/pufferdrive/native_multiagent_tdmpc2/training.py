"""One original TD-MPC2 update per target step in official native multiagent Drive."""
import json
import os
import random
import signal
import sys
from time import perf_counter

from paths import ROOT, PROJECT, HISTORY, PUFFER, STAGES
os.chdir(PUFFER)
import numpy as np
import torch
from tensordict import TensorDict
from omegaconf import OmegaConf
from common.parser import cfg_to_dataclass
from common.seed import set_seed
from trainer.pufferdrive import BatchedTDMPC2, BatchedReplay, atomic_save, write_jsonl
from mixed_env import MixedBatch, NATIVE_CONFIG, PPO_CHECKPOINT, PPO_RECORD
from validation import atomic_json, evaluate, validation_path, ensure_curve
from trips import Trips

RESUME = ROOT/"checkpoints/resume/latest.pt"
MODEL = ROOT/"checkpoints"
LOGS = ROOT/"logs"
VERSION = "native-multiagent-frozen-continuous-ppo-v1"

def configure():
    base=json.loads((HISTORY/"configs/tdmpc2-seed-1.json").read_text())
    set_seed(base["seed"])
    env=MixedBatch(base["drive_map_dir"],base["drive_envs"],base["seed"],base["drive_workers"])
    settings=dict(base,task="pufferdrive-native-multiagent",task_title="PufferDrive native multiagent",
                  tasks=["pufferdrive-native-multiagent"],obs_shape={"state":list(env.observation_space.shape)},
                  action_dim=env.action_space.shape[0],episode_length=env.max_steps,drive_output=str(ROOT),
                  work_dir=str(ROOT),drive_adapter_version=VERSION,drive_reward_mode="native",
                  drive_validation_ids=str(ROOT/"configs/validation-map-ids.json"),drive_eval_steps=list(STAGES))
    cfg=cfg_to_dataclass(OmegaConf.create(settings))
    record=dict(tdmpc2=settings,source=str(HISTORY/"configs/tdmpc2-seed-1.json"),
                pufferdrive=dict(NATIVE_CONFIG["env"], map_dir=cfg.drive_map_dir),
                validation_termination_mode=0,ppo_checkpoint=str(PPO_CHECKPOINT),ppo_step=PPO_RECORD["agent_steps"],
                ppo_seed=NATIVE_CONFIG["train"]["seed"],background_inference="eval mode, tanh(mean), frozen per-agent recurrent state",
                target="valid controllable WOMD SDC, otherwise first valid officially controllable slot",
                train_step_unit="one action and native transition of one target",gpu=torch.cuda.get_device_name(0))
    path=ROOT/"configs/resolved.json"
    if path.exists() and record!=json.loads(path.read_text()):
        raise ValueError("Saved mixed experiment configuration differs from this run")
    atomic_json(path,record)
    return cfg,env


class Collector:
    def __init__(self,env):
        self.trips=Trips(env)
        shape=(env.size,env.max_steps+1)
        self.obs=np.zeros((*shape,env.width),dtype=np.float32)
        self.actions=np.full((*shape,2),np.nan,np.float32)
        self.rewards=np.full(shape,np.nan,np.float32)
        self.term=np.full(shape,np.nan,np.float32)
        self.trunc=np.zeros(shape,np.bool_)
        self.event=np.zeros(shape,np.uint8)
        self.obs[:,0]=env.obs

    def append(self,env,actions,enabled,buffer,log,step):
        obs,rewards,terms,truncs=env.step(actions,enabled)
        self.trips.observe(env,enabled)
        ids=np.flatnonzero(enabled)
        pos=self.trips.length[ids]
        self.obs[ids,pos]=obs[ids]
        self.actions[ids,pos]=actions[ids]
        self.rewards[ids,pos]=rewards[ids]
        self.term[ids,pos]=terms[ids]
        self.trunc[ids,pos]=truncs[ids]
        self.event[ids,pos]=env.stats["event"][ids]
        for i in np.flatnonzero(enabled & (terms|truncs)):
            row=self.trips.result(env,i,terms[i],truncs[i])
            row.update(ego_steps=step,replay_episode=buffer.num_eps)
            write_jsonl(log,row)
            end=self.trips.length[i]+1
            trajectory={name:torch.from_numpy(a[i,:end].copy()) for name,a in (
                ("obs",self.obs),("action",self.actions),("reward",self.rewards),("terminated",self.term),
                ("truncated",self.trunc),("event",self.event))}
            trajectory["initial_goal_distance"]=torch.full((end,),row["start_goal_distance"],dtype=torch.float32)
            trajectory["clean_goal"]=torch.full((end,),not (row["collision_rate"] or row["offroad_rate"]),dtype=torch.bool)
            buffer.add(TensorDict(trajectory,batch_size=(end,)))
            self.obs[i,0]=env.obs[i]
            self.trips.begin(env,i)


def validate_from_current(agent,cfg,env,step):
    if step in STAGES and not validation_path(step).exists():
        evaluate(agent,cfg,env.network,step)

def train():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark=True
    cfg,env=configure()
    agent=BatchedTDMPC2(cfg,env.size)
    if agent.discount!=0.95 or cfg.steps!=10_000_000:
        raise ValueError("Unexpected learner configuration")
    buffer=BatchedReplay(cfg)
    collect=Collector(env)
    elapsed=0.
    step=updates=0
    files={key:(LOGS/f"{key}.jsonl").open("a+", buffering=1) for key in ("training","episodes")}
    if RESUME.exists():
        saved=torch.load(RESUME,mmap=True,map_location="cpu",weights_only=False)
        if saved["adapter"]!=VERSION:
            raise ValueError("Incompatible experiment checkpoint")
        agent.load(saved)
        agent.optim.load_state_dict(saved["optimizer"])
        agent.pi_optim.load_state_dict(saved["policy_optimizer"])
        agent.scale.load_state_dict(saved["scale"])
        if saved["episodes"]:
            buffer.restore(saved)
        agent.plan_mean.copy_(saved["plan_mean"])
        env.restore(saved["simulator"])
        packed=saved["collector"]
        if isinstance(packed,dict):
            collect.trips.__dict__.update(packed["trips"])
            for name,value in packed["arrays"].items():
                setattr(collect,name,value)
        else:
            collect=packed
        step,updates,elapsed=saved["step"],saved["updates"],saved["elapsed"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        for key,f in files.items():
            if f.tell()<saved["log_offsets"][key]:
                raise ValueError(f"Missing training log {key}")
            f.truncate(saved["log_offsets"][key])
            f.seek(0,2)
        del saved
        print(f"Resumed native simulator, PPO LSTM, TD-MPC2 optimizers and Replay at {step:,}",flush=True)
    elif any(f.tell() for f in files.values()):
        for name,f in files.items():
            f.close()
            path=LOGS/f"{name}.jsonl"
            path.replace(LOGS/f"{name}-interrupted-{path.stat().st_mtime_ns}.jsonl")
            files[name]=path.open("a+",buffering=1)
    started=perf_counter()-elapsed
    print(f"Native official Drive: {env.size} scenes, {env.width} native features, "
          f"{sum(x.active for x in env.layouts)-env.size} background PPO cars at launch, "
          f"{agent.model.total_params:,} target trainable parameters, {cfg.steps:,} ego steps",flush=True)
    print(f"Frozen background PPO: {PPO_CHECKPOINT}",flush=True)
    marks=dict(save=False,stop=False)
    def request(sig,frame):
        marks["save"]=True
        if sig!=signal.SIGUSR1:
            marks["stop"]=True
    for sig in (signal.SIGUSR1,signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,request)

    def checkpoint():
        for f in files.values():
            f.flush()
        state=dict(model=agent.model.state_dict(),optimizer=agent.optim.state_dict(),policy_optimizer=agent.pi_optim.state_dict(),
                   scale=agent.scale.state_dict(),step=step,updates=updates,elapsed=perf_counter()-started,adapter=VERSION,
                   buffer=buffer._buffer.state_dict() if buffer.num_eps else None,episodes=buffer.num_eps,
                   episode_boundaries=list(buffer.episodes),total_replay_rows=buffer.total_rows,
                   simulator=env.save(),collector=dict(trips=vars(collect.trips),arrays={k:v for k,v in vars(collect).items() if k!="trips"}),
                   plan_mean=agent.plan_mean.cpu(),
                   python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state(),log_offsets={k:f.tell() for k,f in files.items()})
        atomic_save(state,RESUME)
        if step in STAGES:
            archive=RESUME.parent/f"step-{step:08d}.pt"
            link=archive.with_suffix(".link")
            link.unlink(missing_ok=True)
            os.link(RESUME,link)
            link.replace(archive)
            atomic_save(dict(model=state["model"],step=step,updates=updates,adapter=VERSION,
                             elapsed_seconds=state["elapsed"],gamma=agent.discount),
                        MODEL/f"step-{step:08d}.pt")
        print(f"Saved full state at {step:,} target steps, {buffer.num_eps:,} replay episodes",flush=True)

    try:
        if step in STAGES and (not (MODEL/f"step-{step:08d}.pt").is_file() or not (RESUME.parent/f"step-{step:08d}.pt").is_file()):
            # Recover a milestone if a prior process ended after publishing latest.pt.
            checkpoint()
        validate_from_current(agent,cfg,env,step)
        recent_time,recent_step=perf_counter(),step
        last_info={}
        slots=np.arange(env.size)
        while step<cfg.steps:
            next_mark=min((v for v in STAGES if v>step),default=cfg.steps)
            next_backup=(step//cfg.drive_checkpoint_freq+1)*cfg.drive_checkpoint_freq
            active=min(env.size,next_mark-step,next_backup-step)
            if step<cfg.seed_steps:
                active=min(active,8,cfg.seed_steps-step)
                actions=env.rng.uniform(-1,1,(env.size,2)).astype(np.float32)
            else:
                actions=agent.act_batch(env.obs,collect.trips.length==0,active=active)
            step+=active
            collect.append(env,actions,slots<active,buffer,files["episodes"],step)
            if step>=cfg.seed_steps:
                while updates<step:
                    samples=buffer.sample_updates(min(32,step-updates))
                    for batch in samples.unbind(0):
                        torch.compiler.cudagraph_mark_step_begin()
                        last_info=agent._update(*buffer._prepare_batch(batch))
                        updates+=1
            now=perf_counter()
            if now-recent_time>=30 or step in STAGES or step==cfg.seed_steps or step==8:
                elapsed=now-started
                record=dict(ego_steps=step,updates=updates,elapsed_seconds=elapsed,sps=(step-recent_step)/max(1e-9,now-recent_time),
                            replay_episodes=buffer.num_eps,ppo_background_actions=env.bg_actions,
                            ppo_hidden_resets=env.bg_resets,scene_replacements=env.map_switches)
                write_jsonl(files["training"],dict(**record,**last_info))
                print(f"Target {step:,}/{cfg.steps:,} | {updates:,} updates | {record['sps']:.1f} ego SPS | "
                      f"{env.bg_actions:,} background decisions",flush=True)
                recent_time,recent_step=now,step
            if step==next_backup or step in STAGES or marks["save"] or step==cfg.seed_steps:
                checkpoint()
                marks["save"]=False
                if marks["stop"]:
                    return False
            validate_from_current(agent,cfg,env,step)
        ensure_curve()
        atomic_json(LOGS/"complete.json",dict(ego_steps=step,updates=updates,replay_episodes=buffer.num_eps,
                    background_actions=env.bg_actions,background_hidden_resets=env.bg_resets,
                    elapsed_seconds=perf_counter()-started,final_checkpoint=str(MODEL/f"step-{step:08d}.pt")))
        return True
    finally:
        for f in files.values():
            f.close()
        env.close()

if __name__=="__main__":
    sys.exit(0 if train() else 75)
