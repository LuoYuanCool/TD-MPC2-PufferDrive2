"""Shared native scene, target identity and official TanhDrive policy."""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT.parent / "native_multiagent_tdmpc2"
DDR = ROOT.parent / "native_multiagent_ddr_v1"
sys.path.insert(0, str(NATIVE))
from paths import PUFFER, PPO

os.chdir(PUFFER)
from mixed_env import (MixedBatch, Recurrent, continuous_ppo, rng_copy,
                       NATIVE_CONFIG, PPO_CHECKPOINT, PPO_RECORD)
from trips import Trips
from validation import atomic_csv, atomic_json, summarize

def read(path):
    return json.loads(path.read_text())

NATIVE_RUN = read(NATIVE / "configs/resolved.json")
ENV = NATIVE_RUN["tdmpc2"]
MAPS = read(NATIVE / "configs/validation-map-ids.json")
PREVIOUS = read(ROOT.parent / "sdc_ppo/config.json")
STEPS = 10_000_000
MILESTONES = (1_000_000, 2_000_000, 5_000_000, 8_000_000, STEPS)
TRAIN_ENVS = 125
WORKERS = 16
HORIZON = NATIVE_CONFIG["train"]["rollout_horizon"]
BATCH = TRAIN_ENVS * HORIZON
MINIBATCHES = 8
SEED = 1
START_LR = 3e-4
ENTROPY = NATIVE_CONFIG["train"]["ent_coef"]
GAMMA, LAMBDA = 0.98, 0.95
CLIP, VALUE_COEF = 0.2, 0.5
EPOCHS = PREVIOUS["update_epochs"]
DEVICE = torch.device("cuda:0")

def initialize():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(DEVICE)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

def target_network(driver):
    # Construct the official policy independently of MixedBatch.network, the background.
    base = continuous_ppo.TanhDrive(driver, **NATIVE_CONFIG["policy"])
    return Recurrent(driver, base, **NATIVE_CONFIG["rnn"]).to(DEVICE)

def zeros(n, model):
    h = torch.zeros(n, model.hidden_size, device=DEVICE)
    return h, torch.zeros_like(h)

def infer(model, obs, h, c):
    state = {"lstm_h":h,"lstm_c":c}
    distribution, value = model.forward_eval(obs, state)
    return distribution, value.reshape(-1), state["lstm_h"], state["lstm_c"]

def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                numpy=np.random.get_state(), python=random.getstate(), libc=rng_copy())

def restore_rng(saved):
    torch.set_rng_state(saved["torch"]);torch.cuda.set_rng_state(saved["cuda"])
    np.random.set_state(saved["numpy"]);random.setstate(saved["python"]);rng_copy(saved["libc"])

def save(path, value):
    tmp=path.with_suffix(".tmp")
    torch.save(value,tmp)
    tmp.replace(path)

def load(path):
    return torch.load(path,weights_only=False,map_location="cpu",mmap=True)

def config(env):
    return dict(seed=SEED,steps=STEPS,milestones=MILESTONES,training_envs=TRAIN_ENVS,
        workers=WORKERS,rollout=HORIZON,batch=BATCH,recurrent_minibatches=MINIBATCHES,
        minibatch_target_steps=[(TRAIN_ENVS//MINIBATCHES)*HORIZON,((TRAIN_ENVS+MINIBATCHES-1)//MINIBATCHES)*HORIZON],
        update_epochs=EPOCHS,optimizer="Adam",adam_epsilon=PREVIOUS["adam_eps"],
        gamma=GAMMA,gae_lambda=LAMBDA,clip=CLIP,vf_coef=VALUE_COEF,ent_coef=ENTROPY,
        value_clip=PREVIOUS["value_clip"],max_grad_norm=PREVIOUS["max_grad_norm"],
        learning_rate=START_LR,schedule="linear over target steps, interpolated across PPO minibatch updates, final update at zero",
        policy_class="pufferlib.ocean.torch.Recurrent(TanhDrive)",policy=NATIVE_CONFIG["policy"],rnn=NATIVE_CONFIG["rnn"],
        target_initialization="new random parameters",background_checkpoint=str(PPO_CHECKPOINT),
        background_teacher_steps=PPO_RECORD["agent_steps"],background_action="frozen deterministic tanh(mean)",
        reward="native target only",env=NATIVE_RUN["pufferdrive"],training_dir=ENV["drive_map_dir"],
        observation_shape=list(env.observation_space.shape),action_shape=list(env.action_space.shape),
        evaluation_dir=ENV["drive_validation_dir"],evaluation_seed=ENV["drive_eval_seed"],evaluation_envs=ENV["drive_envs"],
        validation_ids=str(NATIVE/"configs/validation-map-ids.json"),gpu=torch.cuda.get_device_name(DEVICE))

def annotate(rows):
    out=summarize(rows)
    clean=[r for r in rows if r["success"] and not (r["collision_rate"] or r["offroad_rate"])]
    out["clean_successes"]=len(clean)
    out["outside_clean_successes"]=sum(r["start_goal_distance"]>=2 for r in clean)
    return out

def reference_identity(rows):
    return [(r["map_id"],r["scenario_id"],r["target_track_id"],r["start_goal_distance"]) for r in rows]

@torch.no_grad()
def evaluate(model, background, step):
    dest=ROOT/"evaluations"/f"step-{step:08d}.json"
    if dest.exists():return read(dest)["metrics"]
    state=rng_state()
    was_training=model.training
    model.eval()
    records=[]
    try:
        for offset in range(0,len(MAPS),ENV["drive_envs"]):
            ids=MAPS[offset:offset+ENV["drive_envs"]]
            env=MixedBatch(ENV["drive_validation_dir"],len(ids),ENV["drive_eval_seed"],ENV["drive_workers"],
                           map_ids=ids,network=background,evaluation=True)
            try:
                enabled=np.ones(len(ids),dtype=bool)
                trips=Trips(env);h,c=zeros(env.size,model)
                for tick in range(env.max_steps):
                    torch.manual_seed(ENV["drive_eval_seed"]+offset*1000+tick)
                    dist,_,h,c=infer(model,torch.as_tensor(env.obs,device=DEVICE),h,c)
                    _,_,term,trunc=env.step(dist.mean.tanh().cpu().numpy(),enabled)
                    trips.observe(env,enabled)
                    end=enabled & (term|trunc)
                    for slot in np.flatnonzero(end):records.append(trips.result(env,slot,term[slot],trunc[slot]))
                    enabled &= ~end
                    if not enabled.any():break
                    active=torch.as_tensor(enabled,device=DEVICE)[:,None]
                    h=h*active;c=c*active
                if enabled.any():raise RuntimeError("Incomplete fixed validation scenario")
            finally:env.close()
    finally:
        restore_rng(state)
        model.train(was_training)
    order={k:i for i,k in enumerate(MAPS)}
    records.sort(key=lambda r:order[r["map_id"]])
    ref=read(NATIVE/"evaluations/step-02000000.json")["scenarios"]
    if reference_identity(records)!=reference_identity(ref):raise RuntimeError("Different fixed targets or initial conditions")
    metrics=annotate(records)
    if metrics["scenarios"]!=256 or metrics["outside_scenarios"]!=224:raise RuntimeError("Unexpected denominator")
    atomic_csv(dest.with_suffix(".csv"),records)
    atomic_json(dest,dict(ego_steps=step,evaluation_seed=ENV["drive_eval_seed"],metrics=metrics,scenarios=records))
    print(f"Validation {step:,}: {metrics}",flush=True)
    return metrics

