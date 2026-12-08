"""State and native rollout shared by the preflight and the formal pipeline."""
import json
import os
from pathlib import Path
import random
from time import perf_counter

from io05 import HERE, MASTER, atomic, assets
import numpy as np
import torch
from torchrl.data import LazyTensorStorage

from check03 import Planner
from lifecycle05 import ExtendedCostReplay, LifecycleBatch, LifecycleCollector
from learner05 import Learner, configuration, layout_for_loading
from offline_common import restore_rng, rng_state
from physical05 import cached_builds
from trainer.pufferdrive import CapturedUpdate

ARMS = {"A":"A_standard_spowl","B":"B_p1_detached","C":"C_p1_bptt"}
PROTOCOL = json.loads((HERE/"configs/stage8_protocol.json").read_text())
MILESTONES = tuple(PROTOCOL["milestones"])
INIT = HERE/"checkpoints/initial_exploration_seed1.pt"


def write_json(path,value):
    data = (json.dumps(value,indent=2,allow_nan=False,default=lambda v:v.item())+"\n").encode()
    atomic(Path(path),lambda f:f.write(data))


def record(file,value):
    file.write(json.dumps(value,allow_nan=False,default=lambda v:v.item())+"\n")
    file.flush()


def configure_device():
    assets.audit_cache()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    cached_builds()


class Replay(ExtendedCostReplay):
    # The sampling generator and storage device are independent of changing GPU
    # occupancy, including after service restarts.
    def _init(self, tds):
        self._storage_device = torch.device("cpu")
        return self._reserve_buffer(LazyTensorStorage(self.capacity,device=self._storage_device))

    def snapshot(self):
        if not self.num_eps:
            raise ValueError("Cannot checkpoint an empty replay")
        state=self._buffer.state_dict()
        store=state["_storage"]["_storage"]
        valid=state["_storage"]["_len"]
        # A view alone would serialize its full backing allocation.
        state["_storage"]["_storage"]={k:v[:valid].clone() for k,v in store.items() if torch.is_tensor(v)}
        return dict(buffer=state, episodes=self.num_eps, episode_boundaries=list(self.episodes),
                    total_replay_rows=self.total_rows, capacity=self.capacity)

    def install(self, saved):
        if self.capacity!=saved["capacity"]:
            raise ValueError("Replay capacity changed across resume")
        full=saved["buffer"]
        stored=full["_storage"]["_storage"]
        if not self.lifecycle_keys.issubset(stored):
            raise ValueError("Replay checkpoint lacks lifecycle labels")
        if self.total_rows!=0:
            raise ValueError("Load into a fresh replay")
        from tensordict import TensorDict
        n=full["_storage"]["_len"]
        if n!=min(saved["total_replay_rows"],self.capacity):
            raise ValueError("Replay length and write counters disagree")
        sample=TensorDict({k:v[0].clone() for k,v in stored.items()},batch_size=[])
        self._buffer=self._init(sample)
        storage=self._buffer._storage
        storage._init(sample)
        for k,v in stored.items():
            storage._storage[k][:n].copy_(v)
        storage._len=n
        self._buffer._writer.load_state_dict(full["_writer"])
        self._buffer._sampler.load_state_dict(full["_sampler"])
        self._num_eps=saved["episodes"]
        self.episodes.extend(saved["episode_boundaries"])
        self.total_rows=saved["total_replay_rows"]


class StrictCapture(CapturedUpdate):
    def __call__(self,*args):
        metrics=super().__call__(*args)
        if self.disabled:
            raise RuntimeError("CapturedUpdate failed; Eager fallback is disabled for this protocol")
        return metrics


def seed_master_rng(master):
    state=master["rng"]
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def make(arm, *, fused=True, capacity=None):
    master=torch.load(MASTER,map_location="cpu",weights_only=False,mmap=True)
    cfg,safety=configuration()
    cfg.horizon=5
    cfg.compile=False
    if capacity is not None:
        cfg.buffer_size=capacity
    assert (cfg.seed, cfg.drive_envs, cfg.batch_size, cfg.seed_steps)==(1,16,256,1000)
    assert cfg.entropy_coef==1e-4 and cfg.log_std_min==-10
    assert abs(safety["cost_limit"]-PROTOCOL["cost_limit"])<1e-9
    agent=Learner(cfg,layout_for_loading(master["native_layout"]),safety,arm,fused=fused)
    agent.model.load_state_dict(master["model"],strict=True)
    agent.optim.load_state_dict(master["optimizer"])
    agent.pi_optim.load_state_dict(master["pi_optimizer"])
    agent.scale.load_state_dict(master["scale"])
    assert agent.discount==.95 and agent.cost_discount==.997
    seed_master_rng(master)
    return agent,master["native_layout"]


def make_env(cfg):
    return LifecycleBatch(cfg.drive_map_dir,cfg.drive_envs,cfg.seed,cfg.drive_workers)


def model_state(agent):
    return dict(model=agent.model.state_dict(), optim=agent.optim.state_dict(),
                pi=agent.pi_optim.state_dict(), scale=agent.scale.state_dict())


def restore_model(agent,state):
    agent.model.load_state_dict(state["model"],strict=True)
    agent.optim.load_state_dict(state["optim"])
    agent.pi_optim.load_state_dict(state["pi"])
    agent.scale.load_state_dict(state["scale"])


def checkpoint_state(agent,env,collector,replay,planner,*,step,updates):
    assert env.measured_steps==step
    assert int(agent.model.actor_update_count)==updates
    return dict(**model_state(agent),protocol=PROTOCOL, arm=agent.arm,step=step,updates=updates,
                env=env.save(),collector=collector.save(),buffer=replay.snapshot(),
                mean=planner.plan_mean.detach().cpu(),rng=rng_state(),
                learning_rates={"critic":[g["lr"] for g in agent.optim.param_groups],
                                "actor":[g["lr"] for g in agent.pi_optim.param_groups]})


def load_full(path,agent,env,collector,replay,planner):
    state=torch.load(path, map_location="cpu",weights_only=False,mmap=True)
    assert state["protocol"]==PROTOCOL
    assert state["arm"]==agent.arm
    restore_model(agent,state)
    env.restore(state["env"])
    collector.restore(state["collector"])
    replay.install(state["buffer"])
    planner.plan_mean.copy_(state["mean"])
    restore_rng(state["rng"])
    assert int(agent.model.actor_update_count)==state["updates"] and env.measured_steps==state["step"]
    for opt in (agent.optim,agent.pi_optim):
        if state["updates"]:
            assert opt.state and all(int(v["step"])==state["updates"] for v in opt.state.values())
    return state


def save(path,state, *, previous=False, immutable=False):
    if previous and path.exists():
        backup=path.with_name("resume.previous.pt")
        pending=path.with_name(f".resume.previous.{os.getpid()}.pt")
        try:
            os.link(path,pending)
            os.replace(pending,backup)
        finally:
            pending.unlink(missing_ok=True)
    atomic(path,lambda f:torch.save(state,f),immutable=immutable)


def exploration(*,output=INIT, capacity=None):
    from io import StringIO
    if output.exists():
        return
    cfg,_=configuration()
    cfg.horizon=5
    cfg.buffer_size=capacity if capacity is not None else cfg.buffer_size
    master=torch.load(MASTER,map_location="cpu",weights_only=False,mmap=True)
    seed_master_rng(master)
    replay=Replay(cfg)
    env=make_env(cfg)
    coll=LifecycleCollector(env)
    step=0
    limit=cfg.seed_steps
    assert replay.num_eps==replay.total_rows==0
    with StringIO() as log:
        try:
            while step<limit:
                n=min(8,limit-step)
                act=env.rng.uniform(-1,1,(env.size,2)).astype(np.float32)
                coll.append(env,act,np.arange(env.size)<n,replay,log,step+n)
                step+=n
            assert env.measured_steps==limit
            save(output,dict(protocol=PROTOCOL,step=step,updates=0,buffer=replay.snapshot(),env=env.save(),
                             collector=coll.save(),rng=rng_state(),episodes_jsonl=log.getvalue()),immutable=True)
            print(f"Common seed exploration committed: {step:,} env steps, {replay.num_eps} episodes, {replay.total_rows} rows",flush=True)
        finally:
            env.close()


def load_initial(agent,env,collector,replay,planner,path=INIT):
    s=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
    assert s["protocol"]==PROTOCOL
    assert s["step"]==agent.cfg.seed_steps and s["updates"]==0 and not agent.optim.state and not agent.pi_optim.state
    env.restore(s["env"])
    collector.restore(s["collector"])
    replay.install(s["buffer"])
    restored=replay._buffer._storage._storage
    expected=s["buffer"]["buffer"]["_storage"]["_storage"]
    for name,field in expected.items():
        # NaN placeholders are required at the first stored observation.
        data=restored[name][:len(field)]
        if field.is_floating_point():
            torch.testing.assert_close(data,field,rtol=0,atol=0,equal_nan=True)
        elif not torch.equal(data,field):
            raise RuntimeError(f"Initial Replay differs in {name}")
    assert restored.keys()==expected.keys()
    assert replay._buffer._writer.state_dict()==s["buffer"]["buffer"]["_writer"]
    planner.plan_mean.zero_()
    restore_rng(s["rng"])
    return s["step"],s["episodes_jsonl"]


def pack(replay):
    return replay.packed_window(replay.sample_updates(1)[0])


def actor_weight(step):
    a,b=PROTOCOL["terminal_ramp"]
    return min(1.,max(0.,(step-a)/(b-a)))


class Rollout:
    def __init__(self,agent,env,collector,replay,planner,*,capture=True):
        self.agent=agent
        self.env=env
        self.coll=collector
        self.replay=replay
        self.planner=planner
        self.update=StrictCapture(agent.update_batch,agent.device) if capture else agent.update_batch
        self.keys=None
        self.started=perf_counter()

    def run_tick(self, step, count, episode_log):
        active=np.arange(self.env.size)<count
        first=self.coll.trips.length==0
        action,warm,_,failed,_=self.planner.step_actions(self.env.obs,first,mode="full_spowl",evaluation=False)
        if failed[active].any() or not np.isfinite(action[active]).all():
            raise FloatingPointError("Native implicit H=3 SPOWL collector returned a nonfinite action")
        ids=np.flatnonzero(active)
        self.planner.plan_mean[:,ids]=warm[:,ids]
        self.coll.append(self.env,action,active,self.replay,episode_log,step+count)
        values=[]
        for i in range(count):
            sample=pack(self.replay)
            self.agent.terminal_weight.fill_(actor_weight(step+i+1))
            metrics=self.update(*sample)
            if self.keys is None:
                self.keys=tuple(metrics.keys())
            values.append(torch.stack([metrics[k].detach() for k in self.keys]))
        block = torch.stack(values).cpu().numpy()
        if not np.isfinite(block).all():
            raise FloatingPointError(f"Nonfinite update telemetry at step {step+count}, counts={dict(zip(self.keys,(~np.isfinite(block)).sum(0).tolist()))}")
        return block
