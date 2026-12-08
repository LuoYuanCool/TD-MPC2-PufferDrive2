"""Map-instance latch and native trajectory storage for the new replay."""
from copy import deepcopy

import numpy as np
import torch
from tensordict import TensorDict

from native_reward_env import DenseBatch
from replay_history import HistoryCostReplay
from training import Collector
from trainer.pufferdrive import write_jsonl


class LifecycleBatch(DenseBatch):
    def __init__(self,*args,**kwargs):
        self.map_instance = None
        super().__init__(*args,**kwargs)
        self.map_instance = np.zeros(self.size,dtype=np.int64)
        self.first_lifecycle = np.ones(self.size,dtype=bool)

    def open(self,i,map_id=None):
        super().open(i,map_id)
        if self.map_instance is not None:
            self.map_instance[i] += 1
            self.first_lifecycle[i] = True

    def step(self,actions,enabled):
        enabled = np.asarray(enabled,dtype=bool)
        previous = self.map_instance.copy()
        obs,reward,term,trunc = super().step(actions,enabled)
        violation = enabled & (term != self.stats["reached"].astype(bool))
        if violation.any():
            raise RuntimeError("Native termination and goal flags disagree")
        same = enabled & (previous == self.map_instance)
        self.first_lifecycle[same & term] = False
        # Native c_reset starts a new instance even when the map asset is reused.
        # GOAL_RESPAWN by itself is not a reset and keeps the latch closed.
        restarted = same & self.stats["truncated"].astype(bool)
        self.map_instance[restarted] += 1
        self.first_lifecycle[restarted] = True
        return obs,reward,term,trunc

    def save(self):
        return dict(super().save(),first_lifecycle=self.first_lifecycle.copy(),map_instance=self.map_instance.copy(),
                    next_obs=self.next_obs.copy(), native_stats=self.stats.copy(), replaced=self.replaced.copy())

    def restore(self,state):
        super().restore(state)
        self.first_lifecycle[:] = state["first_lifecycle"]
        self.map_instance[:] = state["map_instance"]
        self.next_obs[:] = state["next_obs"]
        self.stats[:] = state["native_stats"]
        self.replaced[:] = state["replaced"]


class ExtendedCostReplay(HistoryCostReplay):
    lifecycle_keys = frozenset(("first_lifecycle","anchor_first_lifecycle","map_instance"))

    def add(self,td):
        missing = self.lifecycle_keys - set(td.keys())
        if missing:
            raise ValueError(f"Replay lacks native lifecycle metadata: {sorted(missing)}")
        first = td["first_lifecycle"]
        anchor = td["anchor_first_lifecycle"]
        maps = td["map_instance"]
        if first.dtype != torch.bool or anchor.dtype != torch.bool or maps.dtype != torch.int64:
            raise ValueError("Invalid lifecycle field dtype")
        if not (maps == maps[0]).all() or not torch.equal(first[1:],anchor[:-1]):
            raise ValueError("Replay episode crosses a map or has inconsistent before-step labels")
        super().add(td)

    def restore(self,state):
        stored = state["buffer"]["_storage"]["_storage"]
        if not self.lifecycle_keys.issubset(stored.keys()):
            raise ValueError("Cannot restore lifecycle-unlabeled Replay")
        super().restore(state)

    def packed_window(self,td):
        data,act,rew,labels = super().packed_window(td)
        data["first_lifecycle"] = td["anchor_first_lifecycle"].to(data.device or act.device)
        return data,act,rew,labels


class LifecycleCollector(Collector):
    def __init__(self,env):
        super().__init__(env)
        self.first = np.zeros(self.term.shape,dtype=bool)
        self.anchor_first = self.first.copy()
        self.instances = np.zeros(self.term.shape,dtype=np.int64)
        self.anchor_first[:,0] = env.first_lifecycle

    def append(self,env,actions,enabled,buffer,log,step):
        enabled = np.asarray(enabled,dtype=bool)
        pre_first, instances = env.first_lifecycle.copy(), env.map_instance.copy()
        obs,rewards,term,trunc = env.step(actions,enabled)
        self.trips.observe(env,enabled)
        ids = np.flatnonzero(enabled)
        pos = self.trips.length[ids]
        self.obs[ids,pos] = obs[ids]
        self.actions[ids,pos] = actions[ids]
        self.rewards[ids,pos] = rewards[ids]
        self.term[ids,pos] = term[ids]
        self.trunc[ids,pos] = trunc[ids]
        self.event[ids,pos] = env.stats["event"][ids]
        self.first[ids,pos] = pre_first[ids]
        self.anchor_first[ids,pos] = pre_first[ids] & ~term[ids]
        self.instances[ids,pos] = instances[ids]
        for i in np.flatnonzero(enabled & (term | trunc)):
            row = self.trips.result(env,i,term[i],trunc[i])
            row.update(ego_steps=step,replay_episode=buffer.num_eps)
            write_jsonl(log,row)
            end = self.trips.length[i]+1
            self.instances[i,0] = instances[i]
            arrays = dict(obs=self.obs,action=self.actions,reward=self.rewards,terminated=self.term,
                          truncated=self.trunc,event=self.event,first_lifecycle=self.first,
                          anchor_first_lifecycle=self.anchor_first,map_instance=self.instances)
            traj = {k:torch.from_numpy(v[i,:end].copy()) for k,v in arrays.items()}
            traj["initial_goal_distance"] = torch.full((end,),row["start_goal_distance"],dtype=torch.float32)
            traj["clean_goal"] = torch.full((end,),not (row["collision_rate"] or row["offroad_rate"]),dtype=torch.bool)
            buffer.add(TensorDict(traj,batch_size=(end,)))
            self.obs[i,0] = env.obs[i]
            self.first[i,0] = env.first_lifecycle[i]
            self.anchor_first[i,0] = env.first_lifecycle[i]
            self.instances[i,0] = env.map_instance[i]
            self.trips.begin(env,i)

    def save(self):
        return deepcopy(dict(trips=vars(self.trips), arrays={k:v for k,v in vars(self).items() if k!="trips"}))

    def restore(self,state):
        self.trips.__dict__.update(deepcopy(state["trips"]))
        for k,v in state["arrays"].items():
            setattr(self,k,v.copy())
