"""Reuse historical native branch/snapshot functions with read-only instrumentation."""
from collections import defaultdict
from hashlib import sha256
import numpy as np
import torch
from setup4 import OUT,ARCHIVES,DIAG,modules
io=modules()
from mixed_env import rng_copy
from simulate import capture,restore,collect_slots,run_branch
from replay4 import history_np
from calibrate import body_velocity


def file_at(offset):
    return DIAG/f"raw/validation-{offset:03}.npz"


def anchors_by_offset(anchors):
    groups=defaultdict(list)
    for r in anchors:
        groups[r["offset"]].append(r)
    return dict(sorted(groups.items()))


def make_env(agent,data,network):
    import native_probe
    native_probe.OUT=OUT
    rng_copy(data["rng_before"].tobytes())
    return native_probe.ProbeBatch(agent.cfg.drive_validation_dir,len(data["map_id"]),io.EVAL_SEED,
                                   agent.cfg.drive_workers,map_ids=data["map_id"].tolist(),
                                   network=network,evaluation=True)


class Tap:
    def __init__(self,env,*,h=0,record=False,physical=None,prior=None,prior_has=None,gamma=.95):
        self.env=env
        self.prefix_steps=h
        self.record=record
        self.physical=physical
        self.previous=np.zeros((env.size,2),np.float32) if prior is None else prior.copy()
        self.has=np.zeros(env.size,bool) if prior_has is None else prior_has.copy()
        self.gamma=gamma
        self.smooth=np.zeros((env.size,2))
        self.t=0
        self.obs_history=[]
        self.reward_history=[]
        self.event_history=[]
        self.term_history=[]
        self.trunc_history=[]

    def __getattr__(self,name):
        return getattr(self.env,name)

    def step(self,action,enabled):
        lanes=np.flatnonzero(enabled)
        capture_prefix=self.physical is not None and self.t<self.prefix_steps
        self.env.dense.record=capture_prefix
        before=self.obs[lanes].copy() if capture_prefix else None
        obs,r,terminated,truncated=self.env.step(action,enabled)
        ev=self.env.stats["event"]
        if capture_prefix:
            with torch.no_grad():
                values=(before,self.dense.post[lanes],action[lanes],self.previous[lanes],self.has[lanes],
                        body_velocity(self.dense.motion[lanes]))
                assert np.all(self.dense.marker[lanes]>0)
                r1,c1=self.physical.costs(*(torch.as_tensor(x,device="cuda") for x in values))
                self.smooth[lanes]+=self.gamma**self.t*np.column_stack((r1.cpu().numpy(),c1.cpu().numpy()))/self.prefix_steps
                self.previous[lanes]=action[lanes]
                self.has[lanes]=True
        if self.record:
            self.obs_history.append(obs.copy())
            self.reward_history.append(r.copy())
            self.event_history.append(ev.copy())
            self.term_history.append(terminated.copy())
            self.trunc_history.append(truncated.copy())
        self.t+=1
        return obs,r,terminated,truncated


def env_prefix(env,data,rows):
    env.dense.record=False
    return collect_slots(env,data,rows)


def anchor_input(data,rows,max_h):
    obs=np.stack([data["obs"][r["lane"],r["tick"]] for r in rows])
    act=np.stack([data["action"][r["lane"],r["tick"]:r["tick"]+max_h] for r in rows])
    with_prev=np.asarray([r["tick"]>0 for r in rows],dtype=bool)
    indices=[(r["lane"],r["tick"]-1) if r["tick"] else (r["lane"],0) for r in rows]
    prior=np.stack([data["action"][a,b] if yes else np.zeros(2,np.float32)
                    for (a,b),yes in zip(indices,with_prev,strict=True)])
    prev=np.stack([data["obs"][a,b] for a,b in indices])
    history,has=history_np(prev,obs,prior,with_prev)
    return dict(x=obs,base=act,hist=history,has=has,prior=prior,ego_has=with_prev,
                remaining=np.asarray([90-r["tick"] for r in rows],np.int64))


def tensor_input(data):
    return {key:torch.as_tensor(x,device="cuda") for key,x in data.items()}
