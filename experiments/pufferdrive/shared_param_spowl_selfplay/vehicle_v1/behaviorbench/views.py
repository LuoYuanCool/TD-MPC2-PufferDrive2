"""Optional read-only telemetry and allocation caches, validated against upstream with smoke.
The evaluator, dynamics, planner inference, collision classification and metrics are unchanged.
"""
import ctypes as ct
from pathlib import Path
import weakref
import numpy as np
import multiprocessing as mp
import gc
# The evaluator explicitly collects cyclic garbage after every rollout.
# Exclude the already imported libraries in short-lived worker processes.
# This runs once at import, before creating a Drive environment or policy.
if mp.parent_process() is not None:
    gc.collect()
    gc.freeze()
lib=ct.CDLL(str(Path(__file__).with_name('state_view.so')))
lib.read_live.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int]
lib.read_live.restype=ct.c_int
keys='x y vx vy heading width length collision_state collided_with_index collision_x collision_y collision_other_x collision_other_y'.split()
def install(env,initial):
    # Road features never change in GOAL_REMOVE. Only dynamic scalar fields are read
    # by the evaluation code, no trajectory copies needed for agents after reset.
    envref=weakref.ref(env)
    static=initial['entities']
    buf=np.empty((len(static),len(keys)),dtype='f')
    indices=np.empty(len(initial['active_agent_indices']),np.int32)
    cache=[-1,None]
    def state():
        e=envref()
        if cache[0]==e.tick:return cache[1]
        n=lib.read_live(e.c_envs,buf.ctypes.data,len(static),indices.ctypes.data,len(indices))
        if n<0 or n>len(static):raise ValueError('unexpected vector shape')
        active=indices.tolist()
        if active!=initial['active_agent_indices']:raise ValueError('active remapping')
        entities=static.copy()
        for i,r in enumerate(buf[:n].tolist()):
            r[7]=int(r[7]);r[8]=int(r[8])
            entities[i]=dict(zip(keys,r),type=static[i]['type'])
        cache[0]=e.tick
        cache[1]=[dict(active_agent_indices=active,entities=entities)]
        return cache[1]
    env.get_state=state
def shared(factory):
    # Only use for the upstream recurrent policies and SMART. All recurrent and
    # autoregressive state is discarded at scenario boundaries.
    wrapper=[None]
    def make(env,ac,idx):
        p=wrapper[0]
        if p is None:
            # Upstream PPO only needs spaces to construct the network. Limit
            # its private, immediately discarded sample environment to one car.
            # This context runs in an isolated worker after the real evaluation
            # environment has been created. No live traffic population changes.
            from unittest.mock import patch
            from pufferlib.ocean.drive.drive import Drive
            initialize=Drive.__init__
            def init_sample(self,*args,**kwargs):
                if kwargs.get('max_controlled_agents')==1 and 'num_agents' not in kwargs:
                    kwargs['num_agents']=1
                    kwargs['map_id']=0
                return initialize(self,*args,**kwargs)
            with patch.object(Drive,'__init__',init_sample):
                p=wrapper[0]=factory(env,ac,idx)
        else:
            p.env=env
            p.agent_idx=idx
            p.reset()
        return p
    return make
