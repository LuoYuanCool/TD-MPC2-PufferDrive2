"""BehaviorBench BasePlanner for the native deterministic Pilot29 Actor.
Only the live classic observation and the episode tick are visible to the model.
"""
import math
from pathlib import Path
import hashlib, json
from functools import lru_cache
import numpy as np
import torch
from pufferlib.planning.base import BasePlanner
HERE=Path(__file__).resolve().parent
@lru_cache(maxsize=1)
def policy():
    path=HERE/'pilot29_130k.ts'
    meta=json.loads((HERE/'export_check.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['torchscript_sha256']:
        raise ValueError('unexpected TorchScript artifact')
    return torch.jit.load(str(path),map_location='cpu').eval()

def initial_base(obs):
    # cv6_hooks.h: cv6_initial(d0, radius, full_time, |v0|) / 30.
    d=math.hypot(float(obs[0]),float(obs[1]))*200.
    return min(30.,max(10.,abs(float(obs[2]))*100.,1.4*max(0.,d-2.)/9.))/30.

def pack(obs,step,b):
    if obs.shape not in ((1151,),(1161,)):
        raise ValueError(f'unexpected observation layout {obs.shape}')
    x=np.empty(1126,dtype=np.float32)
    x[:7]=obs[:7]
    x[7]=np.float32(1/3)  # classic vehicle type
    x[8:225]=obs[7:255].reshape(31,8)[:,:7].reshape(-1)
    x[225:1121]=obs[255:1151] # no traffic reward features enter the actor
    x[1121:1124]=1.
    x[1124]=max(0,90-step)/90.
    x[1125]=b
    return x

class Pilot29Planner(BasePlanner):
    def __init__(self,env,action_config,traffic_controller=None,ego_agent_idx=0):
        super().__init__(1,2,[-1,-1],[1,1])
        assert env.episode_length==91 and env.init_steps==0 and env.max_obs_partners==31
        assert abs(env.dt-.1)<1e-6 and env.goal_radius==2.
        assert env.dynamics_model=='classic' and env._action_type_flag==1
        self.model=policy()
        self.reset()
    def reset(self):
        self.b=None
    @torch.inference_mode()
    def plan(self,current_step=0,obs=None,extract_trajectories=False):
        if current_step==0:
            self.b=initial_base(obs)
        if self.b is None:
            raise RuntimeError('missing first observation')
        x=pack(obs,current_step,self.b)
        action=self.model(torch.from_numpy(x).unsqueeze(0))[0].numpy()
        if action.shape!=(2,) or not np.isfinite(action).all() or np.max(np.abs(action))>1.:
            raise FloatingPointError('unexpected model output')
        # C classic integrates normalized acceleration x4 and steering x1.
        return action
    def plot(self,ax,state,axis_limits=None):
        pass
    @property
    def population_size(self):
        return 1
