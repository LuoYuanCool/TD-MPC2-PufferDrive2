"""Scratch V9-D network, V10-I isolation. Route letters are never V10 branches."""
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import sys
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent),str(ROOT.parent/'C_v11'),str(ROOT.parent/'C_v10')]
import cv11_model as prev
from cv11_model import v9,cv4,policy_actions,Collector,vec,task_scores,safety_members,masked_mean,valid_actor_states,options
import cv6_env
cv6_env.ROOT=ROOT
cv6_env.BUILD=ROOT/'build/native'
sys.path.insert(0,str(ROOT))
from cv12_replay import Replay, VehiclePID, B_P

def create_agent(layout,route,seed=1,compile_flag=True):
    assert route in ('R','D','A','B') and seed in (1,2,3)
    with patch.dict(v9.options, init_seed=60420+seed):
        ag,cfg,safety=prev.create_agent(layout,route,seed,compile_flag)
    ag.cfg=cfg=replace(cfg,work_dir=str(ROOT),drive_output=str(ROOT))
    assert ag.branch=='I' and ag.factor and ag.constrain_p and ag.mode=='fixed_length'
    assert not ag.optim.state and not ag.pi_optim.state
    return ag,cfg,safety
