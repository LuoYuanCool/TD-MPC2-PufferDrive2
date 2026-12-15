"""Keep V10-I as the only inherited actor/critic rule, independent of C_v11 letters."""
import sys
from pathlib import Path
from dataclasses import replace

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent),str(ROOT.parent/'C_v10')]
import cv10_model as old
from cv10_model import v9, cv4, policy_actions, Replay, Collector, task_scores, safety_members, masked_mean, valid_actor_states, vec, options
import cv6_env
cv6_env.ROOT=ROOT
cv6_env.BUILD=ROOT/'build/native'
sys.path.insert(0,str(ROOT))

def create_agent(layout,route,seed=1,compile_flag=True):
    assert route in ('shared',*'RDABC')
    ag,cfg,safety=old.create_agent(layout,'I',seed,compile_flag)
    ag.cfg=cfg=replace(cfg,work_dir=str(ROOT),drive_output=str(ROOT))
    return ag,cfg,safety
