import os,sys,time,json,hashlib,copy,math as maths
from pathlib import Path
import torch,numpy as np
from net33 import *
guard()
from pilot_model import cv4,VehicleEnv,create_agent,Collector,Replay,B_P,integrate,task_scores,safety_members
from train import route_spec
from train02 import frozen_training_pool
from unittest.mock import patch
from vehicle_v1.env import cv6_env
from C_v11.readout import Readouts
from torch import nn
from torch.nn import functional as F
base=cv4.base
HOME=Path(__file__).resolve().parent
def setup():
 base.enforce_strict_fp32(1,label=RUN)
 spec=route_spec('D')
 spec.update(initialization='scratch',start_updates=0,route_end=350000)
 cfg0,_=cv4.load_spowl_cfg_and_safety(lr=spec['learning_rate'],compile_flag=True,seed=1)
 def admission(directory,validation_dir,n):
    assert Path(directory)==HOME/'maps'
    return frozen_training_pool(cfg0.drive_map_dir,validation_dir,n)
 with patch.object(cv6_env.cv4,'training_pool',admission):
    env=VehicleEnv(str(HOME/'maps'),cfg0.drive_envs,1,cfg0.drive_workers,evaluation=False,route='Global')
 ag,cfg,safety=create_agent(env.envs[0],spec['method'],seed=1)
 assert not ag.optim.state and not ag.pi_optim.state and not int(ag.model.actor_update_count)
 rep=Replay(cfg,spec['recent_replay_rows'],env.max_steps,spec['mode'])
 pi=extend(ag,env.envs[0].dt)
 from clock33 import BUDGET,SLOTS,FOLLOW
 spec.update(pilot=33,seed=1,root_entropy='stable_post_tanh',level_coef=.001,level_cap=.02,
             T1_after=226224,aux_every=8,budgets=BUDGET,slots=SLOTS,follow=FOLLOW,packet_steps=1000,
             max_grad_fraction=dict(F=.10,scene=.02,E=.03,new=.10,seg=.03,old=.05,response=.02),
             point_widths=[.15,.06],response_tol=.30,min_rms=.02,segment_coef=.2,ema_start=330000,ema_half=2000)
 assert env.size==16 and ag.cfg.grad_clip_norm==20 and ag.cfg.horizon==3
 for mod,opt,rate in [(pi.e,ag.optim,9e-5),(pi.head,ag.pi_optim,3e-4),(ag.model._dynamics,ag.optim,3e-4)]:
    rates={id(p):float(g['lr']) for g in opt.param_groups for p in g['params']}
    assert all(abs(rates[id(p)]-rate)<1e-9 for p in mod.parameters() if p.requires_grad)
 return env,ag,rep,pi,spec
from C_v12.readout import fit
from C_v11.readout import OnlineReadout
from learner33 import Learner
from train_marks import MarkedCollector
from planner02 import Planner
from cv12_model import Replay as NativeReplay
Replay.restore=NativeReplay.restore
def makelearner(ag,spec,online):
 # Keep both event readout networks exactly 546 wide, including for planning.
 read=online.read
 f=read.forward
 read.forward=lambda z,a:f(z[...,4:],a)
 learner=Learner(ag,dict(b_P=B_P),spec,online)
 assert learner.which==(True,True) and learner.h==3 and ag.cfg.entropy_coef==1e-4
 return learner
def describe(env,ag,rep,pi,spec):
 m=ag.model
 names={id(p):n for n,p in m.named_parameters()}
 groups={f'{o}.{i}':dict(lr=g['lr'],params=[names[id(p)] for p in g['params']]) for o,opt in [('WM',ag.optim),('Actor',ag.pi_optim)] for i,g in enumerate(opt.param_groups)}
 assert not ag.pi_optim.state and not ag.optim.state and not rep.total_rows
 root=HOME.parents[1]
 modules={n:str(Path(q.__file__).resolve()) for n,q in list(sys.modules.items()) if getattr(q,'__file__',None) and str(root) in str(q.__file__)}
 src={p:sha(Path(p)) for p in sorted(set(modules.values())) if Path(p).is_file()}
 atom(J/'proof/config.json',dict(run=RUN,spec=spec,modules=modules,src=src,groups=groups,cfg=vars(ag.cfg),env=env.cfg,dt=env.envs[0].dt,
      replay='lazy',torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),initial=digest(m),actor=digest(pi),updates=0,adam_states=[0,0],rows=0),True)
 print('init',RUN,digest(pi),env.envs[0].dt,rep.capacity,ag.pi_optim.param_groups[0].get('capturable'))
