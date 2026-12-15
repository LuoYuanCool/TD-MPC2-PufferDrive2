"""V9-D architecture shared by all C_v10 runs."""
from pathlib import Path
from dataclasses import replace
import sys
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from C_v9 import cv9_model as v9
from C_v9.cv9_model import (load_parent,cv4,policy_actions,masked_mean,task_scores,safety_members,
    valid_actor_states,options,math)
from C_v9.cv9_replay import Collector,Replay
sys.path.insert(0,str(ROOT))

def create_agent(layout,route,seed=1,compile_flag=True):
    ag,cfg,safety=v9.create_agent(layout,'D',seed,compile_flag)
    ag.cfg=cfg=replace(cfg,work_dir=str(ROOT),drive_output=str(ROOT))
    assert ag.factor and ag.constrain_p and ag.mode=='fixed_length'
    ag.branch=route
    return ag,cfg,safety

def vec(loss,params):
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss,params,retain_graph=True)])

def projection(cs,tl,lam,shuffle=None):
    ns,nl=cs.norm(),tl.norm()
    dot=cs@tl
    valid=(ns>0)&(nl>0)
    cosine=torch.where(valid,dot/(ns*nl),0.).clamp(-1.,1.)
    conflict=(-cosine).clamp_min(0.)
    coeff=conflict if shuffle is None else shuffle
    kappa=torch.where(valid,coeff*ns/nl,0.)
    weight=lam/(1.+lam)*kappa
    scale=torch.where(valid,(cs+kappa*tl).norm()/ns,1.)
    return dict(c=conflict,cos=cosine,used=coeff,kappa=kappa,w=weight,ns=ns,nl=nl,
                extra=weight*nl,scale=scale,bound=lam/(1.+lam)*ns)

def parts(agent,goal,pclean,valid,rho,long_group,b):
    # Actor losses use their own full-batch denominators. Only mask numerators.
    def T(x):
        return -(masked_mean(agent.scale(goal)*x,valid,(1,2))*rho).mean()
    def C(x):
        return masked_mean(pclean*x,valid)/b
    return dict(TS=T(~long_group),TL=T(long_group),CS=C(~long_group),CL=C(long_group))
