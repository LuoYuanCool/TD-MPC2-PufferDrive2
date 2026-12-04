"""Frozen SafePlanning with optional per-transition geometric cost envelope."""
import inspect
import textwrap
import types
import torch
import numpy as np
from study import PRE
from planner import make_functions,Transition,replace_once
from spowl_planning import SafePlanning
from common import math
from phys_world_model import smooth_abs,norm

def risks(phys,post):
    ego,partner,road=phys.split(post)
    valid,_,_,edge=phys.masks(partner,road)
    hx,hy,radius=phys.vehicle_axes(ego,partner)
    pos=partner[...,:2]*50.
    projection=pos[...,0,None]*hx+pos[...,1,None]*hy
    gap=(smooth_abs(projection)-radius).amax(-1)
    rv=torch.where(valid,(-gap/phys.params.sat_temperature_m).sigmoid(),0.).amax(-1)
    center,tangent,length,box=phys.geom_segments(ego,road,phys.corners)
    off=box.unsqueeze(-3)-center.unsqueeze(-2)
    along=(off*tangent.unsqueeze(-2)).sum(-1)
    nearest=off-tangent.unsqueeze(-2)*along.clamp(-length[...,None],length[...,None])[...,None]
    dist=norm(nearest).amin(-1)
    re=torch.where(edge,((.20-dist)/phys.params.edge_temperature_m).sigmoid(),0.).amax(-1)
    return rv,re

class RolloutMeter:
    """Exact sums over all active candidate steps and contiguous risk streaks.
    Histogram bins use the representable float16 value, with float64 sums for means.
    """
    def __init__(self,h,dev,physical):
        self.h=h;self.dev=dev;self.physical=physical
        self.steps=torch.zeros(h,7,dtype=torch.float64,device=dev)
        self.totals=torch.zeros(9,dtype=torch.float64,device=dev)
        self.hist=torch.zeros(2,65536,dtype=torch.long,device=dev)
    def begin(self):
        self.runs=self.maximum=self.starts=self.trigger=None
    def add_step(self,k,cn,rv,re,alive):
        mask=alive & self.enabled[:,None]
        zero=torch.zeros_like(cn)
        if rv is None:rv=re=zero
        risk=torch.maximum(rv,re)
        v=torch.stack((mask,cn*mask,rv*mask,re*mask,(rv>cn)&mask,(re>cn)&mask,(risk>cn)&mask),dim=0)
        self.steps[k]+=v.sum((1,2),dtype=torch.float64)
        if self.physical:
            flags=torch.stack(((risk>.1)&mask,(risk>cn)&mask))
            if self.runs is None:
                self.runs=torch.zeros_like(flags,dtype=torch.int32)
                self.maximum=self.runs.clone();self.starts=torch.zeros(2,device=cn.device);self.trigger=torch.zeros_like(self.starts)
            self.starts+=(flags&(self.runs==0)).sum((1,2))
            self.runs=(self.runs+1)*flags
            self.maximum=torch.maximum(self.maximum,self.runs)
            self.trigger+=flags.sum((1,2))
    def finish(self,window,tail,valid):
        on=valid & self.enabled[:,None]
        count=on.sum()
        self.totals[:3]+=torch.stack((count,(window*on).sum(dtype=torch.float64),(tail*on).sum(dtype=torch.float64)))
        if self.physical:
            self.totals[3:5]+=(self.maximum*on).sum((1,2))
            self.totals[5:7]+=self.starts;self.totals[7:9]+=self.trigger
        # Filter disabled lanes by zero histogram weight, avoiding host synchronizations.
        weights=on.reshape(-1).long()
        for i,val in enumerate((window,tail)):
            ix=val.flatten().half().view(torch.int16).long() & 65535
            self.hist[i].scatter_add_(0,ix,weights)

def setup(agent,kind,mode,h):
    agent.cfg.horizon=h
    plan,_=make_functions(kind,True)
    src=textwrap.dedent(inspect.getsource(SafePlanning.imagine))
    physical=kind!='implicit'
    prefix='self.meter.begin()\n    '
    if physical:prefix+='self.context.start(actions.shape[2])\n    '
    src=replace_once(src,'for a in actions.unbind(0):',prefix+'for k,a in enumerate(actions.unbind(0)):')
    if physical:
        src=replace_once(src,'z = self.model.next(z,a,None)','z = self.context.move(a)\n        rv,re=self.risk_fn(self.context.x)\n        rv,re=rv.reshape(a.shape[:-1]),re.reshape(a.shape[:-1])')
    else:
        src=replace_once(src,'z = self.model.next(z,a,None)','z = self.model.next(z,a,None)\n        rv=re=None')
    expr={'A':'cn','B':'torch.maximum(cn,rv)','C':'torch.maximum(cn,re)','D':'torch.maximum(cn,torch.maximum(rv,re))','D_pure':'torch.maximum(rv,re)'}[mode]
    src=replace_once(src,'total_cost = total_cost+cd*torch.where(alive,c.mean(0),0)','cn=c.mean(0).squeeze(-1)\n        self.meter.add_step(k,cn,rv,re,alive.squeeze(-1))\n        c_step='+expr+'\n        total_cost = total_cost+cd*torch.where(alive,c_step.unsqueeze(-1),0)')
    src=replace_once(src,'total_cost = (total_cost+cd*torch.where(alive,c.mean(0),0)).squeeze(-1)','terminal_cost=cd*torch.where(alive,c.mean(0),0)\n    self.meter.finish(total_cost.squeeze(-1),terminal_cost.squeeze(-1),valid)\n    total_cost=(total_cost+terminal_cost).squeeze(-1)')
    scope=dict(torch=torch,math=math);exec(src,scope)
    agent._plan_spowl=types.MethodType(plan,agent);agent.imagine=types.MethodType(scope['imagine'],agent)
    agent.capture=False
    if not hasattr(agent,'risk_fn'):
        agent.risk_fn=torch.compile(lambda x:risks(agent.physical,x),options={'triton.cudagraphs':False},dynamic=False)

