"""Compare identical input tensors and torch generator states at the two original planner entries."""
import json, types, inspect
from pathlib import Path
import numpy as np
import torch
from replay_h5 import six, OUT, load_models, setup, install
from planner import Transition
from hybrid import RolloutMeter
from spowl_planning import bootstrap_ci
from common import math
from archive61 import write

def clone(f,**overrides):
    return types.FunctionType(f.__code__,{**f.__globals__,**overrides},f.__name__,f.__defaults__,f.__closure__)

class Spy:
    def __init__(self,records):
        self.records=records
    def __getattr__(self,name):
        f=getattr(torch,name)
        if name not in ('randn','randn_like','randperm','randint'):return f
        def call(*args,**kwargs):
            v=f(*args,**kwargs);self.records.append((name,v.detach().cpu().numpy().copy()));return v
        return call

def same(a,b):
    assert len(a)==len(b)
    bad=[]
    for i,((k,x),(q,y)) in enumerate(zip(a,b)):
        assert k==q
        if not np.array_equal(x,y):
            bad.append(dict(call=i,stream=k,max_diff=float(np.abs(x-y).max()),unequal=int(np.count_nonzero(x!=y))))
    return dict(calls=len(a),differences=bad)

@torch.no_grad()
def main():
    agent,net=load_models(False);torch.set_float32_matmul_precision('high')
    raw=np.load(OUT/'stage6_1/replay5_P0_0/000.npz')
    oldpi=agent.model.pi.__func__
    saved={}
    for stage in (5,6,5,6):
        key=f'{stage}_{sum(name.startswith(str(stage)) for name in saved)}'
        if stage==5:install(agent,'P0',True,5)
        else:setup(agent,'P0','A',5)
        runs=[];agent.meter=RolloutMeter(5,agent.device,True)
        # Equal historical observation batches, exact same warm start per paired call.
        warm=torch.zeros(5,16,2,device=agent.device); refwarm=[]
        for t in range(12):
            if list(saved): warm=next(iter(saved.values()))[t]['warm']
            rnglog=[];scoring=[];chosen=[];psi=Spy(rnglog)
            agent.model.pi=types.MethodType(clone(oldpi,torch=psi),agent.model)
            nativeplan=inspect.unwrap(agent._plan_spowl.__func__);nativeim=agent.imagine.__func__
            def reported_gumbel(p,dim=1):
                e=torch.empty_like(p.log(),memory_format=torch.legacy_contiguous_format).exponential_()
                rnglog.append(('Gumbel exponential',e.cpu().numpy().copy()))
                return (p.log()-e.log()).softmax(dim).argmax(-1)
            mathproxy=types.SimpleNamespace(**{k:v for k,v in vars(math).items() if not k.startswith('__')})
            mathproxy.gumbel_softmax_sample=reported_gumbel
            def elites(*args):
                v=nativeplan.__globals__['eligible_elites'](*args)
                chosen.append(('elite indices',v[1].cpu().numpy().copy()))
                return v
            call=types.MethodType(clone(nativeplan,torch=psi,math=mathproxy,bootstrap_ci=clone(bootstrap_ci,torch=psi),eligible_elites=elites),agent)
            imagine=types.MethodType(clone(nativeim,torch=psi),agent)
            def wrapped(z,actions):
                v=imagine(z,actions)
                scoring.extend((k,tensor.cpu().numpy().copy()) for k,tensor in [('candidates',actions),('reward',v[0]),('cost',v[1])])
                return v
            agent.imagine=wrapped
            x=torch.tensor(raw['obs'][t],device=agent.device); first=torch.full((16,),t==0,device=x.device)
            prev=torch.tensor(raw['actions'][max(t-1,0)],device=x.device)
            agent.context=Transition(agent,net,'P0',x,None,None,prev,~first)
            agent.meter.enabled=torch.ones(16,dtype=torch.bool,device=x.device)
            torch.manual_seed(agent.cfg.drive_eval_seed+t)
            result=call(x,first,warm,True)
            runs.append(dict(warm=warm,action=result[0].cpu().numpy().copy(),rng=rnglog,score=scoring,elite=chosen))
            warm=result[1]
            agent.imagine=types.MethodType(nativeim,agent)
        saved[key]=runs
    out={}
    for k,other in [('5_0','6_0'),('5_0','5_1'),('6_0','6_1')]:
        rows=[]
        for t,(a,b) in enumerate(zip(saved[k],saved[other])):
            rows.append(dict(t=t,rng=same(a['rng'],b['rng']),score=same(a['score'],b['score']),elites=same(a['elite'],b['elite']),action_max=float(np.abs(a['action']-b['action']).max())))
        out[k+' vs '+other]=rows
    write(OUT/'results/fixed_input_planner_comparison.json',out)
if __name__=='__main__':main()
