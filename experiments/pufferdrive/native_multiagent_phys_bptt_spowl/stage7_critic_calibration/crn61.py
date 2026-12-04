"""H=5, frame-local named Philox streams. Axes are lane, iteration, horizon, candidate, action."""
import inspect
import textwrap
import types
import numpy as np
import torch
from replay_h5 import six,OUT
from planner import replace_once,Transition
from spowl_planning import SafePlanning,eligible_elites,action_gate,bootstrap_ci
from common import math

class Draws:
    def __init__(self, agent, scenarios, seed, tick, call=0):
        cfg=agent.cfg; n=cfg.num_samples; pri=cfg.num_pi_trajs; h=cfg.horizon
        it=cfg.iterations; d=cfg.action_dim; members=cfg.num_q
        draws=agent.safe['planning']['bootstrap_samples']
        shapes=[(d,),(h,pri,d),(it,h,n-pri,d),(it,n,d),(cfg.num_elites,)]
        lists=[[] for _ in range(8)]
        for sid in scenarios:
            ident=int(sid,16)
            key=[ident&0xffffffff,ident>>32,int(seed),tick,call]
            def stream(s):
                return np.random.Generator(np.random.Philox(np.random.SeedSequence([*key,s])))
            for j,shape in enumerate(shapes):
                rng=stream(j)
                lists[j].append(rng.gumbel(size=shape).astype('f') if j==4 else rng.standard_normal(shape,dtype=np.float32))
            # Reward Q selection in the two historical batch implementations is shared
            # across lanes. Sample a pair per individual scene for stable scene keys.
            rng=stream(5)
            lists[5].append(np.stack([rng.permutation(members)[:2] for _ in range(it+1)]))
            for j in (6,7):lists[j].append(stream(j).integers(0,members,size=(draws,members),dtype=np.int64))
        self.initial,self.prior,self.gauss,self.tail,self.gumbel,self.pairs,self.qdraw,self.cdraw=[torch.as_tensor(np.stack(v),device=agent.device) for v in lists]
    def pair_mean(self,values,index):
        lanes=torch.arange(len(self.pairs),device=values.device)[:,None]
        return values[self.pairs[:,index],lanes].mean(1)
    def boot(self,values,cost,confidence):
        ix=self.cdraw if cost else self.qdraw
        # Exact native interpolation with explicitly indexed bootstrap indices.
        means=values.gather(1,ix.flatten(1)).reshape(ix.shape).mean(-1).sort(-1).values
        def percentile(p):
            v=p*(means.shape[-1]-1);k=int(v)
            return means[:,k].lerp(means[:,min(k+1,means.shape[-1]-1)],v-k)
        return percentile((100-confidence)/200),percentile(1-(100-confidence)/200)

def pi(agent,z,noise):
    mean,std=agent.model._pi(z).chunk(2,-1)
    std=math.log_std(std,agent.model.log_std_min,agent.model.log_std_dif)
    return (mean+noise*std.exp()).tanh(),{'mean':mean.tanh()}

def attach(agent):
    src=textwrap.dedent(inspect.getsource(SafePlanning._plan_spowl))
    def change(a,b):
        nonlocal src
        src=replace_once(src,a,b)
    change('self.model.pi(z,None)','pi(self,z,self.draws.initial)')
    change('bootstrap_ci(qa,hp["bootstrap_samples"],hp["bootstrap_ci"])','self.draws.boot(qa,False,hp["bootstrap_ci"])')
    change('bootstrap_ci(ca,hp["bootstrap_samples"],hp["bootstrap_ci"])','self.draws.boot(ca,True,hp["bootstrap_ci"])')
    change('    prior = []','    self.context.start(cfg.num_pi_trajs)\n    prior = []')
    change('self.model.pi(pi_z,None)','pi(self,pi_z,self.draws.prior[:,step])')
    change('self.model.next(pi_z,pi_act,None)','self.context.move(pi_act)')
    change('for _ in range(cfg.iterations):','for iteration in range(cfg.iterations):')
    change('noise = torch.randn(shape,device=obs.device)','self.iteration = iteration\n        noise = self.draws.gauss[:,iteration].transpose(0,1)')
    change('math.gumbel_softmax_sample(torch.where(has_elite[:,None],score,torch.ones_like(score)),dim=1)','(torch.where(has_elite[:,None],score,torch.ones_like(score)).log()+self.draws.gumbel).softmax(1).argmax(-1)')
    change('q[torch.randperm(cfg.num_q,device=obs.device)[:2]].mean(0)','self.draws.pair_mean(q,cfg.iterations)')
    env=dict(torch=torch,pi=pi,math=math,eligible_elites=eligible_elites,action_gate=action_gate)
    exec(src,env)
    agent._plan_spowl=types.MethodType(env['_plan_spowl'],agent)
    src=textwrap.dedent(inspect.getsource(SafePlanning.imagine))
    change('for a in actions.unbind(0):','self.context.start(actions.shape[2])\n    for a in actions.unbind(0):')
    change('self.model.next(z,a,None)','self.context.move(a)')
    change('self.model.pi(z,None)','pi(self,z,self.draws.tail[:,self.iteration])')
    change('q[torch.randperm(cfg.num_q,device=z.device)[:2]].mean(0)','self.draws.pair_mean(q,self.iteration)')
    exec(src,env);agent.imagine=types.MethodType(env['imagine'],agent)
