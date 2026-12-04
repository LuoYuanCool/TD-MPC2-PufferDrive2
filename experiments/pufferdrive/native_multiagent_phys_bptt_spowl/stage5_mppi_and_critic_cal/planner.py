"""Reuse the frozen SPOWL planner; only swap its transition and designated A1 scoring."""
import inspect
import textwrap
import types
import torch
from base import CFG,modules
modules()
from common import math
from spowl_planning import SafePlanning,bootstrap_ci,eligible_elites,action_gate
from graybox import assemble,history_next

class Transition:
    def __init__(self,agent,net,kind,obs,history,has,prev,seen):
        self.agent,self.net,self.kind=agent,net,kind
        self.obs,self.prev,self.seen=obs,prev,seen
        self.ph=agent.physical
        from fast_phys import kernels
        self.p0,self.step1,self.learn,self.score_step=kernels(agent,net)
        if kind=='P1':
            self.past,self.eff,self.mover=net.initial(obs,history,has,torch.zeros_like(has))
            self.first=net(*self.ph.split(obs),self.past,self.eff,self.mover)[:3]

    def start(self,n):
        def expand(x):
            return x[:,None].expand(-1,n,*x.shape[1:]).flatten(0,1)
        self.n=n
        self.x=expand(self.obs)
        self.pv,self.flags=expand(self.prev),expand(self.seen)
        self.alive=self.ph.active(self.x)
        self.k=0
        if self.kind=='P1':
            self.mv=expand(self.mover)
            self.cached=[expand(t) for t in self.first]

    def move(self,action,compute_cost=False,encode=True):
        a=action.reshape(-1,2)
        results=[]; velocities=[]; pasts=[]; rewards=[]; risks=[]
        # Bound temporary road x neighbor x MLP activation storage.
        stride=512 if self.kind=='P1' else 8192
        for start in range(0,len(a),stride):
            i=slice(start,start+stride)
            x=self.x[i]
            if self.kind=='P0':
                p,v=self.p0(x,a[i])
            else:
                if self.k==0:
                    body,yaw,sp=(t[i] for t in self.cached)
                else:
                    body,yaw,sp=self.learn(x,self.past_i[i],self.eff_i[i],self.mv[i])
                p,v,past=self.step1(x,a[i],body,yaw,sp)
                pasts.append(past)
            if compute_cost:
                r,c=self.score_step(x,p,a[i],self.pv[i],self.flags[i],v)
                rewards.append(torch.where(self.alive[i],r,0.))
                risks.append(torch.where(self.alive[i],c,0.))
            results.append(p)
        self.x=torch.cat(results)
        if self.kind=='P1':
            self.past_i=torch.cat(pasts)
            self.eff_i=self.x[:,8:225].unflatten(-1,(31,7))[...,3]>1e-6
        self.alive &= ~self.ph.goal(self.x)
        self.pv=a
        self.flags=torch.ones_like(self.flags)
        self.k+=1
        if compute_cost:
            return torch.cat(rewards).view(action.shape[:-1]),torch.cat(risks).view(action.shape[:-1])
        if encode:
            return self.agent.model.encode(self.x,None).reshape(*action.shape[:-1],-1)

def replace_once(src,old,new):
    if src.count(old)!=1: raise ValueError(old)
    return src.replace(old,new)

def make_functions(kind,safe):
    native=kind=='implicit'
    env=dict(math=math,torch=torch,bootstrap_ci=bootstrap_ci,eligible_elites=eligible_elites,action_gate=action_gate)
    imagine=textwrap.dedent(inspect.getsource(SafePlanning.imagine))
    if not native:
        imagine=replace_once(imagine,'for a in actions.unbind(0):','self.context.start(actions.shape[2])\n    for a in actions.unbind(0):')
        imagine=replace_once(imagine,'z = self.model.next(z,a,None)','z = self.context.move(a)')
    if not safe:
        imagine=imagine[:imagine.index('    a,_ = self.model.pi(z,None)')]+'    return reward.squeeze(-1),total_cost.squeeze(-1),local_cost.squeeze(-1),valid\n'
    plan=textwrap.dedent(inspect.getsource(SafePlanning._plan_spowl))
    if not safe:
        a=plan.index('    qa = '); b=plan.index('    pi_z = ',a)
        plan=plan[:a]+plan[b:]
    if not native:
        plan=replace_once(plan,'    prior = []','    self.context.start(cfg.num_pi_trajs)\n    prior = []')
        plan=replace_once(plan,'pi_z = self.model.next(pi_z,pi_act,None)','pi_z = self.context.move(pi_act)')
    if not native and not safe:
        plan=replace_once(plan,'reward,cost,local,valid = self.imagine(z,actions)','reward,cost,local,valid = self.physics_score(actions)')
        plan=replace_once(plan,'scores,ids,improvements,n_prior = eligible_elites(reward,cost,valid,cfg.num_pi_trajs,cfg.num_elites)','scores,ids=reward.masked_fill(~valid,-torch.inf).topk(cfg.num_elites,1)\n        improvements=valid.sum(1); n_prior=valid[:,:cfg.num_pi_trajs].sum(1)')
    plan=replace_once(plan,'    has_elite = alive.any(1)','    if self.capture:\n        self.candidates=(actions.detach().cpu(),ids.detach().cpu(),alive.detach().cpu())\n    has_elite = alive.any(1)')
    if not safe:
        plan=plan[:plan.index('    q = math.two_hot_inv')]+'''    bad=~has_elite | ~torch.isfinite(plan).all(-1)
    return plan,mean,torch.full((len(obs),13),float('nan'),device=obs.device),bad,policy,plan
'''
    exec(imagine,env)
    exec(plan,env)
    return env['_plan_spowl'],env['imagine']

def physics_score(self,actions):
    ctx=self.context
    ctx.start(actions.shape[2])
    total=0.
    for k,action in enumerate(actions):
        reward,risk=ctx.move(action,True)
        total=total+self.discount**k*(reward-CFG['w_geo']*risk)
    return total,torch.zeros_like(total),torch.zeros_like(total),torch.isfinite(total)

def install(agent,kind,safe,h):
    agent.cfg.horizon=h
    plan,imagine=make_functions(kind,safe)
    agent._plan_spowl=types.MethodType(plan,agent)
    agent.imagine=types.MethodType(imagine,agent)
    agent.physics_score=types.MethodType(physics_score,agent)
    agent.capture=False

