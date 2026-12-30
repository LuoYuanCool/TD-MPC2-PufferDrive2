"""Paired three-step value differences and supervised actions, using the original optimizers."""
import copy
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
EVERY=4
AVC=.05
# A real 64-example BC batch has norm ~28 before scaling vs ~0.02-0.03 in RL.
BC=.001

def teacher_pi(ag):
    pi=copy.deepcopy(ag.model._pi)
    path=ROOT.parent/'pilot_05_ego/R0-LR/checkpoints/inference-ema-00350000.pt'
    saved=torch.load(path,map_location='cpu',mmap=True,weights_only=False)['model']
    pi.load_state_dict({k[4:]:v for k,v in saved.items() if k.startswith('_pi.')})
    return pi.eval().requires_grad_(False)

def values(ag,read,pi,x,plan,actor):
    """Compare holding a for 3 steps with handing back now. Both use the frozen reference suffix."""
    from C_v8.cv8_model import decode
    with torch.no_grad():
        z=ag.model.encode(x,None).repeat(2,1)
    a=torch.cat([plan,actor])
    w=torch.ones_like(a[:,:1])
    goal=cost=torch.zeros_like(w)
    for j in range(3):
        ev=read(z,a)[1]
        goal=goal+w*ev[:,1:2]
        cost=cost+w*ev[:,2:].sum(-1,keepdim=True)
        z=ag.model.next(z,a,None)
        w=w*ev[:,:1]*ag.before_deadline(z)
        with torch.no_grad():
            a=pi(z).chunk(2,-1)[0].tanh()
            if j<2: a=torch.cat([plan,a[len(x):]])
    prob=decode(ag,z,ag.predictions(z,a,'task_values'))[1]
    # Preserve the original separation: only the cost ensemble learns from risk errors.
    p=ag.predictions(z.detach(),a,'cost_values')[...,:1].sigmoid().mean(0)
    return torch.cat((goal+w*prob,cost.detach()+w.detach()*p),1).chunk(2)

def targets(y,yr):
    def indicators(u):
        return torch.stack((u==0,(u==1)|(u==2)),1).float()
    return indicators(y)-indicators(yr)

def actor_loss(ag,x,a):
    with torch.no_grad():
        z=ag.model.encode(x,None)
    mu=ag.model._pi(z).chunk(2,-1)[0]
    # d/dmu is tanh(mu)-a even near +/-1. No inverse tanh or clipping of boundary actions.
    return F.binary_cross_entropy_with_logits(2*mu,(a+1)/2)

class Extra:
    def __init__(self,run,stack):
        self.run=run
        self.avc=run.route in ('B','D','E')
        self.actor=run.route in ('C','D','E')
        ag=run.ag
        self.step=run.updates
        with np.load(ROOT/'data/train.npz') as f:
            def tensor(x):return torch.as_tensor(x,device=ag.device)
            if self.avc:
                self.pi=teacher_pi(ag)
                p=f['h']==3
                self.pairs=tuple(tensor(f[k][p]) for k in ('x','plan','actor','y','yr'))
            if self.actor:
                self.anchors=tuple(tensor(f[k]) for k in ('ref_x','ref_a'))
                if run.route=='E':
                    # An adjacent hand-back pair changes only the very next action.
                    pos=(f['h']==1)&(f['y']==0)&(f['yr']!=0)
                    self.demo=tuple(tensor(f[k][pos]) for k in ('x','plan'))
                else:
                    self.demo=tuple(tensor(f[k]) for k in ('demo_x','demo_a'))
        learner=run.learner
        self.original=learner.update
        self.objectives=learner.objectives
        stack.enter_context(patch.object(learner,'update',self.update))
        if self.actor:stack.enter_context(patch.object(learner,'objectives',self.with_bc))

    def sample(self,data,n,offset):
        # Key by update so resume and ablations see identical examples without changing the RL RNG.
        rng=np.random.default_rng(self.step*10+offset)
        idx=torch.as_tensor(rng.integers(len(data[0]),size=n),device=self.run.ag.device)
        return [v.index_select(0,idx) for v in data]

    def with_bc(self,*args,**kw):
        result=self.objectives(*args,**kw)
        if self.step%EVERY:return result
        (reward,cost),*others=result
        x,a=[torch.cat(v) for v in zip(self.sample(self.demo,32,2),self.sample(self.anchors,32,3))]
        bc=actor_loss(self.run.ag,x,a)
        self.terms['bc']=bc.detach()
        return ((reward+BC*bc,cost),*others)

    def update(self,batch,k,**kw):
        self.step=k+1
        if self.step%EVERY:return self.original(batch,k,**kw)
        self.terms={}
        learner=self.run.learner
        if self.avc:
            x,plan,actor,y,yr=self.sample(self.pairs,64,1)
            first,second=values(self.run.ag,self.run.online.read,self.pi,x,plan,actor)
            loss=(first-second-targets(y,yr)).square().mean(0)
            self.terms.update(goal_diff=loss[0].detach(),risk_diff=loss[1].detach())
            (AVC*loss.sum()).backward()
            # The captured graph starts with its own gradient buffers. Use the same eager
            # world update as joint replay for this step so the gradients are summed before clipping.
            with patch.object(learner,'_wm_update_captured',learner._update_world_model_only):
                stats,grads=self.original(batch,k,**kw)
        else:
            stats,grads=self.original(batch,k,**kw)
        stats.update(self.terms)
        return stats,grads
