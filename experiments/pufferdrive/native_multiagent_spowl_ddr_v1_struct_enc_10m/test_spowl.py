"""Targeted tests for Replay, terminal gating, policy constraints and planner fallback."""
import argparse
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

from spowl_agent import (ROOT, BASE, StructuredSPOWL, CostReplay, configuration, initialize,
                         lagrangian, layout_for_loading, read)
from spowl_planning import SafePlanning, action_gate, bootstrap_ci, eligible_elites
from cost_budget import cost_to_go, windows
from structured_agent import make_agent
from offline_common import load


def test_cost_labels(cfg):
    replay = CostReplay(replace(cfg,buffer_size=24,batch_size=8))
    for i, truncated in enumerate((False,True)):
        e = torch.tensor([0,0,1,2,0],dtype=torch.uint8)
        term = torch.tensor([float("nan"),0,0,0,int(not truncated)])
        trunc = torch.tensor([0,0,0,0,int(truncated)],dtype=torch.bool)
        td = TensorDict(dict(obs=torch.full((5,2),float(i)), action=torch.zeros(5,2),
                             reward=torch.tensor([float("nan"),0,1,2,3]),terminated=term,truncated=trunc,event=e),
                        batch_size=(5,))
        replay.add(td)
        assert td["cost"][0].isnan() and td["cost"][1:].tolist()==[0,1,1,0]
    batch = replay.sample_updates(8)
    assert (batch["episode"]==batch["episode"][:,:1]).all()
    for b in batch.unbind(0):
        obs,action,rew,labels,task = replay._prepare_batch(b)
        assert torch.equal(labels[...,2].cpu(),(b["event"][1:]>0).cpu().float())
        assert labels.isfinite().all() and rew.isfinite().all()
        assert not labels[:-1,:,:2].any()
    g = .997
    arr = cost_to_go(np.array([0,1,0,1]))
    np.testing.assert_allclose(arr,[g+g**3,1+g**2,g,1,0])
    np.testing.assert_allclose(windows(arr).mean(),(sum(arr)+sum(arr[1:4]))/8)


class TinyWorld:
    def reward(self,z,a,task):
        return a[...,:1]

    def termination(self,z,task):
        return (z[...,:1]>0).float()

    def next(self,z,a,task):
        return z+a[...,1:]

    def pi(self,z,task):
        return z.expand(*z.shape[:-1],2)*0,{}

    def Q(self,z,a,task,return_type):
        return torch.ones((5,*z.shape))


def test_termination():
    obj = SafePlanning()
    obj.model = TinyWorld()
    obj.cfg = SimpleNamespace(num_q=5,num_bins=0)
    obj.discount,obj.cost_discount = .95,.997
    obj.predictions = lambda z,a,kind: torch.ones((5,*z.shape))
    action = torch.tensor([[[[1.,1.],[1.,0.],[1.,0.],[1.,0.]]],
                           [[[2.,0.],[2.,0.],[2.,0.],[2.,0.]]],
                           [[[3.,0.],[3.,0.],[3.,0.],[3.,0.]]]])
    # All four transitions incur a cost. Only reaching the goal on lane
    # zero removes later terms and terminal bootstrapping.
    reward,cost,local,valid = obj.imagine(torch.zeros(1,4,1),action)
    torch.testing.assert_close(reward[0,:1],torch.tensor([1.]))
    torch.testing.assert_close(cost[0,:1],torch.tensor([1.]))
    torch.testing.assert_close(cost[0,1:],torch.full((3,),1+.997+.997**2+.997**3))
    assert valid.all()
    action[0,0,1,0]=float("nan")
    assert not obj.imagine(torch.zeros(1,4,1),action)[3][0,1]


def test_planning():
    reward=torch.arange(512,dtype=torch.float32).repeat(2,1)
    cost=reward.clone()
    finite=torch.ones_like(reward,dtype=torch.bool)
    finite[0,:4]=False
    finite[1,:24]=False
    reward[~finite]=torch.nan
    values,ids,improve,n=eligible_elites(reward,cost,finite,24,64)
    assert improve.tolist()==[0,0] and n.tolist()==[20,0]
    assert set(ids[0,values[0].isfinite()].tolist())==set(range(4,24))
    assert not values[1].isfinite().any()
    cheap = -reward[0:1]
    values,ids,improve,n=eligible_elites(reward[0:1],cheap,finite[0:1],24,64)
    assert improve.item()>=64 and values.isfinite().sum()==64
    lo,hi=bootstrap_ci(torch.ones(3,5))
    assert (lo==1).all() and (hi==1).all()
    plan=torch.ones(3,2)
    policy=torch.zeros(3,2)
    a,accepted,failed=action_gate(plan,policy,torch.tensor([True,True,False]),torch.ones(3,dtype=torch.bool),
        torch.tensor([2.,2.,2.]),torch.tensor([.1,5.,.1]),lo,hi,torch.ones(3,dtype=torch.bool))
    assert accepted.tolist()==[True,False,False] and failed.tolist()==[False,False,True]
    assert a.tolist()==[[1.,1.],[0.,0.],[0.,0.]]


def test_learning(cfg,safety):
    cfg=replace(cfg,compile=False)
    layout=layout_for_loading(read(BASE/"configs/resolved.json")["native_layout"])
    initialize()
    baseline=make_agent(cfg,layout,training=False)
    original=baseline.model.state_dict()
    initialize()
    agent=StructuredSPOWL(cfg,layout,safety)
    for k,v in original.items():
        if isinstance(v,torch.Tensor):
            assert torch.equal(v,agent.model.state_dict()[k]),k
    del baseline,original
    c=agent.model.cost_values
    p=next(c.parameters())
    target=next(agent.model.target_cost_values.parameters())
    with torch.no_grad():
        original=target.clone()
        p.add_(.1)
        agent.soft_update_cost()
        torch.testing.assert_close(target,original+.001)
        c.params["2","weight"].normal_(0,.01)
    z=torch.randn(9,512,device=agent.device)
    a=torch.randn(9,2,device=agent.device,requires_grad=True)
    agent.cost_values(z,a,detach=True).sum().backward()
    assert a.grad.abs().sum()>0
    assert all(p.grad is None for p in c.parameters())
    assert not {id(p) for p in c.parameters()} & {id(p) for g in agent.pi_optim.param_groups for p in g["params"]}
    g=torch.tensor(.4,requires_grad=True)
    psi,lam,mu=lagrangian(g,torch.tensor(1e-6),torch.tensor(5e-9))
    psi.backward()
    torch.testing.assert_close(g.grad,lam)
    assert mu>5e-9


def verify_smoke():
    s=load(ROOT/"smoke/checkpoints/resume.pt")
    end=read(ROOT/"smoke/logs/complete.json")
    assert s["step"]==s["updates"]==2048 and end["numeric_failures"]==0
    assert "cost" in s["buffer"]["_storage"]["_storage"]
    cfg, settings = configuration()
    agent=StructuredSPOWL(replace(cfg,compile=False),layout_for_loading(s["native_layout"]),settings)
    from offline_common import restore_agent
    restore_agent(agent,s)
    for name in ("lagrange_multiplier","penalty_multiplier","actor_update_count","cost_limit"):
        assert torch.equal(getattr(agent.model,name).cpu(),s["model"][name])
    assert agent.optim.state and agent.pi_optim.state
    for name in ("cost_loss","cost_value_loss","pi_loss","psi","actual_cost"):
        assert np.isfinite(end["metrics"][name])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke-checkpoint",action="store_true")
    a=p.parse_args()
    if a.smoke_checkpoint:
        verify_smoke()
        print("Smoke checkpoint, cost labels, losses and optimization states verified.")
    else:
        cfg,safety=configuration()
        test_cost_labels(cfg)
        test_termination()
        test_planning()
        test_learning(cfg,safety)
        print("Replay, termination, MPPI finite fallback, Bootstrap and gradient tests passed.")
