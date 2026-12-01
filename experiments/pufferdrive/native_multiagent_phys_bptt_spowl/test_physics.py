"""Synthetic geometry and isolated one-update equivalence checks."""
from dataclasses import asdict

import numpy as np
import torch

from experiment_io import CHECKPOINT, DIAG, OUT, SPOWL, dump, load, physical
from offline_common import restore_rng, rng_state
from spowl_agent import StructuredSPOWL, configuration, initialize, layout_for_loading
from phys_bptt_agent import PhysBPTTSPOWL
from phys_world_model import SmoothParams


def geometry_checks(wm):
    wm=wm.to(dtype=torch.float64)
    ego=torch.zeros((2,1121),dtype=torch.float64)
    ego[:,0]=.2
    ego[:,2]=.10
    ego[:,3]=.12
    ego[:,4]=.16
    ego[:,7]=1./3
    ego[1,5]=1.
    act=torch.tensor([[.21,.19],[-.19,-.23]],dtype=torch.float64,requires_grad=True)
    nxt,_,motion=wm.step(ego,act)
    assert torch.equal(nxt[:,8:],torch.zeros_like(nxt[:,8:]))
    assert torch.equal(nxt[:,3:5],ego[:,3:5]) and torch.equal(nxt[:,6:8],ego[:,6:8])
    assert wm.active(ego).all()
    xyz=wm.rollout(ego,1,gamma=.95,actions=act[None])
    assert xyz[1].eq(0.).all()
    dx=torch.autograd.grad(xyz[0].sum(),act,retain_graph=True)[0]
    eps=1e-5
    ref=[]
    for dim in range(2):
        shift=torch.zeros_like(act)
        shift[:,dim]=eps
        pos=wm.rollout(ego,1,gamma=.95,actions=(act+shift)[None])[0]
        neg=wm.rollout(ego,1,gamma=.95,actions=(act-shift)[None])[0]
        ref.append((pos-neg)/(2*eps))
    assert torch.allclose(dx,torch.stack(ref,1),atol=1e-8,rtol=.001)
    obs=ego[:1].clone()
    obs[0,8:15]=torch.tensor([.1,.01,.14,.16,1.,0.,.09])
    obs[0,225:232]=torch.tensor([0.,-.02,.04,.001,1.,0.,2.])
    new=wm.step(obs,act[:1])[0]
    new_eq=(torch.cos(motion[0,3]),-torch.sin(motion[0,3]))
    assert torch.allclose(new[0,12:14],torch.stack(new_eq))
    assert torch.allclose(new[0,229:231],torch.stack(new_eq))
    assert wm.costs(obs,new,act[:1],act[:1],torch.ones(1,dtype=torch.bool),torch.tensor([[10.,0.]]))[1].item()>0
    born=ego[:1].clone()
    born[:,0]=.013
    born[:,2]=.11
    zero=torch.zeros((3,1,2),dtype=torch.float64)
    one=wm.rollout(born,1,gamma=.95,actions=zero[:1])[0]
    three=wm.rollout(born,3,gamma=.95,actions=zero)[0]
    assert torch.allclose(one,3*three) and one.abs().item()>1e-6
    return float((dx-torch.stack(ref,1)).abs().max())


def full_update_checks(params):
    initialize()
    cfg,safety=configuration()
    cfg.compile=False
    saved=load(CHECKPOINT)
    layout=layout_for_loading(saved["native_layout"])
    original=StructuredSPOWL(cfg,layout,safety)
    variant=PhysBPTTSPOWL(cfg,layout,safety,params,channel="both",bptt_coef=0.)
    original.load(saved)
    variant.load(saved)
    with np.load(DIAG/"raw/validation-000.npz") as stream:
        lanes=np.flatnonzero(stream["length"]>=3)[:8]
        x=stream["obs"][lanes,:4].transpose(1,0,2).copy()
        a=stream["action"][lanes,:3].transpose(1,0,2).copy()
        rewards=stream["reward"][lanes,:3].T.copy()[...,None]
        y=np.stack([stream["term"][lanes,:3].T,stream["trunc"][lanes,:3].T,stream["event"][lanes,:3].T!=0],-1).astype(np.float32)
    obs,actions,reward,packed=[torch.as_tensor(v,device=variant.device) for v in (x,a,rewards,y)]
    torch.cuda.synchronize()
    state=rng_state()
    gradients=[]
    result=[]
    raw_gradients=[]
    for agent in (original,variant):
        def capture(opt,*_):
            gradients.append([p.grad.detach().clone() for group in opt.param_groups for p in group["params"]])

        raw={}
        def keep_gradient(name):
            def save(gradient):
                raw.setdefault(name,[]).append(gradient.detach().clone())
            return save

        hooks=[opt.register_step_pre_hook(capture) for opt in (agent.optim,agent.pi_optim)]
        hooks.extend(v.register_hook(keep_gradient(k)) for k,v in agent.model.named_parameters() if v.requires_grad)
        restore_rng(state)
        result.append(agent._update(obs,actions,reward,packed))
        for h in hooks:
            h.remove()
        raw_gradients.append(raw)
    assert raw_gradients[0].keys()==raw_gradients[1].keys() and raw_gradients[0]
    for k, grads in raw_gradients[0].items():
        other_grads=raw_gradients[1][k]
        assert len(grads)==len(other_grads) and all(torch.equal(x,y) for x,y in zip(grads,other_grads))
    for u,v in ((gradients[0],gradients[2]),(gradients[1],gradients[3])):
        assert all(torch.equal(a,b) for a,b in zip(u,v))
    other=variant.model.state_dict()
    assert all(torch.equal(v,other[k]) if isinstance(v,torch.Tensor) else v==other[k]
               for k,v in original.model.state_dict().items())
    assert all(torch.equal(v,result[1][k]) for k,v in result[0].items())

    variant.bptt_coef=.01
    loss=variant.physical_loss(obs[0])
    loss.backward()
    assert all(p.grad is None for p in variant.model._encoder.parameters())
    assert all(p.grad is None for n,p in variant.model.named_parameters() if not n.startswith("_pi."))
    norms=[float(p.grad.norm()) for p in variant.model._pi.parameters()]
    assert all(np.isfinite(norms)) and sum(norms)>0.
    variant.model.zero_grad(set_to_none=True)
    combined=variant._update(obs,actions,reward,packed)
    assert all(torch.isfinite(v) for v in combined.values())
    assert all(p.grad is None for p in variant.model.parameters())
    return dict(bitwise_parameter_updates=True,bitwise_preclip_gradients=True,bitwise_optimizer_step_gradients=True,
                encoder_has_no_auxiliary_gradients=True,physical_only_gradient_layer_norms=norms,
                combined_gradient_norm=float(combined["combined_pi_grad_norm"]))


def main():
    params=asdict(SmoothParams(.12,.12,.24,.05,.05))
    test=geometry_checks(physical(params,"cpu"))
    values=full_update_checks(params)
    dump(OUT/"results/unit_tests.json",dict(passed=True,synthetic_fd_max_abs_error=test,**values))
    print("Physics, finite difference, strict gradient isolation and bitwise B0 equivalence passed.",flush=True)


if __name__=="__main__":
    main()
