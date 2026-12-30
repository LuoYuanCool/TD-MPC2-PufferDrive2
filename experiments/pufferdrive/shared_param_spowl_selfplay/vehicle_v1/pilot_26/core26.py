"""Pilot26 design primitives; standalone CPU test, no training loop or file I/O.
Real control inputs c(t) and world states w(t) use [512 physical, 31 static, 1 clock].
The production harness still has to handle masking, RNG, replay, CUDA graphs and restore.
"""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F

@torch.no_grad()
def fit_delta(w, w_pred, c, c_next, valid, ridge=.01, dim=512):
    """Use one actual transition for each row. Zero-centered slope prior, free intercept.
    w_pred is D(w, a_replay), not the encoder of the true successor.
    """
    x=(w_pred[...,:dim]-w[...,:dim])[valid].double()
    y=(c_next[...,:dim]-c[...,:dim])[valid].double()
    if x.ndim!=2 or x.shape!=y.shape or len(x)<2:
        raise ValueError('not enough valid one-step transitions')
    xb=x.mean(0);yb=y.mean(0)
    xc=x-xb
    gram=xc.T@xc
    r=ridge*gram.diagonal().mean().clamp_min(1e-12)
    m=torch.linalg.solve(gram+r*torch.eye(dim,device=x.device,dtype=x.dtype),xc.T@(y-yb))
    b=yb-xb@m
    if not (torch.isfinite(m).all() and torch.isfinite(b).all()):
        raise ValueError('non-finite delta bridge')
    return m.to(w),b.to(w)

def control_next(c,w,w_pred,m,b):
    """Allow input gradients through w_pred. No direct shortcut gradient into c or w."""
    d=m.size(0)
    physical=c[...,:d].detach()+(w_pred[...,:d]-w[...,:d].detach())@m.detach()+b.detach()
    return torch.cat((physical,c[...,d:-1].detach(),w_pred[...,-1:].detach()),-1)

def frozen_call(module,*args):
    """Detach weights only. Do not put the forward under torch.no_grad()."""
    state={n:p.detach() for n,p in module.named_parameters()}
    state.update({n:b.detach() for n,b in module.named_buffers()})
    return torch.func.functional_call(module,state,args)

def interval_loss(raw,target,eps=(.05,.02)):
    """Coordinate-wise penalty, unbounded on the correct side at saturated labels.
    The target is a verified, executed deterministic action, not its raw mean.
    """
    e=raw.new_tensor(eps)
    t=target.detach()
    if raw.shape!=t.shape:raise ValueError('shape mismatch')
    lo=t-e; hi=t+e
    inv=lambda x: torch.atanh(x.clamp(-1+1e-6,1-1e-6))
    lower=torch.where(lo<=-1,0.,F.relu(inv(lo)-raw))
    upper=torch.where(hi>=1,0.,F.relu(raw-inv(hi)))
    gap=lower+upper
    return F.smooth_l1_loss(gap,torch.zeros_like(gap),beta=.1,reduction='none')

def test():
    torch.manual_seed(26);torch.set_num_threads(1)
    # Small dimensions simplify independent verification of graph edges.
    f,d,batch=12,8,192
    ew=nn.Linear(f,d+3);ec=deepcopy(ew)
    head=nn.Sequential(nn.Linear(d+3,16),nn.Mish(),nn.Linear(16,4))
    dyn=nn.Linear(d+3+2,d+3)
    obs=torch.randn(batch,f);other=torch.randn_like(obs)
    pi=lambda:head(ec(obs))[...,:2].tanh()
    before=pi().detach()
    assert torch.equal(ew(obs),ec(obs))
    with torch.no_grad():ew.weight.add_(.1*torch.randn_like(ew.weight))
    assert torch.equal(before,pi())
    w=ew(obs).detach();c=ec(obs);a=head(c)[...,:2].tanh()
    pred=frozen_call(dyn,torch.cat((w,a),-1))
    M,b=fit_delta(w,pred,c,ec(other),torch.ones(batch,dtype=torch.bool),dim=d)
    z=control_next(c,w,pred,M,b)
    assert torch.equal(z[:,d:-1],c[:,d:-1]) and torch.equal(z[:,-1],pred[:,-1])
    tail=frozen_call(head,z)[...,:2].tanh()
    assert not M.requires_grad and not b.requires_grad
    loss=tail.square().mean()
    da,=torch.autograd.grad(loss,a,retain_graph=True)
    loss.backward()
    assert da.norm()>0 and ec.weight.grad.norm()>0 and head[0].weight.grad.norm()>0
    assert all(p.grad is None for p in [*ew.parameters(),*dyn.parameters()])
    u=torch.tensor([[30.,-30.],[30.,-30.],[0.,0.]],requires_grad=True)
    target=torch.tensor([[-1.,1.],[1.,-1.],[0.,0.]])
    interval_loss(u,target).sum().backward()
    assert u.grad[0,0]>0 and u.grad[0,1]<0 and not u.grad[1:].abs().any()
    print('CPU primitive tests OK: world isolation, static/clock, tail input gradient, saturation interval.')
if __name__=='__main__':test()
