"""Pilot30 handoff. Corrected PyTorch reference operators only. No training entry point or checkpoint loading.
Input order and constants from the installed classic vehicle_v1. Tick, masks, noise,
reshaping, gradient budgets, data validation and samplers belong to the learner.
"""
import math, torch
from torch.nn import functional as F

def state_from_obs(obs):
    x = obs[..., [0,1,2,4]]
    return x * x.new_tensor([200.,200.,100.,30.])

def kinematics(p, a, dt=.1):
    # Valid moving-vehicle rows only. No resets, stops or contact handled here.
    gx,gy,v,length=p.unbind(-1)
    accel,steer=a.unbind(-1)
    v=(v+4.*dt*accel).clamp(-100.,100.)
    tangent=steer.tan()
    beta=(.5*tangent).tanh()
    yaw=dt*v*beta.cos()*tangent/length.clamp_min(.05)
    x=gx-dt*v*beta.cos()
    y=gy-dt*v*beta.sin()
    c,s=yaw.cos(),yaw.sin()
    return torch.stack((c*x+s*y,c*y-s*x,v,length),-1)

def features(p):
    gx,gy,v,L=p.unbind(-1)
    r=(gx.square()+gy.square()+1.).sqrt()
    return torch.stack((gx/r,gy/r,torch.log1p(r)/math.log(201),v/30.,L/6.),-1)

def add_motion(pre_norm, W, p):
    # Inject BEFORE first LayerNorm, not into an action or the value target.
    return pre_norm+F.linear(features(p),W)

def point_loss(mu, target, mask):
    # Each tensor is [batch,time,2], both target and mask are detached.
    # d/dmu = tanh(mu) - target, including when the mean saturated incorrectly.
    w=mask.detach().to(mu.dtype)
    u=torch.where(w>0,mu,0.)
    y=torch.where(w>0,target.detach(),0.)
    ell=torch.logaddexp(u,-u)-u*y
    count=w.sum((-2,-1))
    item=(ell*w).sum((-2,-1))/count.clamp_min(1.)
    return item.sum()/(count>0).sum().clamp_min(1)

def response_loss(y_pos,y_neg,t_pos,t_neg,mask,delta=.05):
    # Inputs are action means AFTER tanh. Assumes each batch row is one scene.
    w=mask.detach().to(y_pos.dtype)
    valid=w>0
    pred=torch.where(valid,y_pos-y_neg,0.)
    diff=torch.where(valid,(t_pos-t_neg).detach(),0.)
    loss=F.huber_loss(pred,diff,reduction="none",delta=delta)
    count=w.sum((-2,-1))
    item=(loss*w).sum((-2,-1))/count.clamp_min(1.)
    return item.sum()/(count>0).sum().clamp_min(1)

@torch.no_grad()
def midpoint(current, previous, trainable):
    # Only encoder and policy. Static buffers must agree exactly. Never blend Adam.
    assert current.keys()==previous.keys()
    assert set(trainable)<=current.keys()
    out={}
    for name,x in current.items():
        y=previous[name]
        if name in trainable:
            assert x.is_floating_point() and x.shape==y.shape
            out[name]=torch.lerp(y,x,.5)
        else:
            assert torch.equal(x,y),name
            out[name]=x.clone()
    return out

def test():
    torch.set_num_threads(1)
    torch.manual_seed(2901)
    dt=torch.float64
    p=torch.tensor([[31.,4.,8.,4.2],[-5.,-11.,-2.,4.9]],dtype=dt)
    a=torch.tensor([[.1,-.2],[.32,.4]],dtype=dt,requires_grad=True)
    def h3(u):
        q=p
        for _ in range(3):q=kinematics(q,u)
        return q
    assert torch.autograd.gradcheck(h3,(a,),eps=1e-6,atol=1e-5,rtol=1e-4)
    W=torch.randn(6,5,dtype=dt)*.01
    act=add_motion(torch.zeros(2,6,dtype=dt),W,h3(a))
    assert torch.autograd.grad(act.sum(),a)[0].abs().min()>0
    mu=torch.tensor([[[40.,-40.]]],requires_grad=True)
    ref=torch.tensor([[[-1.,1.]]],requires_grad=True)
    mask=torch.tensor([[[True,False]]])
    loss=point_loss(mu,ref,mask)
    grad,off=torch.autograd.grad(loss,(mu,ref),allow_unused=True)
    assert grad.tolist()==[[[2.,0.]]] and off is None
    b=torch.ones_like(mu,requires_grad=True)
    v=response_loss(b,b*0,ref,ref*0,mask)
    g,off=torch.autograd.grad(v,(b,ref),allow_unused=True)
    assert torch.allclose(g,torch.tensor([[[.05,0.]]])) and off is None
    assert float(point_loss(mu.detach(),ref,mask&False))==0.
    ar={'weight':torch.ones(2),'id':torch.tensor(1)}
    pr={'weight':torch.zeros(2),'id':torch.tensor(1)}
    y=midpoint(ar,pr,['weight'])
    assert y['weight'].tolist()==[.5,.5] and ar['weight'].sum()==2 and pr['weight'].sum()==0
    # Regression test. Two aligned branches, only the first axis is taught.
    # point_loss reduces over both branches; response_loss over one paired difference.
    mu=torch.zeros(1,2,2,dtype=dt,requires_grad=True)
    target=torch.tensor([[[.4,0.],[.2,0.]]],dtype=dt)
    valid=torch.tensor([[[True,False],[True,False]]])
    a,b=mu.tanh().split(1,1)
    t1,t2=target.split(1,1)
    H=response_loss(a,b,t1,t2,valid[:,:1])
    old=F.smooth_l1_loss((a-b)[:,:,0],(t1-t2)[:,:,0],beta=.05) # counterexample only
    P=point_loss(mu,target,valid)
    def grad(obj):
        g=torch.autograd.grad(obj,mu,retain_graph=True)[0]
        assert (g[:,:,1]==0).all()
        return g[0,:,0]
    torch.testing.assert_close(grad(P+.5*H),torch.tensor([-.225,-.075],dtype=dt))
    torch.testing.assert_close(grad(P+.5*old),torch.tensor([-.7,.4],dtype=dt))
    torch.testing.assert_close(grad(P+.5*H),grad(P+.025*old))
    print('point+0.5*Huber',grad(P+.5*H).tolist())
    print('old counterexample',grad(P+.5*old).tolist())
    assert not torch.cuda.is_initialized()
    print('PASS CPU H3 gradcheck, coupled loss scale, axis mask, saturation, detach, empty masks, midpoint.')
if __name__=='__main__':test()
