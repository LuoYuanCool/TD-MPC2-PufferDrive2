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

