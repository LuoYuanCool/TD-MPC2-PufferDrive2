"""The only new training term. No extra draws, no suffix entropy."""
import math
import torch
from torch.nn import functional as F
from common import math as tdmath

def squashed(mu,log_std,eps):
    assert mu.dtype==log_std.dtype==eps.dtype==torch.float32 and mu.shape[-1]==2
    u=mu+log_std.exp()*eps
    logp_g=tdmath.gaussian_logprob(eps,log_std)
    log_j=(2*(math.log(2.)-u-F.softplus(-2*u))).sum(-1,keepdim=True)
    return u.tanh(),mu.shape[-1]*(-logp_g+log_j),u

def actor_start(model,z):
    assert not model.cfg.multitask
    mu,raw=model._pi(z).chunk(2,-1)
    ls=tdmath.log_std(raw,model.log_std_min,model.log_std_dif)
    eps=torch.randn_like(mu)
    a,h,u=squashed(mu,ls,eps)
    return a,dict(mu=mu,log_std=ls,eps=eps,u=u,scaled_entropy=h,entropy=h/2)

def measure(info,action,risk,eligible,valid,params,reward,lam,rho,coef,masked_mean,vec):
    """Differentiate on the very graph used for the update. Leave .grad untouched."""
    mu,ls,eps,h=(info[k] for k in ('mu','log_std','eps','scaled_entropy'))
    def loss(y):
        return -(masked_mean(coef*y,valid,(1,2))*rho).mean()
    # Old C_v12 score is for paired logging only.
    logp=tdmath.gaussian_logprob(eps,ls)
    _,_,squash=tdmath.squash(mu,info['u'],logp)
    old=-squash*((logp*mu.shape[-1])/(squash+1e-8))
    old_vec=vec(loss(old),params)
    hv=vec(loss(h),params)
    gross=vec(reward,params)
    out=dict(entropy_applied=float(hv.norm()/(1+lam)),old_entropy_applied=float(old_vec.norm()/(1+lam)),
             return_only_applied=float((gross-hv).norm()/(1+lam)),
             entropy_cos=(float(F.cosine_similarity(hv,old_vec,dim=0,eps=1e-12))
                          if min(float(hv.norm()),float(old_vec.norm()))>1e-12 else None),
             entropy_new=float(h[valid].mean().detach()),entropy_old=float(old[valid].mean().detach()),
             valid=int(valid.sum()),risk_valid=int(eligible.sum()))
    ga,gu=torch.autograd.grad(risk.sum(),(action,info['u']),retain_graph=True)
    for key,y in [('old',old),('new',h)]:
        dm,ds=torch.autograd.grad(y.sum(),(mu,ls),retain_graph=True)
        for j,axis in enumerate(['long','steer']):
            for k,t in [('mu',dm),('log_std',ds)]:
                x=t[...,j][valid.squeeze(-1)]
                out[f'{axis}_{key}_d_{k}']=float(x.mean())
                out[f'{axis}_{key}_abs_d_{k}']=float(x.abs().mean())
    for j,axis in enumerate(['long','steer']):
        mask=valid.squeeze(-1); risk_mask=eligible.squeeze(-1)
        a=action[...,j].detach()
        v=a[mask]
        x,y,g=a[risk_mask],gu[...,j][risk_mask],ga[...,j][risk_mask]
        strong=g.abs()>1e-7
        inward=(x.abs()>=.99)&strong&(x*g>0)
        weak=y.abs()<=1e-7
        row=dict(pos=float((v>=.99).float().mean()),neg=float((v<=-.99).float().mean()),
                 sat=float((v.abs()>=.99).float().mean()),abs_mu=float(mu[...,j].detach()[mask].abs().mean()),
                 sigma=float(ls[...,j].detach()[mask].exp().mean()),jac=float((1-v.square()).mean()),
                 risk_sat_n=int((x.abs()>=.99).sum()),risk_pos_n=int((x>=.99).sum()),risk_neg_n=int((x<=-.99).sum()),
                 sat_strong_n=int(((x.abs()>=.99)&strong).sum()),weak_n=int((~strong).sum()),strong_n=int(strong.sum()),lost_n=int((strong&weak).sum()),
                 inward_n=int(inward.sum()),inward_lost_n=int((inward&weak).sum()),
                 ga_norm=float(g.norm()),gu_norm=float(y.norm()))
        for name,n,d in [('weak',row['weak_n'],out['risk_valid']),('lost',row['lost_n'],row['strong_n']),
                         ('inward_fraction',row['inward_n'],row['sat_strong_n']),
                         ('inward_lost',row['inward_lost_n'],row['inward_n'])]:
            row[name]=n/d if d else None
        out.update({axis+'_'+k:v for k,v in row.items()})
    if not all(math.isfinite(x) for x in out.values() if x is not None):
        raise FloatingPointError('Nonfinite actor diagnostic')
    return out
