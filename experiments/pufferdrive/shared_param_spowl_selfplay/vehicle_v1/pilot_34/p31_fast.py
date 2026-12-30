"""Pilot31 B/D integration helpers. No optimizer step, job I/O or project globals."""
import math
import torch
import torch.nn.functional as F

def root31(model, z, tdmath):
    """Use instead of the one root model.pi call, in B and D only."""
    mu,raw = model._pi(z).chunk(2,dim=-1)
    ls=tdmath.log_std(raw,model.log_std_min,model.log_std_dif)
    eps=torch.randn_like(mu)
    u=mu+eps*ls.exp()
    logj=2*(math.log(2.)-u-F.softplus(-2*u))
    ent=-tdmath.gaussian_logprob(eps,ls)+logj.sum(-1,keepdim=True)
    return u.tanh(),dict(mean=mu.tanh(),log_std=ls,mu=mu,u=u,eps=eps,
                         entropy=ent,scaled_entropy=2*ent,action_prob=1.)

def _norm(gs):
    return torch.stack(torch._foreach_norm(list(gs))).norm()

def response_d(m,data,dyn,response_loss,point_loss,add_cap,metrics):
    """D only, inside existing freeze(self.actor), m.eval(), after world.backward.
    Original response_loss, point_loss, add_cap come directly from Pilot30.
    Return h, pred_delta, truth_delta, old_raw, merged, old_capped.
    """
    root,seq,real,ok=data
    def mu(z):return m._pi(z).chunk(2,dim=-1)[0]
    with torch.no_grad():
        y=mu(m.encode(real,None)).tanh()
        z=m.encode(root,None).unsqueeze(1).expand(-1,2,-1)
    future=[]
    for t in range(3):
        z=m.next(z,seq[:,:,t].detach(),None)
        if t!=1:future.append(z)
    u=mu(torch.stack(future,2))
    p=u.tanh()
    h=response_loss(p[:,0],p[:,1],y[:,0],y[:,1],ok[...,None].expand(-1,-1,2))
    n=len(root)
    mask=ok[:,None,:,None].expand(-1,2,-1,1).reshape(n,4,1)
    level=point_loss(u[...,:1].reshape(n,4,1),y[...,:1].reshape(n,4,1),mask)
    gd=list(torch.autograd.grad(h,dyn,retain_graph=True))
    gl=list(torch.autograd.grad(level,dyn))
    old=add_cap(gd,dyn,.10,'resp',metrics)
    b=metrics['resp_main']
    weighted=torch._foreach_mul(gl,.001)
    ln=_norm(weighted)
    factor=(.02*b/ln.clamp_min(1.e-25)).clamp(max=1.)
    extra=torch._foreach_mul(weighted,factor)
    total=torch._foreach_add(old,extra)
    scale=(.10*b/_norm(total).clamp_min(1.e-25)).clamp(max=1.)
    q=[torch.where(ln*factor>0,t,o) for t,o in zip(torch._foreach_mul(total,scale),old)]
    # This is before global clipping and Adam. It is not an actual parameter displacement.
    metrics.update(level_loss=level.detach(),level_h1=ok[:,0].float().sum(),
                   level_h3=ok[:,1].float().sum(),level_weighted=ln,level_scale=factor,
                   level_extra=ln*factor,level_net=_norm(torch._foreach_sub(q,old)))
    return h,p[:,0]-p[:,1],y[:,0]-y[:,1],gd,q,old

