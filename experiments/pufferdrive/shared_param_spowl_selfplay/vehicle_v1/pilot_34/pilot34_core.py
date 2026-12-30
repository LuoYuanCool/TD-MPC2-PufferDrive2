"""Research operators for the proposed Pilot34. Pure tensors, no files, environment, trainer or checkpoints.
Shape convention: states [...,d], action logits [...,2], packed dual rows [r,d,2].
"""
import math
import torch
from torch.nn import functional as F

def context(p, tau):
    # p=(goal_x_body,goal_y_body,signed_speed,length), tau shape [...,1] is remaining/90.
    xy=p[...,:2]
    d=torch.linalg.vector_norm(xy,dim=-1,keepdim=True)
    sec=(tau*9.).clamp_min(.5)
    c=((d-2.).clamp_min(0.)/(10.*sec)).clamp_max(1.)
    aim=xy[...,:1]/d.clamp_min(.1)
    vr=p[...,2:3]*aim
    gap=(((d-2.).clamp_min(0.)/sec-vr)/15.).tanh()
    return torch.cat([c,c*aim,gap,aim],-1)

def basis(hidden,p,tau):
    # Same basis in real and imagined policy. The real-valued state context is differentiable.
    unit=F.normalize(hidden,dim=-1,eps=1.e-5)
    c=context(p,tau)
    return torch.cat((unit,.5*c,torch.ones_like(c[...,:1])),-1)

def readout(mu,hidden,p,tau,K):
    # K is a buffer updated by block coordinate descent, never by Adam.
    return mu + basis(hidden,p,tau) @ K

def outcomes(y):
    # All cars at reset. 0 goal, 1 contact, 2 offroad, 3 timeout. Use -1 ONLY for padding.
    valid=y>=0
    s=(y==0).float()
    i=((y==1)|(y==2)).float()
    return s,i,valid
def target_counts(y,role):
    # A pair of outcomes per intervention group. Never inflate count by accounting for each teacher twice.
    s,i,valid=outcomes(y)
    active=role & valid
    peers=(~role) & valid
    return torch.stack(((s*active).sum(-1),(s*peers).sum(-1),i.sum(-1)),-1)

def supervision(pred_hi,pred_lo,y_hi,y_lo,role):
    # Two predictions are conditioned only on the common initial state and each planned action rule.
    # Estimate DIFFERENCES in numbers of successes and incidents. Zero-difference rows are meaningful.
    a=target_counts(y_hi,role)-target_counts(y_lo,role)
    d=pred_hi-pred_lo
    err=F.smooth_l1_loss(d,a,beta=1.,reduction='none').mean(-1)
    # Role credits need not agree with joint net credit.
    z=a[...,0]+a[...,1]; pred=d[...,0]+d[...,1]
    rate=(z!=0).float()
    rank=F.softplus(-z.sign()*pred/.5)
    return err.mean()+.5*(rate*rank).sum()/rate.sum().clamp_min(1.)

def balanced_rows(Q,b,weight):
    # Scale a whole family once. Q [rows,features,2], b [rows]. Do not normalize individual differences.
    s=math.sqrt(weight/max(1,len(b)))
    return Q*s,b*s

def band_delta(mu,teacher,width,fraction=.25,max_move=.12):
    # Seek the nearest edge of a tolerated interval in bounded action space.
    a=mu.tanh()
    target=torch.maximum(teacher-width,torch.minimum(teacher+width,a))
    need=(a-teacher).abs()>width
    v=target.clamp(-.995,.995).atanh()-mu
    return torch.where(need,(fraction*v).clamp(-max_move,max_move),0.)

def point_rows(X,mu,target,width,valid,weight,fraction=.25):
    # X [n,d], valid [n,2] bool. In-band anchors with zero rhs resist unwanted cross-talk.
    i,j=valid.nonzero(as_tuple=True)
    axis=F.one_hot(j,2).to(X)
    q=X[i,:,None]*axis[:,None,:]
    b=band_delta(mu,target,width,fraction)[i,j]
    return balanced_rows(q,b,weight)

def response_rows(Xp,Xm,up,um,ap,am,valid,weight):
    # Contrast in pre-tanh logits with clipped targets. Apply to validated paired feedback states only.
    i,j=valid.nonzero(as_tuple=True)
    axis=F.one_hot(j,2).to(Xp)
    q=(Xp[i]-Xm[i])[:,:,None]*axis[:,None,:]
    want=ap.clamp(-.995,.995).atanh()-am.clamp(-.995,.995).atanh()
    err=want-(up-um)
    b=(.20*err).clamp(-.12,.12)[i,j]
    return balanced_rows(q,b,weight)

@torch.no_grad()
def dual_step(families,reference,lam=.05,radius=.10):
    # A simultaneous least squares update on both mean columns of one actor.
    Q=torch.cat([t[0].float() for t in families],0)
    b=torch.cat([t[1].float() for t in families],0)
    X=Q.flatten(1)
    if not len(X):return torch.zeros_like(Q[0:1].sum(0)),b
    G=X@X.T+lam*torch.eye(len(X),device=X.device)
    v=(X.T@torch.linalg.solve(G,b)).reshape(Q.shape[1:])
    # Bound probe-set changes in logits only. Never infer a global or rollout guarantee.
    peak=(reference.float()@v).abs().amax()
    v=v*torch.clamp(radius/peak.clamp_min(1.e-9),max=1.)
    return v,b-X@v.flatten()

def proposal(u1,u0):
    # Median convention matches numpy for even sample counts. Return two deltas on K.
    d=torch.quantile((u1[:,0]-u0[:,0]).float(),.5)
    return -(d-d.clamp(-.35,.35))

def choose(success,incident):
    # Rows are [raw, shared-mode correction, time-and-distance correction].
    # Each entry counts ALL cars in the exact same training-only maps.
    delta=success-success[0];di=incident-incident[0]
    eligible=(delta>0)&(delta-di>0)
    choices=eligible.nonzero().flatten().tolist()
    return max(choices,key=lambda i:(int(delta[i]-di[i]),int(delta[i]),-i)) if choices else 0

def test():
    torch.manual_seed(34)
    p=torch.tensor([[51.,4.,4.,5.],[9.,-1.,3.,5.],[22.,2.,2.,5.]],requires_grad=True)
    h=torch.randn(3,512,requires_grad=True);tau=torch.ones(3,1)
    X=basis(h,p,tau)
    K=torch.zeros(X.shape[1],2)
    u=readout(torch.zeros(3,2),h,p,tau,K)
    valid=torch.tensor([[1,0],[1,0],[1,1]],dtype=torch.bool)
    a=torch.tensor([[.8,0.],[-.8,0.],[.0,.0]])
    r=point_rows(X,u,a,.03,valid,1.)
    rr=response_rows(X[:1],X[1:2],u[:1],u[1:2],a[:1],a[1:2],valid[:1],.5)
    step,b=dual_step([r,rr],X)
    z=readout(torch.zeros(3,2),h,p,tau,K+step)
    assert z[0,0]>0 and z[1,0]<0 and (z[:,1]==0).all()
    assert z.abs().max()<=.100001 and (b.abs().sum()<torch.cat((r[1],rr[1])).abs().sum())
    assert all(v.abs().sum()>0 for v in torch.autograd.grad(z[0,0],(p,h)))
    zero=dual_step([point_rows(X,u,a,.03,valid&False,1.)],X)[0]
    assert not zero.any()
    assert abs(proposal(u-1.,u)-.65)<1.e-5
    assert choose(torch.tensor([80,85,86]),torch.tensor([9,8,12]))==1
    assert choose(torch.tensor([80,80,79]),torch.tensor([9,8,2]))==0
    yy=torch.tensor([[0,0,0,-1],[0,0,3,-1]])
    yn=torch.tensor([[3,0,1,-1],[0,1,0,-1]])
    role=torch.tensor([[1,0,0,0],[1,1,0,0]],dtype=torch.bool)
    assert target_counts(yy,role).tolist()==[[1,2,0],[2,0,0]]
    pred=torch.zeros(2,3,requires_grad=True)
    L=supervision(pred,pred.detach(),yy,yn,role)
    g,=torch.autograd.grad(L,pred)
    assert g[0,0]<0 and g[0,1]<0 and g[0,2]>0 and g[1,1]>0
    print('PASS',torch.__version__,'cpu',X.shape,round(float(z.detach().abs().max()),6))
if __name__=='__main__':test()
