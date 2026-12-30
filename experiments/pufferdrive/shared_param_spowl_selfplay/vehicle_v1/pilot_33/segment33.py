"""One J for simulator secants, physical/full partials and the Actor's segment gradients."""
from net33 import torch,state_from_obs,F,kinematics
from torch.func import functional_call
import numpy as np

def starts(r):
    # One first life, x_T is absent. A goal switch/reset violates classic kinematics.
    if r['T']<=3:return []
    p=state_from_obs(torch.from_numpy(r['x']))
    delta=(kinematics(p[:-1],torch.from_numpy(r['a'][:-1]))-p[1:]).abs()
    ok=(p[:-1,3]>.05)&(delta[:,:2].amax(-1)<.05)&(delta[:,2]<.005)&(delta[:,3]<1e-4)
    return torch.where(ok.unfold(0,3,1).all(-1))[0].tolist()

def errors(pred,ref):
    e=pred[...,:3]-ref[...,:3].detach()
    h=F.huber_loss(e,torch.zeros_like(e),reduction='none',delta=1.).mean(-1)
    return (h[:,0]+2*h[:,1]+3*h[:,2])/6,h,e

def detached(net):
    return {n:p.detach() for n,p in net.named_parameters()}

def roll(pi,dyn,x,mask,mode,first=None,tape=None,independent=False):
    # Same forward for all modes. Live state inputs even for the channel without a label.
    p=state_from_obs(x.detach())
    with torch.no_grad():z=torch.cat((p[:,0],pi.e(x[:,0])),-1)
    head=pi.head;off=detached(head) if mask is not None else None
    fixed=detached(dyn) if any(b.requires_grad for b in dyn.parameters()) else None
    path=[];memory=[];acts=[]
    for j in range(3):
        if j==0 and first is not None:u=first
        else:
            mu=head(z).chunk(2,-1)[0]
            if mask is not None:
                other=functional_call(head,off,(z,)).chunk(2,-1)[0] if j else mu.detach()
                mu=torch.where(mask[:,j],mu,other)
            u=mu.tanh()
        if not j and independent:u=u.detach().requires_grad_(True)
        acts.append(u)
        inputs=torch.cat((z,u),-1)
        new=dyn(inputs) if fixed is None else functional_call(dyn,fixed,(inputs,))
        path.append(new[:,:4])
        memory.append(new[:,4:].detach())
        if mode=='P':z=torch.cat((new[:,:4],memory[-1] if tape is None else tape[j]),-1)
        elif mode=='cut':z=new.detach()
        else:
            assert mode=='F'
            z=new
    J,h,e=errors(torch.stack(path,1),p[:,1:])
    return J,h,e,acts,memory

def derivative(val,a):
    if val.requires_grad:
        g=torch.autograd.grad(val.sum(),a,retain_graph=True,allow_unused=True)[0]
        if g is not None:return g
    return torch.zeros_like(a)
