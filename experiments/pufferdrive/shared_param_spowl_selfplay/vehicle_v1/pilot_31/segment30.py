"""One J for simulator secants, physical/full partials and the Actor's segment gradients."""
from net30 import torch,state_from_obs,F,kinematics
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
                mu=torch.where(mask,mu,other)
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
def partials(pi,dyn,x,first):
    ans={}
    for mode in ('P','F'):
        loss,h,e,acts,tape=roll(pi,dyn,x,None,mode,first=first,independent=True)
        ans[mode]=derivative(loss,acts[0])
        if mode=='P':check=loss.detach()
        else:torch.testing.assert_close(check,loss.detach(),rtol=0,atol=0)
    return ans,check,e.detach()

def segment(pi,dyn,rows,device,proof=False):
    x=torch.as_tensor(np.stack([r['x'] for r in rows]),device=device)
    q=x.new_tensor([r['q'] for r in rows])
    mask=torch.as_tensor(np.stack([r['mask'] for r in rows]),device=device).bool()
    modes=['P']
    if proof or any(r['q'] for r in rows):modes.append('F')
    if proof:modes.append('cut')
    losses={};cross={}
    for mode in modes:
        v,h,e,acts,_=roll(pi,dyn,x,mask,mode)
        losses[mode]=v
        cross[mode]=derivative(h[:,2],acts[0])
        if mode=='P':
            errs=e.detach();hs=h.detach();a0=acts[0].detach()
        else:torch.testing.assert_close(errs,e.detach(),rtol=0,atol=0)
    def mix(d):return torch.lerp(d['P'],d['F'],q.reshape([-1]+[1]*(d['P'].ndim-1))) if 'F' in d else d['P']
    losses['seg']=mix(losses)
    cross['seg']=mix(cross)
    if proof:
        assert torch.count_nonzero(cross['cut'])==0
        # Scattered three point terms on exactly the same real rows, only a counterfactual.
        with torch.no_grad():
            v=x[:,:3].reshape(-1,x.shape[-1])
            z=torch.cat((state_from_obs(v),pi.e(v)),-1)
        mu=pi.head(z).chunk(2,-1)[0].view(-1,3,2)
        y=x.new_tensor(np.stack([r['a'] for r in rows]))
        ell=torch.logaddexp(mu,-mu)-mu*y
        losses['scatter']=(ell*mask[:,None]).sum((1,2))/(3*mask.sum(-1))
    raw=torch.cat([errs.flatten(1),hs,a0]+[v for v in cross.values()],-1).cpu().tolist()
    info=[]
    for row,arr in zip(rows,raw):
        stats={m:arr[14+2*i:16+2*i] for i,m in enumerate(cross)}
        info.append(dict(**row['info'],q=row['q'],mask=row['mask'].tolist(),e=arr[:9],h=arr[9:12],
                 a0=arr[12:14],cross=stats))
    return losses,(cross['seg']*mask).norm(),info,x[:,0]
