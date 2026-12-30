"""Pilot35 reference tensor operations; no training entry point. FP32. Axis order longitudinal, steering.
Pair dimension -2 holds nominal and disturbed observations at matched times, not two different cars.
Batch rows sampled evenly by map/role; all labels detached. Use the real policy for every trial.
"""
import math,torch
from torch.nn import functional as F

def masked(x,valid):
    w=valid.detach().to(x).expand_as(x)
    return torch.where(w>0,x*w,0.).sum()/w.sum().clamp_min(1.)

def point(mu,label,mask):
    y=label.detach().clamp(-1.,1.)
    return masked(torch.logaddexp(mu,-mu)-mu*y,mask)

def secant(mu,teacher,valid):
    """Action-difference correction without multiplying a second tanh derivative.
    Valid shape [B,2] for axes, mu/teacher [B,2,2]. Use only clean pairs.
    """
    a=mu.detach().tanh()
    mid=a.mean(-2)
    d=(teacher[:,1]-teacher[:,0]).detach().clamp(-2.,2.)
    # Euclidean projection of both controls onto b1-b0=d with -1 <= b0,b1 <= 1.
    cap=1.-d.abs()*.5
    mid=mid.clamp(-cap,cap)
    b=torch.stack((mid-.5*d,mid+.5*d),-2)
    return point(mu,b,valid[:,None,:])

def wm_response(pred_mu,real_mu,valid):
    """Use [B,2,2] per delay. Backprop through the frozen policy into F only.
    Targets are current policy outputs on actual successor states, not teacher labels.
    """
    y=real_mu.detach().tanh()
    return .5*point(pred_mu,y,valid[:,None,:])+.5*secant(pred_mu,y,valid)

def mix_group(g0,aux,ratios,state,beta=.99):
    """Reference version, no optimizer step. Per-source squared norms, excluding empty labels.
    A zero base gradient cannot be amplified into a new main direction.
    """
    def norm(gs):return torch.stack([g.detach().float().square().sum() for g in gs]).sum().sqrt()
    def update(key,g):
        a=norm(g)
        prev=state.get(key,torch.zeros_like(a))
        state[key]=torch.where(a>0,torch.where(prev>0,prev*beta+(1-beta)*a.square(),a.square()),prev)
        return a,state[key].sqrt()
    z,r=update('base',g0)
    total=list(g0)
    for name,gs in aux.items():
        if gs is None:continue
        mag,s=update(name,gs)
        w=ratios[name]*torch.minimum(r/(s+1e-8),2*z/(mag+1e-8))
        total=[a+w*b for a,b in zip(total,gs,strict=True)]
    return total

def age_bucket(packet,saved):
    age=(packet-saved)//1000
    if age<0 or (packet-saved)%1000:raise ValueError('bad source time')
    return 0 if age==0 else (1 if age<10 else (2 if age<50 else 3))

def separate_by_age(packet,items,quota=4):
    """Input is shuffled/interference-ranked per group. Preserve hole counts. One map per draw.
    Tuple = (saved_packet, map_id, ...). Never silently replenish from a younger bin.
    """
    bins=[[] for _ in range(4)];seen=set()
    for row in sorted(items,key=lambda a:age_bucket(packet,a[0]),reverse=True):
        key=age_bucket(packet,row[0]);m=row[1]
        if m in seen or len(bins[key])>=quota:continue
        bins[key].append(row);seen.add(m)
    return bins,[quota-len(b) for b in bins]

def descriptor(u):
    a=u.tanh()
    return torch.cat((a[...,0,:],a[...,1,:],a[...,1,:]-a[...,0,:]),-1)

def guard_score(test,current,target,mask,old):
    """[trials,B,2,2] or [B,2,2] logits. target [B,6] action/response descriptors.
    mask [B,6] excludes padding and absent twins. old [B] is true only for verified old behavior.
    A bounded deterioration allowance is relative to CURRENT not zero. Protect older rows separately.
    """
    scale=current.new_tensor([.12,.06,.12,.06,.16,.08])
    band=current.new_tensor([.15,.06,.15,.06,.18,.08])
    u0=descriptor(current);u=descriptor(test)
    def tail(e,m):
        v=torch.where(m,e,0.).amax(-1)
        # average of the largest 10% of valid rows (minimum one)
        n=(m.any(-1).sum()+9)//10
        k=max(1,math.ceil(m.shape[-2]/10))
        vals=v.topk(k,dim=-1).values
        return (vals*(torch.arange(k,device=vals.device)<n)).sum(-1)/n.clamp_min(1)
    step=tail((u-u0).abs()/scale,mask)
    # Movement by .02 action units and directional changes have different meanings.
    e0=((u0-target).abs()-band).clamp_min(0)
    hurt=tail(((u-target).abs()-band-e0).clamp_min(0)/(.4*scale),mask&old[:,None])
    # Coordinate-wise logit movement caps only deepening saturation, never blocks moving back from saturation.
    deep=((test.abs()-current.abs().clamp_min(4.)).clamp_min(0)/.5).flatten(-2)
    excess=tail(deep,mask[...,:4])
    return torch.maximum(torch.maximum(step,hurt),excess)

@torch.no_grad()
def select(forward,target,mask,old):
    """forward(e,h) is a pure functional call at E0+e*dE, H0+h*dH. Only chosen factors are committed.
    No second optimizer step. Actual forward verifies bilinear screen and backtracks on a mismatch.
    """
    u=forward(0.,0.)
    def score(trial):
        if not torch.isfinite(trial).all():raise FloatingPointError('nonfinite trial')
        return guard_score(trial,u,target,mask,old)
    joint=forward(1.,1.);full=float(score(joint))
    if full<=1.:return (1.,1.,full,full)
    e=forward(1.,0.);h=forward(0.,1.)
    grid=u.new_tensor([1.,.75,.5,.25,.125,.0625,0.])
    p=torch.cartesian_prod(grid,grid)
    x,y=p.T[...,None,None,None]
    pred=u+x*(e-u)+y*(h-u)+x*y*(joint-e-h+u)
    safe=score(pred)<=1.
    # Prefer a larger aggregate step. At equal sum prefer balanced fractions, then H.
    rank=p.sum(1)+.01*p.min(1).values+.0001*p[:,1]
    i=int(torch.where(safe,rank,-1.).argmax())
    a,b=p[i].tolist()
    for _ in range(4):
        final=float(score(forward(a,b)))
        if final<=1.:return a,b,full,final
        a*=.5;b*=.5
    return 0.,0.,full,float(score(u))

