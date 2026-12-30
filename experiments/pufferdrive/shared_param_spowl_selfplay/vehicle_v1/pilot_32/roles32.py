"""Pilot32 v2. Pure reference functions, no optimizer and no policy loading.
All outcomes use 0 success, 1 collision, 2 offroad, 3 timeout.
A bundle is one verified simulation from a common root, never an oracle per-car union.
"""
def pick_bundle(base, runs):
    """base and the outcome of each run are dictionaries indexed by vehicle.
    runs: (name, outcomes, switched, actually_changed_frames)
    Require success for active teachers. Only changed controls get direct imitation.
    """
    choices=[]
    for name, y, switched, n in runs:
        if set(y)!=set(base) or any(i not in (0,1,2,3) for i in list(y.values())+list(base.values())):
            raise ValueError('incompatible roster or event')
        donors=set(switched)
        if not donors or not donors.issubset(base) or n<=0:continue
        if any(y[i] for i in donors):continue
        lost=[i for i in base if base[i]==0 and y[i]!=0]
        inc=[i for i in base if base[i] not in (1,2) and y[i] in (1,2)]
        gained=[i for i in base if base[i]!=0 and y[i]==0]
        if not gained or lost or inc:continue
        # Target-level counterfactual tests determine necessity at a later step.
        choices.append(((-len(gained),len(donors),n,name),dict(name=name,teach=sorted(donors),rescued=sorted(gained))))
    return min(choices,key=lambda v:v[0])[1] if choices else None


def group_loss(mu, teacher, frame_weight, tau=.20):
    """[group,role,time,axis] tensors. Same-scene synchronized windows.
    Include only active roles, with explicit weights for valid action coordinates.
    Use a stable excess loss per role, then a smooth maximum per group.
    """
    import torch
    import torch.nn.functional as F
    w=frame_weight.detach().expand_as(mu).float()
    u=torch.where(w>0,mu.float(),0.)
    y=torch.where(w>0,teacher.detach().float().clamp(-1,1),0.)
    p=(1+y)/2
    # Bernoulli KL. Its logit derivative wrt the pre-tanh mu equals tanh(mu)-y.
    residual=(p*F.softplus(-2*u)+(1-p)*F.softplus(2*u)+torch.xlogy(p,p)+torch.xlogy(1-p,1-p)).clamp_min(0.)
    n=w.sum((-2,-1))
    L=(w*residual).sum((-2,-1))/n.clamp_min(1e-8)
    m=n>0
    nr=m.sum(-1)
    Q=tau*(torch.logsumexp((L/tau).masked_fill(~m,-1e4),dim=-1)-nr.clamp_min(1).float().log())
    return torch.where(nr>0,Q,0.).sum()/nr.gt(0).sum().clamp_min(1)

def critical_hold(mu, good, bad, weights, fraction=.5):
    """Aligned [bundle,role,time,2]. Good and bad policies queried on the SAME
    successful observation. Only for independently reproduced successful actions.
    Mask to verified switches. Do not subtract actions evaluated on different states.
    """
    import torch
    valid=weights.detach().expand_as(mu).float()
    good=good.detach().float();bad=bad.detach().float()
    d=good-bad
    sq=(valid*d.square()).sum((-1,-2))
    proj=(valid*d*(mu.float().tanh()-bad)).sum((-1,-2))
    eligible=sq>=.01
    shortfall=torch.relu(fraction-proj/sq.clamp_min(.01)).square()
    worst=torch.where(eligible,shortfall,0.).amax(-1)
    return worst.sum()/eligible.any(-1).sum().clamp_min(1)


def selftest():
    import torch
    b={1:1,2:1,3:0}
    rows=[('target',{1:1,2:0,3:0},[1],7),('other',{1:0,2:0,3:0},[2],6),
          ('joint',{1:0,2:0,3:0},[1,2],8),('harm',{1:0,2:0,3:1},[1],3)]
    assert pick_bundle(b,rows)['teach']==[2]
    assert pick_bundle(b,rows[2:])['teach']==[1,2]
    assert pick_bundle(b,rows[-1:]) is None
    mu=torch.zeros(1,2,3,2,requires_grad=True)
    good=torch.zeros_like(mu);good[:,0,:,0]=1;good[:,1,:,0]=-.4
    w=torch.ones_like(mu)
    loss=group_loss(mu,good,w)
    g=torch.autograd.grad(loss,mu)[0]
    assert torch.isfinite(g).all() and g[0,0,0,0]<0 and g[0,1,0,0]>0
    assert group_loss(mu,good,w*0)==0
    w[:,1]=0
    assert (torch.autograd.grad(group_loss(mu,good,w),mu)[0][:,1]==0).all()
    assert critical_hold(mu,good,good,w)==0
    assert critical_hold(mu,good,0*good,w)>0
    assert critical_hold(good*10,good,0*good,w)==0
    print('PASS: bundle filtering, direct role, joint rescue, blocked peer harm, gradient signs, empty and masked roles, margin')
if __name__=='__main__':selftest()

