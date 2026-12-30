"""Reference tensors only. No file or model writes. PyTorch, float32.
Columns are longitudinal / steering. All actions are normalized to [-1,1].
Inputs contain only unpadded frames, weighted per map in a real learner.
"""
import math
import torch

def band_error(a, target, width=.05):
    return ((a-target.detach()).abs()-width).relu()

def distance_to_band(mu,target,width=.05):
    # Exact inverse image under tanh. A side touching the boundary stays open.
    target=target.detach()
    lo,hi=target-width,target+width
    left=torch.where(lo<=-1,-torch.inf,torch.atanh(lo.clamp(-1,1)))
    right=torch.where(hi>=1,torch.inf,torch.atanh(hi.clamp(-1,1)))
    return (mu-right).relu()-(left-mu).relu()

def pseudo_huber1(x):
    return torch.where(x.abs()<=1,.5*x.square(),x.abs()-.5)

def terms(mu,sd,target,width=.05):
    r=distance_to_band(mu,target,width)
    act=mu.tanh()
    near=(act.detach()*target.detach()>0)&(act.detach().abs()>=.999)&(band_error(act.detach(),target,width)==0)
    edge=(2*sd.detach()+math.atanh(.98)).clamp_min(math.atanh(.999))
    excess=(mu.abs()-edge).relu()
    return pseudo_huber1(r),pseudo_huber1(excess)*near

def limits(candidates,old_baseline,ref,old_ids,noise_candidates=None,noise_baseline=None):
    """candidates [C,N,2]. old_baseline [N,2] with the post-WM encoder and pre-Adam policy.
    old_ids contiguous long 0..M-1, one or more observations per map.
    noise_... are paired action tensors, shapes [C,N,R,2] and [N,R,2].
    """
    worsening=(band_error(candidates,ref)-band_error(old_baseline,ref)).relu().amax(-1)
    n=int(old_ids.max().item())+1
    peak=worsening.new_zeros((len(candidates),n))
    peak.scatter_reduce_(1,old_ids[None,:].expand(len(candidates),-1),worsening,reduce='amax')
    ok=(peak.amax(1)<=.02)&(peak.mean(1)<=.003)
    if noise_candidates is not None:
        v=(noise_candidates-noise_baseline).abs().flatten(1)
        ok=ok & (v.mean(1)<=.01) & (v.amax(1)<=.15)
    return ok,peak

def correction_scales(tensors):
    # Global L2 normalization for one role and one axis, ignoring truly absent directions.
    d=torch.stack([x.float().square().sum() for x in tensors]).sum().sqrt()
    return [x/d.clamp_min(1.e-12) for x in tensors]

def test():
    mu=torch.tensor([[30.,-32.],[30.,-32.],[0.,0.],[.05,-.05]],requires_grad=True)
    y=torch.tensor([[-1.,1.],[1.,-1.],[0.,0.],[.04,-.04]])
    std=torch.ones_like(y,requires_grad=True)
    band,tail=terms(mu,std,y)
    g=torch.autograd.grad(band.sum(),mu,retain_graph=True)[0]
    h=torch.autograd.grad(tail.sum(),mu)[0]
    assert torch.equal(g[0],torch.tensor([1.,-1.])) and (g[1:]==0).all()
    assert (h[0]==0).all() and torch.equal(h[1],torch.tensor([1.,-1.]))
    assert torch.isfinite(band).all() and std.grad is None
    old=torch.zeros(4,2)
    new=old.repeat(4,1,1)
    new[1,:,:]=.045
    new[2,0,1]=.08
    noise=torch.zeros(4,4,2,2)
    noise[3,0,1,1]=.5
    ok,_=limits(new,old,old,torch.tensor([0,0,1,1]),noise,noise[0])
    assert ok.tolist()==[True,True,False,False]
    # A drift due to the encoder is not concealed by a no-op policy.
    shifted=old.clone()
    shifted[0,1]=.35
    assert band_error(shifted,old).max()>.29
    assert limits(shifted[None],shifted,old,torch.tensor([0,0,1,1]))[0][0]
    assert all(torch.isfinite(a).all() for a in correction_scales([torch.zeros(5)]))
    print('PASS: signed band gradients, open ends, tail, no scale gradient, map/noise guard, encoder debt, zero input')

if __name__=='__main__':test()
