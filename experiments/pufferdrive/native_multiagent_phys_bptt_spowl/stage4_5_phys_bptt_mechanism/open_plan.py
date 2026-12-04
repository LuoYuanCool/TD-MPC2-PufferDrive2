"""Prepare target-specific six-dimensional action interventions without native outcome data."""
import numpy as np
import torch
from protocol import CACHE, COHORT, METHODS, RADII, TARGETS, SEED, W, read, save
from physics45 import agent_and_partner, Recipe, observations, tensors, numerical
def pack(base,grad,delta):
    # [methods, scenes, 6]. The raw clip and additionally matched execution
    # are both saved, so geometric projection is distinguishable from matching.
    flat=base.reshape(1,len(base),6).astype(np.float64)
    g=grad.reshape(len(grad),len(base),6).astype(np.float64)
    norm=np.linalg.norm(g,axis=-1)
    unit=g/np.maximum(norm[...,None],1e-30)
    raw=np.stack([flat+delta*unit,flat-delta*unit])
    bounded=np.clip(raw,-1,1)
    displacement=bounded-flat
    projected=np.linalg.norm(displacement,axis=-1)
    nonzero=norm>1e-10
    okay=nonzero&(projected.min(0)>1e-10)
    reach=np.min(np.where(okay[None],projected,np.inf),axis=1)
    reach=np.where(np.isfinite(reach),reach,0.)
    scale=np.where(okay[None],reach[:,None]/np.maximum(projected,1e-30),0.)
    result=(flat+scale[...,None]*displacement).astype(np.float32)
    actual=result.astype(float)-flat
    def geometry(d):
        plus=d[0];center=d[0]-d[1]
        def cos(y):
            n=np.linalg.norm(y,axis=-1)
            return np.where((n>1e-10)&nonzero,(unit*y).sum(-1)/np.maximum(n,1e-30),np.nan)
        return [cos(plus),cos(center),np.linalg.norm(plus,axis=-1)/delta,np.linalg.norm(center,axis=-1)/(2*delta)]
    achieved=np.linalg.norm(actual,axis=-1)
    assert np.max(abs(achieved-okay[None]*reach[:,None]))<1e-6
    fields=("cos_plus","cos_center","norm_plus_over_delta","norm_center_over_2delta")
    diag=dict(executable=okay,zero_gradient=~nonzero,clipped=(raw!=bounded).any(axis=(0,3)),
              clipped_plus=(raw[0]!=bounded[0]).any(-1),clipped_minus=(raw[1]!=bounded[1]).any(-1),
              gradient_norm=norm,actual_plus_l2=achieved[0],actual_minus_l2=achieved[1])
    for prefix,d in (("raw_",displacement),("matched_",actual)):
        diag.update({prefix+k:v for k,v in zip(fields,geometry(d),strict=True)})
    return result.reshape(2,len(grad),len(base),3,2),diag

def main():
    assert read(CACHE/"engineering.json")["status"]=="PASS"
    ag,net,_,_=agent_and_partner()
    ag.model.requires_grad_(False)
    rec=Recipe(ag,net)
    inp=observations(COHORT)
    b=tensors(inp)
    assert rec.phys.active(b["x"]).all()
    a=b["base"].detach().requires_grad_()
    grads={};components={}
    for name in METHODS:
        vals=rec.returns(b,name,a.unbind(1))
        for tar in TARGETS:
            grads[name,tar]=torch.autograd.grad(vals[tar].sum(),a,retain_graph=True)[0].detach().double().flatten(1)
        gR,gC=grads[name,"smooth_reward"],W*grads[name,"GeoRisk"]
        assert torch.allclose(grads[name,"joint_phys"],gR+gC,rtol=2e-4,atol=1e-6)
        norms=gR.norm(dim=1)*gC.norm(dim=1)
        ratio=torch.where(gR.norm(dim=1)>1e-12,gC.norm(dim=1)/gR.norm(dim=1),torch.nan).tolist()
        cos=torch.where(norms>1e-22,(gR*gC).sum(1)/norms,torch.nan).tolist()
        def clean(xs):return [v if np.isfinite(v) else None for v in xs]
        components[name]=dict(ratios=clean(ratio),cosines=clean(cos),ratio=numerical(clean(ratio)),cosine=numerical(clean(cos)))
    names=[*METHODS,*[f"random_{i+1}" for i in range(8)]]
    random=[np.stack([np.random.default_rng(SEED+33013*j+997*3+71*r["state_id"]).standard_normal(6) for r in COHORT]) for j in range(8)]
    for target in TARGETS:
        dirs=np.stack([*(-grads[m,target].cpu().numpy() for m in METHODS),*random])
        for delta in RADII:
            actions,diag=pack(inp["base"],dirs,delta)
            with (CACHE/f"{target}-{delta}.npz").open("wb") as f:
                np.savez(f,action=actions,base=inp["base"],names=names,**diag)
    assert all(p.grad is None for p in (*ag.model.parameters(),*net.parameters()))
    save(CACHE/"open_components.json",components)
    print("Native intervention directions frozen; four methods, three targets, three radii and eight action controls.")
if __name__=="__main__":main()

