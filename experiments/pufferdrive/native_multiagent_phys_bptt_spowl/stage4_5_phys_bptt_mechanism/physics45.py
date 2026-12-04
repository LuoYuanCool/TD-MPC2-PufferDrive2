"""Apply the frozen Stage 1 three-step physical rollout and expose its read-only derivatives."""
from copy import deepcopy
import numpy as np
import torch
from protocol import COHORT, METHODS, W, S4
from setup4 import agent_and_partner, modules
modules()
from gray_rollout import PartnerRollout
from graybox import assemble
from native4_helpers import anchor_input, anchors_by_offset, file_at

def observations(rows):
    chunks=[]
    order=[]
    for off,items in anchors_by_offset(rows).items():
        with np.load(file_at(off)) as archive:
            chunks.append(anchor_input(archive,items,3))
        order.extend(r["state_id"] for r in items)
    ix=np.argsort(order)
    return {k:np.concatenate([b[k] for b in chunks])[ix] for k in chunks[0]}

def tensors(b,dtype=torch.float32):
    return {k:torch.as_tensor(v,device="cuda",dtype=dtype if v.dtype.kind=="f" else None) for k,v in b.items()}

def pick(b,idx):
    return {k:v[idx] for k,v in b.items()}

class Recipe:
    def __init__(self, agent, net, mirror=False):
        self.enc=agent.model._encoder["state"]
        self.pi=agent.model._pi
        self.phys=agent.physical
        self.net=net
        if mirror:
            self.enc,self.pi,self.phys,self.net=[deepcopy(m).double() for m in (self.enc,self.pi,self.phys,self.net)]
        self.enc.requires_grad_(False)
        self.net.requires_grad_(False)
        self.model=(PartnerRollout(self.phys,None),PartnerRollout(self.phys,self.net))
        assert self.phys.params.w_geo==W

    def actor(self,obs,params=None):
        z=self.enc(obs)
        out=self.pi(z) if params is None else torch.func.functional_call(self.pi,params,(z,),strict=True)
        return out.chunk(2,dim=-1)[0].tanh()

    def returns(self,b,method,actions=None,params=None,trace=None,local_reference=None):
        wm=self.model[int(method.startswith("B_"))]
        cut=method.endswith("_detached")
        if local_reference is None:
            r,c=wm.rollout(b["x"],3,gamma=.95,actions=actions,actor=lambda x:self.actor(x,params),
                           previous=b.get("prior"),history=b.get("ego_has"),neighbor_history=b["hist"],neighbor_has=b["has"],
                           trace=trace,key="000" if cut else "111")
        else:
            # A stop-gradient has an identity forward map but zero map derivative.
            # Its finite-difference surrogate holds all incoming boundary values at
            # their nominal values, while recomputing the complete within-step map.
            assert cut
            obs=b["x"]
            old=b.get("prior",torch.zeros_like(obs[:,:2]))
            history=b.get("ego_has",torch.zeros_like(obs[:,0],dtype=torch.bool))
            if wm.net is not None:
                past,eff,mover=wm.net.initial(obs,b["hist"],b["has"],torch.zeros_like(b["has"]))
            r=c=0.
            for k,s in enumerate(local_reference):
                pre=s["pre"].detach()
                act=actions[k] if actions is not None else self.actor(pre,params)
                if wm.net is None:
                    post,v,_=self.phys.step(pre,act)
                else:
                    body,yaw,speed,*_=wm.neighbor_outputs(pre,past,eff,mover)
                    post,v,_=assemble(self.phys,pre,act,body,yaw,speed)
                    eff=s["post"].detach()[:,8:225].unflatten(-1,(31,7))[...,3]>1e-6
                    past=s["partner_history"].detach()
                rr,cc=self.phys.costs(pre,post,act,old,history,v)
                r=r+.95**k*torch.where(s["alive"],rr,0)/3
                c=c+.95**k*torch.where(s["alive"],cc,0)/3
                old=s["action"].detach()
                history=torch.ones_like(history)
        return dict(GeoRisk=c,smooth_reward=-r,joint_phys=-r+W*c)

def vector(parts):
    return torch.cat([v.reshape(-1) for v in parts])

def cosine(a,b):
    d=a.norm()*b.norm()
    return float(a@b/d) if float(d)>1e-24 else None

def numerical(values):
    a=np.asarray([v for v in values if v is not None],dtype=float)
    if len(a): assert np.isfinite(a).all()
    return dict(n=len(a),mean=float(a.mean()) if len(a) else None,**{n:(float(np.percentile(a,q)) if len(a) else None)
                for n,q in (("p5",5),("p50",50),("p95",95),("p99",99),("max",100))})

