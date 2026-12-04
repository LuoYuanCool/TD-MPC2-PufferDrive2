"""Frozen physical/implicit rollouts and unnormalized Bellman calculations."""
from dataclasses import dataclass
import torch
from setup4 import modules
modules()
from common import math
from spowl_agent import lagrangian
from gray_rollout import PartnerRollout
from graybox import assemble,history_next

METHODS={
    "A":("P0",False,False,("reward","cost")),
    "B":("P1",False,False,("reward","cost")),
    "C-R":("P0",True,False,("reward",)),
    "D-R":("P1",True,False,("reward",)),
    "C-C":("P0",False,True,("cost",)),
    "D-C":("P1",False,True,("cost",)),
    "C-RC":("P0",True,True,("joint",)),
    "D-RC":("P1",True,True,("joint",)),
    "implicit_full":("implicit",True,True,("reward","cost","joint")),
    "B_phys":("P1",False,False,("reward","cost")),
    "Pure Terminal":("P1",True,True,("reward","cost")),
    "GeoRisk + Q_C":("P1",False,True,("cost",)),
    "smooth_reward + Q":("P1",True,False,("reward",)),
    "D-C window mean":("P1",False,True,("cost",))
}


def detached(module):
    params={k:p.detach() for k,p in module.named_parameters()}
    buffers={k:b.detach() for k,b in module.named_buffers()}
    return params,buffers


def frozen(module):
    states=detached(module)
    def call(x):
        return torch.func.functional_call(module,states,(x,),strict=True,tie_weights=True)
    return call


@dataclass
class Path:
    z: torch.Tensor
    action: torch.Tensor
    alive: torch.Tensor
    complete: torch.Tensor
    obs: torch.Tensor
    proxy_r: torch.Tensor
    proxy_c: torch.Tensor


class FrozenBellman:
    def __init__(self,agent,net):
        self.agent=agent
        self.model=agent.model
        self.pi=self.model._pi
        self.pi_detached=frozen(self.pi)
        self.encode=frozen(self.model._encoder["state"])
        self.predict=frozen(self.model._dynamics)
        self.reward=frozen(self.model._reward)
        self.termination=frozen(self.model._termination)
        self.partner=PartnerRollout(agent.physical,net)
        self.phys=agent.physical
        self.gr=agent.discount
        self.gc=agent.cost_discount
        self.dc=self.model.cost_limit.detach()
        self.lam=self.model.lagrange_multiplier.detach()
        self.mu=self.model.penalty_multiplier.detach()

    def actor(self,z,learnable=False,override=None):
        if override is not None:
            raw=torch.func.functional_call(self.pi,override,(z,),strict=True)
        else:
            raw=self.pi(z) if learnable else self.pi_detached(z)
        return raw[...,0:2].tanh()

    def heads(self,z,a,*,fixed_pairs=None):
        rlog=self.model.Q(z,a,None,return_type="all",detach=True)
        rd=math.two_hot_inv(rlog,self.agent.cfg).squeeze(-1)
        if fixed_pairs is None:
            q=rd.mean(0)
        else:
            assert z.ndim==2 and len(z)==len(fixed_pairs)
            q=rd.T.gather(1,fixed_pairs).mean(-1)
        c=self.agent.cost_values(z,a,detach=True).squeeze(-1)
        return q,c

    def immediate(self,z,a):
        r=math.two_hot_inv(self.reward(torch.cat((z,a),-1)),self.agent.cfg).squeeze(-1)
        c=self.agent.cost_values(z,a,"cost_heads",detach=True).squeeze(-1)
        return r,c

    def roll(self,kind,x,h,*,hist=None,has=None,prior=None,ego_has=None,remaining=None,actions=None,
             actor_parameters=False,override=None,key="111",proxy=False):
        model=self.partner
        phi=lambda z:self.actor(z,learnable=actor_parameters,override=override)
        alive=self.phys.active(x)
        masks=[alive]
        observations=[x]
        if remaining is None:
            remaining=torch.full_like(alive,h,dtype=torch.int64)
        active=alive
        if kind=="P1":
            hist,eff,mover=model.net.initial(x,hist,has,torch.zeros_like(has))
        elif kind=="implicit":
            z=self.encode(x)
        pv=torch.zeros_like(x[...,:2]) if prior is None else prior
        ph=torch.zeros_like(alive) if ego_has is None else ego_has
        reward,cost=[],[]
        la,act=[],[]
        for i in range(h):
            if kind!="implicit":
                z=self.encode(x)
            a=actions[:,i] if actions is not None else phi(z)
            la.append(z)
            act.append(a)
            if kind=="implicit":
                z=self.predict(torch.cat((z,a),-1))
                ended=self.termination(z).squeeze(-1).detach()>0
                r=c=torch.zeros_like(a[...,0])
            else:
                if kind=="P0":
                    p,v,_=self.phys.step(x,a)
                else:
                    body,yaw,speed,*_=model.neighbor_outputs(x,hist,eff,mover)
                    p,v,_=assemble(self.phys,x,a,body,yaw,speed)
                    source=x[...,8:225].unflatten(-1,(31,7))
                    eff=p[...,8:225].unflatten(-1,(31,7))[...,3]>1e-6
                    hist=history_next(body,yaw,speed,source[...,6])
                    hist=torch.where(eff.unsqueeze(-1),hist,0.)
                    if key[2]=="0":
                        hist=hist.detach()
                ended=self.phys.goal(p)
                if proxy:
                    r,c=self.phys.costs(x,p,a,pv,ph,v)
                else:
                    r=c=torch.zeros_like(a[...,0])
                if key=="111":
                    x=p
                elif key=="000":
                    x=p.detach()
                else:
                    ego,neighbors,road=p[...,:8],p[...,8:225],p[...,225:]
                    x=torch.cat((ego if key[1]=="1" else ego.detach(),
                                 neighbors if key[2]=="1" else neighbors.detach(),
                                 road if key[1]=="1" else road.detach()),dim=-1)
                observations.append(p)
                pv=a if key[0]=="1" else a.detach()
                ph=torch.ones_like(ph)
            reward.append(r)
            cost.append(c)
            # Bellman continues across horizon truncation. Execution/budget use
            # remaining length in a separate mask below.
            alive=alive&~ended
            masks.append(alive)
        if kind!="implicit":
            z=self.encode(x)
        la.append(z)
        act.append(phi(z))
        # Require H actual transitions and start-of-last-step active. Ending
        # exactly on the last transition retains the terminal state in the window.
        complete=active&masks[h-1]&(remaining>=h)
        return Path(torch.stack(la,1),torch.stack(act,1),torch.stack(masks,1),complete,
                    torch.stack(observations,1),torch.stack(reward,1),torch.stack(cost,1))

    def bellman(self,path,*,pair=None):
        R,C=self.immediate(path.z[:,:-1],path.action[:,:-1])
        q,qc=self.heads(path.z[:,-1],path.action[:,-1],fixed_pairs=pair)
        mask=path.alive
        q=q*mask[:,-1]
        qc=qc*mask[:,-1]
        R=R*mask[:,:-1]
        C=C*mask[:,:-1]
        h=R.shape[1]
        powers=torch.arange(h,device=R.device,dtype=R.dtype)
        rd=self.gr**powers
        cd=self.gc**powers
        # Each per-step cost contributes discounted units for all start
        # positions j<=k; the terminal contribution appears for j=0..H.
        bar_prefix=(C*cd.cumsum(0)).sum(1)/(h+1)
        bar_terminal=qc*(torch.cat((cd,cd[-1:]*self.gc)).sum()/(h+1))
        return dict(r=(R*rd).sum(1),c=(C*cd).sum(1),tr=q*self.gr**h,tc=qc*self.gc**h,
                    bar0=bar_prefix,barT=bar_terminal,mask=mask,complete=path.complete,
                    phys_r=(path.proxy_r*mask[:,:-1]*rd).sum(1)/h,
                    phys_c=(path.proxy_c*mask[:,:-1]*rd).sum(1)/h)

    def budget(self,values,terminal):
        costs=values["bar0"]+values["barT"] if terminal else values["bar0"]
        valid=values["complete"]
        total=valid.sum()
        mean=(costs*valid).sum()/total.clamp_min(1)
        g=mean-self.dc
        out,_,_=lagrangian(g,self.lam,self.mu,self.agent.safe["lagrange_max"],self.agent.safe["penalty_rate"])
        return out*(total>0),costs,valid,(self.lam+self.mu*g>0)&(total>0)

    def returns(self,values,name,channel,*,scaled=False):
        _,rterm,cterm,_=METHODS[name]
        r=values["r"]+rterm*values["tr"]
        c=values["c"]+cterm*values["tc"]
        if name=="Pure Terminal":
            r,c=values["tr"],values["tc"]
        elif name=="GeoRisk + Q_C":
            c=self.phys.params.w_geo*values["phys_c"]+values["tc"]
        elif name=="smooth_reward + Q":
            r=values["phys_r"]+values["tr"]
        elif name=="B_phys":
            r,c=values["phys_r"],values["phys_c"]
        elif name=="D-C window mean":
            c=values["bar0"]+values["barT"]
        if channel=="reward":
            return r
        if channel=="cost":
            return -c
        psi,*_=self.budget(values,cterm)
        if scaled:
            r=self.agent.scale(r,update=False)
        return r.mean()-psi


class FD64Bellman(FrozenBellman):
    """Precision-promoted read-only mirror for finite differences.

    We only mirror tensors in the differentiable calculation. The original
    model, parameter aliasing, optimizer and saved state are never rebound.
    """
    def __init__(self,base):
        from copy import deepcopy
        self.__dict__.update(base.__dict__)
        self.pi=deepcopy(base.pi).double().eval()
        self.encode=frozen(deepcopy(self.model._encoder["state"]).double().eval())
        self.predict=frozen(deepcopy(self.model._dynamics).double().eval())
        self.reward=frozen(deepcopy(self.model._reward).double().eval())
        self.termination=frozen(deepcopy(self.model._termination).double().eval())
        self.pi_detached=frozen(self.pi)
        self.partner=PartnerRollout(base.phys,deepcopy(base.partner.net).double().eval())
        self._ensembles={}
        for name,which in (("q",self.model._detach_Qs),("cost_values",self.model.cost_values),("cost_heads",self.model.cost_heads)):
            ps=which.params.data.apply(lambda p:p.double())
            self._ensembles[name]=(which,ps)

    def decoded(self,name,z,a):
        module,ps=self._ensembles[name]
        x=torch.cat((z,a),-1)
        o=torch.vmap(module._call,(0,None),randomness="error")(ps,x)
        return math.two_hot_inv(o,self.agent.cfg).squeeze(-1)

    def heads(self,z,a,*,fixed_pairs=None):
        assert fixed_pairs is None
        return self.decoded("q",z,a).mean(0),self.decoded("cost_values",z,a).mean(0)

    def immediate(self,z,a):
        r=math.two_hot_inv(self.reward(torch.cat((z,a),-1)),self.agent.cfg).squeeze(-1)
        return r,self.decoded("cost_heads",z,a).mean(0)
