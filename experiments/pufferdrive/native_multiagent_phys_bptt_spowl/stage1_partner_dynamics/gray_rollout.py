"""Read-only rollout adapter used for native guidance and gradient attribution."""
import torch
from graybox import assemble,history_next


class PartnerRollout:
    def __init__(self,physical,net,partner_history=None,partner_has=None):
        self.phys=physical
        self.params=physical.params
        self.net=net
        self.partner_history=partner_history
        self.partner_has=partner_has
        if net is not None:
            self.state=({n:p.detach() for n,p in net.named_parameters()},
                        {n:b.detach() for n,b in net.named_buffers()})

    def active(self,obs):
        return self.phys.active(obs)

    def costs(self,*args,**kwargs):
        return self.phys.costs(*args,**kwargs)

    def neighbor_outputs(self,obs,history,eff,mover):
        ego,partner,road=self.phys.split(obs)
        return torch.func.functional_call(self.net,self.state,(ego,partner,road,history,eff,mover),strict=True)

    def rollout(self,obs,horizon,*,gamma,actions=None,actor=None,previous=None,history=None,
                neighbor_history=None,neighbor_has=None,trace=None,key="111"):
        if self.net is not None:
            past=self.partner_history if neighbor_history is None else neighbor_history
            eff=self.partner_has if neighbor_has is None else neighbor_has
            past,eff,mover=self.net.initial(obs,past,eff,torch.zeros_like(eff))
        alive=self.phys.active(obs)
        has=torch.zeros_like(alive) if history is None else history
        previous=torch.zeros_like(obs[...,:2]) if previous is None else previous
        reward=torch.zeros_like(obs[...,0])
        risk=torch.zeros_like(reward)
        for k in range(horizon):
            action=actions[k] if actions is not None else actor(obs)
            if self.net is None:
                post,vel,_=self.phys.step(obs,action)
            else:
                body,yaw,speed,*_=self.neighbor_outputs(obs,past,eff,mover)
                post,vel,_=assemble(self.phys,obs,action,body,yaw,speed)
                partners=post[...,8:225].unflatten(-1,(31,7))
                eff=(partners[...,3]>1e-6) if self.net.use_history else torch.zeros_like(eff)
                next_past=history_next(body,yaw,speed,obs[...,8:225].unflatten(-1,(31,7))[...,6])
                next_past=torch.where(eff[...,None],next_past,0.)
            r,c,comfort=self.costs(obs,post,action,previous,has,vel,with_comfort=True)
            if trace is not None:
                trace.append(dict(pre=obs,post=post,action=action,alive=alive,history=has,reward=r,risk=c,comfort=comfort,
                                  partner_history=next_past if self.net is not None else post[...,0:0]))
            reward=reward+gamma**k*torch.where(alive,r,0.)
            risk=risk+gamma**k*torch.where(alive,c,0.)
            alive=(alive&~self.phys.goal(post)).detach()
            if key=="111":
                obs=post
            elif key=="000":
                obs=post.detach()
            else:
                ego,partner,road=post[...,:8],post[...,8:225],post[...,225:]
                obs=torch.cat((ego if key[1]=="1" else ego.detach(),partner if key[2]=="1" else partner.detach(),
                               road if key[1]=="1" else road.detach()),dim=-1)
            if self.net is not None:
                past=next_past if key[2]=="1" else next_past.detach()
            previous=action if key[0]=="1" else action.detach()
            has=torch.ones_like(has)
        return reward/horizon,risk/horizon
