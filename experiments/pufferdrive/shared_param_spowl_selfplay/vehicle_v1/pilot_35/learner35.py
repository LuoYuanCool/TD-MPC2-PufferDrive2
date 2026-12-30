"""Override only C_v11.objectives for Pilot35. No change to pi or rollout."""
from C_v12.learner import Learner as V12
from C_v11.imagination import (torch,valid_actor_states,task_scores,safety_members,
                               integrate,rollout,masked_mean,fixed_dynamics)
from common import math as tdmath
from C_v11.imagination import sampled_action
import math
import torch
import torch.nn.functional as F

def root31(model, z, tdmath):
    """Use instead of the one root model.pi call, in B and D only."""
    mu,raw = model._pi(z).chunk(2,dim=-1)
    ls=tdmath.log_std(raw,model.log_std_min,model.log_std_dif)
    eps=torch.randn_like(mu)
    u=mu+eps*ls.exp()
    logj=2*(math.log(2.)-u-F.softplus(-2*u))
    ent=-tdmath.gaussian_logprob(eps,ls)+logj.sum(-1,keepdim=True)
    return u.tanh(),dict(mean=mu.tanh(),log_std=ls,mu=mu,u=u,eps=eps,
                         entropy=ent,scaled_entropy=2*ent,action_prob=1.)


def rollout(ag, read, z0, a0, noise, clean, valid, full, reward=True, risk=True):
    z,a = z0,a0
    def steps():
        nonlocal z,a
        for j,eps in enumerate(noise):
            r, event = read(z, a)
            if j==2 and getattr(ag,'trace35',False):ag.last_reward=r
            nxt = ag.model.next(z, a, None)
            z = nxt if full else nxt.detach()
            alive = ag.before_deadline(z)
            # Expired rows carry no weight, including the terminal query.
            z = torch.where(alive, z, 0.)
            a = sampled_action(ag.model, z, eps)
            yield r, event, alive

    def tail():
        # Exactly one sampled pair of Q heads for the reward path. Risk has no dropout.
        drive = ag.model.Q(z,a,None,return_type='avg',detach=True) if reward else 0.
        sg = task_scores(ag,z,a)[0] if reward else 0.
        p = safety_members(ag,z,a,detach=True)[0].mean(0) if risk else 0.
        if getattr(ag,'trace35',False):ag.h3=(a0,sg,drive,p)
        return drive, sg, p
    return integrate(steps(), valid & ag.before_deadline(z0), clean, tail)




class Learner(V12):
    def objectives(self, z, packed, *, both=False, update_scale=True, horizon=3):
        ag=self.agent
        valid=valid_actor_states(packed[...,:1].bool() | packed[...,3:4].bool())
        clean=torch.cat([packed[...,5:6],packed[-1:,:,8:9]],0)
        amplitude=packed[:1,:,6:7]
        z=torch.where(valid,z.detach(),0.)
        a,info=root31(ag.model,z,tdmath)
        with torch.set_grad_enabled(horizon==0):
            drive=ag.model.Q(z,a,None,return_type='avg',detach=True)
            sg,ps,_=task_scores(ag,z,a)
            goal=clean*amplitude*sg
            if update_scale:
                ag.scale.update((drive+goal)[0])
        eps=[torch.randn_like(a) for _ in range(horizon)]
        def path(full, reward=True, risk=True):
            if not horizon:
                p = safety_members(ag,z,a,detach=True)[0].mean(0)
                return integrate((),valid & ag.before_deadline(z),clean,lambda:(drive,sg,p))
            return rollout(ag,self.online.read,z,a,eps,clean,valid,full,reward,risk)
        def losses(d,t,p):
            obj=ag.cfg.entropy_coef*info['scaled_entropy'] + ag.scale(d+amplitude*t)
            return -(masked_mean(obj,valid,(1,2))*self._rho_pi).mean(),masked_mean(p,valid)/self.pid.scale
        fr,fp=self.which
        # Compute the reward path first. If we also need the other graph, reproduce
        # the native Q dropout mask and head draw, advancing the stream only once.
        with fixed_dynamics(ag.model):
            if both:
                with torch.random.fork_rng(devices=[ag.device]):
                    stop=path(False)
                full=path(True)
                pairs={False:losses(*stop),True:losses(*full)}
                selected=pairs[fr][0],pairs[fp][1]
                vals=(full if fr else stop)[:2]+(full if fp else stop)[2:]
            else:
                pairs=None
                d,t,p=path(fr,risk=fp==fr)
                if fp!=fr:
                    p=path(fp,reward=False)[2]
                vals=(d,t,p)
                selected=losses(*vals)
        return selected,pairs,vals,(valid,a,info,drive,goal,ps),((stop,full) if both else None)

