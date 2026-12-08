"""The v2.2 physical Actor objective, with detached functional online critics."""
from dataclasses import dataclass
import torch

from assets import physical_model
from common import math
from graybox import assemble, history_next
from phys_world_model import norm, smooth_abs
from spowl_agent import lagrangian

W_GEO = .05700387805700302
EPS = 1e-12


def frozen(module):
    module.eval()
    params = {k:v.detach().clone() for k,v in module.named_parameters()}
    buffers = {k:v.detach().clone() for k,v in module.named_buffers()}

    def call(*args):
        return torch.func.functional_call(module,(params,buffers),args,strict=True)
    return call


def ensemble(module,cfg):
    module.eval()
    params = module.params.data.apply(lambda x:x.clone())

    def call(z,a):
        x = torch.cat((z,a),-1)
        logits = torch.vmap(module._call,(0,None),randomness='error')(params,x)
        return math.two_hot_inv(logits,cfg).mean(0).squeeze(-1)
    return call


def geometry(phys,post,velocity):
    ego,partner,road = phys.split(post)
    valid,_,_,edge = phys.masks(partner,road)
    hx,hy,radius = phys.vehicle_axes(ego,partner)
    pos = partner[...,:2]*50.
    dv = partner[...,4:6]*partner[...,6,None]*100.-velocity.unsqueeze(-2)
    points = pos.unsqueeze(-2)+dv.unsqueeze(-2)*phys.ttc_times[:,None]
    project = (points.unsqueeze(-2)*torch.stack((hx,hy),-1).unsqueeze(-3)).sum(-1)
    gap = (smooth_abs(project)-radius.unsqueeze(-2)).amax(-1)
    proximity = (-gap/phys.params.sat_temperature_m).sigmoid()
    weight = (1-phys.ttc_times/phys.ddr['ttc_horizon_s']).square()
    ttc = torch.where(valid.unsqueeze(-1),proximity*weight,0.).amax(dim=(-1,-2))
    car = torch.where(valid,proximity[...,0],0.).amax(-1)
    center,tangent,length,box = phys.geom_segments(ego,road,phys.corners)
    off = box.unsqueeze(-3)-center.unsqueeze(-2)
    along = (off*tangent.unsqueeze(-2)).sum(-1).clamp(-length[...,None],length[...,None])
    distance = norm(off-tangent.unsqueeze(-2)*along.unsqueeze(-1)).amin(-1)
    risk = torch.where(edge,((.20-distance)/phys.params.edge_temperature_m).sigmoid(),0.).amax(-1)
    # Signed overlap clearance. Missing neighbors/edges use a 50 m cap.
    clearance = (torch.where(valid,gap[...,0],50.).amin(-1),torch.where(edge,distance-.20,50.).amin(-1))
    return torch.stack((ttc,car,risk),-1),torch.stack(clearance,-1)


@dataclass
class Roll:
    physical_return: torch.Tensor
    geometric_cost: torch.Tensor
    window_cost: torch.Tensor
    q_term: torch.Tensor
    cost_tail: torch.Tensor
    entropy_window: torch.Tensor
    entropy_term: torch.Tensor
    observation: torch.Tensor
    masks: torch.Tensor
    action: torch.Tensor
    means: torch.Tensor
    std: torch.Tensor
    risks: torch.Tensor
    risk_rows: torch.Tensor


class Segmented:
    def __init__(self,agent,net,phys=None,model=None):
        self.model = agent.model if model is None else model
        self.cfg = agent.cfg
        self.phys = physical_model(agent.device) if phys is None else phys
        self.net = net
        self.P1_frozen_params = frozen(net)
        self.P1_initial = net.initial
        self.Encoder_frozen_params = frozen(self.model._encoder['state'])
        self.Q_frozen_params = ensemble(self.model._Qs,self.cfg)
        self.CostHeads_frozen_params = ensemble(self.model.cost_heads,self.cfg)
        self.CostValues_frozen_params = ensemble(self.model.cost_values,self.cfg)
        self.gr,self.gc = agent.discount,agent.cost_discount
        self.lambda_ = self.model.lagrange_multiplier.detach()
        self.mu = self.model.penalty_multiplier.detach()
        self.d_c = self.model.cost_limit.detach()

    def policy(self,z,eps,actor_params=None):
        raw = self.model._pi(z) if actor_params is None else torch.func.functional_call(
            self.model._pi,actor_params,(z,),strict=True)
        mean, std_raw = raw.chunk(2,-1)
        logstd = math.log_std(std_raw,self.model.log_std_min,self.model.log_std_dif)
        std = logstd.exp()
        if eps is None and actor_params is None:
            action,info = self.model.pi(z,None)
            return action,info['scaled_entropy'].squeeze(-1),mean,std
        lp = math.gaussian_logprob(eps,logstd)
        _,a,squashed_lp = math.squash(mean,mean+std*eps,lp)
        entropy = (-squashed_lp*(lp*2/(squashed_lp+1e-8))).squeeze(-1)
        return a,entropy,mean,std

    def physical_step(self,x,a,past,has,mover,p1=True):
        if not p1:
            post,v,_ = self.phys.step(x,a)
            return post,v,past,has
        ego,partner,road = self.phys.split(x)
        body,yaw,speed,*_ = self.P1_frozen_params(ego,partner,road,past,has,mover)
        post,v,_ = assemble(self.phys,x,a,body,yaw,speed)
        mask = (self.phys.split(post)[1][...,3]>1e-6).detach()
        state = history_next(body,yaw,speed,partner[...,6])
        return post,v,torch.where(mask.unsqueeze(-1),state,0.),mask

    def rollout(self,x,hist,has,previous,has_prev,h,*,eps=None,detached=False,
                fixed=None,actor_params=None,p1=True,record_risk=True):
        past,eff,mover = self.P1_initial(x,hist,has,torch.zeros_like(has))
        live = self.phys.active(x)
        xs,actions,means,stds,masks = [x],[],[],[],[live]
        rewards,costs,values,entropies,risks = [],[],[],[],[]
        for t in range(h+1):
            z = self.Encoder_frozen_params(x)
            a,e,mu,std = self.policy(z,None if eps is None else eps[t],actor_params)
            if fixed is not None and t<h:
                a = fixed[t]
            actions.append(a)
            means.append(mu)
            stds.append(std)
            entropies.append(e)
            if t==h:
                break
            post,velocity,next_past,next_eff = self.physical_step(x,a,past,eff,mover,p1)
            reward,geo = self.phys.costs(x,post,a,previous,has_prev,velocity)
            rewards.append(self.gr**t*torch.where(live,reward,0.))
            costs.append(self.gc**t*torch.where(live,geo,0.))
            values.append(self.gc**t*torch.where(live,self.CostHeads_frozen_params(z,a),0.))
            if record_risk:
                r,_ = geometry(self.phys,post,velocity)
                risks.append(torch.where(live[...,None],r,0.))
            live = (live&~self.phys.goal(post)).detach()
            xs.append(post)
            masks.append(live)
            if detached:
                x,past,previous = post.detach(),next_past.detach(),a.detach()
            else:
                x,past,previous = post,next_past,a
            eff,has_prev = next_eff,torch.ones_like(has_prev)
        ent = torch.stack(entropies)
        risk = torch.stack(risks) if risks else z.new_empty(0)
        return Roll(torch.stack(rewards).sum(0),torch.stack(costs).sum(0),torch.stack(values).sum(0),
                    self.gr**h*torch.where(live,self.Q_frozen_params(z,a),0.),
                    self.gc**h*torch.where(live,self.CostValues_frozen_params(z,a),0.),
                    -self.cfg.entropy_coef*ent[:-1].sum(0)/(h+1),
                    -self.cfg.entropy_coef*ent[-1]/(h+1),
                    torch.stack(xs),torch.stack(masks),torch.stack(actions),torch.stack(means),torch.stack(stds),
                    risk,risk.sum(0) if risks else z.new_empty(0))

    def objective(self,path,w,scale,kappa=None):
        g = (path.window_cost+path.cost_tail).mean()-self.d_c
        psi,_,_ = lagrangian(g,self.lambda_,self.mu)
        kappa = (w*(self.lambda_+self.mu*g).clamp_min(0)).detach() if kappa is None else kappa
        reward = -((path.physical_return+w*path.q_term)/scale).mean()
        geo = W_GEO*(path.geometric_cost/scale).mean()
        al = w*psi
        entropy = (path.entropy_window+path.entropy_term).mean()
        window = (-path.physical_return/scale+kappa*path.window_cost+path.entropy_window).mean()+geo
        terminal = (-w*path.q_term/scale+kappa*path.cost_tail+path.entropy_term).mean()
        return dict(total=reward+geo+al+entropy,window=window,terminal=terminal,geo=geo,reward=reward,
                    AL=al,entropy=entropy,kappa=kappa,AL_window=kappa*path.window_cost.mean(),
                    AL_tail=kappa*path.cost_tail.mean())
