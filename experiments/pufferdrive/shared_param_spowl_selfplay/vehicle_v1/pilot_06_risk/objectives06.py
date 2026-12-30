"""Pilot 06: only the single-use task queue changes. Original TD, PID and actor are untouched."""
from unittest.mock import patch

import torch
from C_v9 import cv9_model as v9

# Mean of 1 + sin(|bearing|/2) on the 81,494 outside-goal first-event
# prefixes from the preceding 330K-350K training segment, fixed before training.
ANGLE_MEAN = 1.0768196727167638


def turn_weights(obs, lengths):
    size = torch.as_tensor(lengths, device=obs.device)
    starts = size.cumsum(0) - size
    x, y = obs[starts, :2].unbind(1)
    value = (1 + (0.5 * torch.atan2(y, x).abs()).sin()) / ANGLE_MEAN
    # Native goal coordinates are in units of 200 m. Don't amplify parked cars.
    value = torch.where(x.square() + y.square() < .01**2, 1., value)
    return value.repeat_interleave(size, output_size=len(obs))


def event_nll(logits, labels, steps, remaining, with_time):
    # Shape [members, samples, type, time]. The first action is one step away.
    lower = steps.new_tensor([1,4,11,21])
    masked = logits.masked_fill(remaining[:,None,None] < lower, -torch.inf)
    logq = masked.flatten(-2).log_softmax(-1)
    if with_time:
        target = labels*4 + (steps[:,None] >= lower[1:]).sum(-1)
    else:
        logq = logq.view_as(logits).logsumexp(-1)
        target = labels
    return -logq.gather(-1, target[None,:,None].expand(len(logq),-1,1)).squeeze(-1).mean(0)


def hidden(net, x):
    def member(params):
        with params.to_module(net.module):
            return net.module[1](net.module[0](x))
    return torch.vmap(member)(net.params)


class Objective:
    def __init__(self, run, restored):
        self.run = run
        self.original = v9.outcome_loss
        self.active = False
        self.count = 0
        if run.route == 'G3':
            return
        # Independent initialization leaves the simulation and actor RNG streams intact.
        net = run.ag.model.cost_values
        width = net.module[-1].in_features
        gen = torch.Generator().manual_seed(106)
        w = torch.empty(len(net), width, 8).uniform_(-width**-.5, width**-.5, generator=gen)
        self.w = torch.nn.Parameter(w.to(run.ag.device))
        self.b = torch.nn.Parameter(torch.zeros(len(net),1,8,device=run.ag.device))
        self.opt = torch.optim.Adam([self.w,self.b], lr=3e-4)
        if restored is not None:
            with torch.no_grad():
                self.w.copy_(restored['weight'])
                self.b.copy_(restored['bias'])
            self.opt.load_state_dict(restored['optimizer'])
            self.count = restored['updates']

    def install(self, stack):
        stack.enter_context(patch.object(v9,'outcome_loss',self.loss))

    def loss(self, agent, outcome):
        obs, a, labels, weights = outcome
        meta = self.run.rep.joint
        lengths = meta['lengths']
        if self.run.route == 'G3':
            factor = turn_weights(obs, lengths)
            meta['turn_weight_sum'] = float((weights*factor).sum())
            return self.original(agent,(obs,a,labels,weights*factor))
        task = self.original(agent,outcome)
        if not any(c in (90,91) for c in meta['classes']):
            return task
        # Index only complete, clean prefixes through the first incident.
        k = torch.cat([torch.arange(n,0,-1,device=labels.device) for n in lengths])
        pos = (labels == 90) | (labels == 91)
        x = obs[pos].to(agent.device)
        with torch.no_grad():
            z = agent.model.encode(x,None)
        h = hidden(agent.model.cost_values,torch.cat((z,a[pos].to(agent.device)),1))
        logits = (h.bmm(self.w)+self.b).unflatten(-1,(2,4))
        nll = event_nll(logits,labels[pos].long().to(agent.device)-90,
                        k[pos].to(agent.device),(90*x[:,-2]).round(),self.run.route=='G2')
        extra = (weights[pos].to(agent.device)*nll).sum()
        meta['event_nll'] = float(extra.detach())
        self.active = True
        # Original task MC coefficient also scales this term (0.5 * value_coef).
        return task + extra

    def after_update(self):
        if self.active:
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.count += 1
            self.active = False

    def state(self):
        if self.run.route == 'G3':
            return {}
        return dict(weight=self.w.detach(),bias=self.b.detach(),optimizer=self.opt.state_dict(),
                    updates=self.count)
