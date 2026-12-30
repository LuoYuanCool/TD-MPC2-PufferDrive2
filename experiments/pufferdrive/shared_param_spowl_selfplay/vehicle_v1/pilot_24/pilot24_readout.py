"""Pilot24 actor readout reference. CPU test only. No checkpoint writes or training loop.

base_raw is the unmodified four-column _pi output. z has 544 dimensions.
Inject d into the deterministic and sampled actions, including imagination.
The actor's raw normal distribution, old squash correction, and RNG stay outside.
"""
import torch
from torch import nn
import torch.nn.functional as F

def transport(base, d):
    return (1.0 - d.abs()) * base + d

def log_density(logp_after_original_squash, d):
    return logp_after_original_squash - torch.log1p(-d.abs()).sum(-1, keepdim=True)

class Pilot24Plan(nn.Module):
    def __init__(self, nz=544, k=12, rho=.98):
        super().__init__()
        assert 0 < rho < 1
        self.rho = rho
        self.k = k
        self.p = nn.ModuleList([nn.Sequential(nn.Linear(nz,128), nn.LayerNorm(128),
                   nn.Mish(), nn.Linear(128,k)) for _ in range(2)])
        self.g = nn.ModuleList([nn.Linear(nz,2*k) for _ in range(2)])
        self.read = nn.ModuleList([nn.Linear(2*k,1,bias=False) for _ in range(2)])
        for r in self.read:
            nn.init.zeros_(r.weight)

    def forward(self, z, isolate_aux=False):
        raw = torch.stack([net(z) for net in self.p], dim=-1)
        plan = raw.tanh()
        out = []
        for j in range(2):
            # Stop cross-axis gradients ONLY for the additional supervised path.
            other = plan[...,1-j]
            if isolate_aux:
                other = other.detach()
            x = torch.cat((plan[...,j],other),-1)
            out.append(self.read[j](x * self.g[j](z).sigmoid()))
        u = torch.cat(out,-1)
        d = self.rho * u * torch.rsqrt(1.0+u.square())
        return d,plan,raw

    def supervised(self,z,base_raw,target_0,target_next,mask):
        # Call on real observations. target_next at t+1 through t+k, normalized actions.
        # mask True only for valid future frames on the same selected branch.
        # Each row must already have a valid current action. Use finite zeroes for padding.
        d,p,r = self.forward(z.detach(),isolate_aux=True)
        a = transport(base_raw.detach()[...,:2].tanh(),d)
        now = F.smooth_l1_loss(a,target_0,beta=.05,reduction='none')
        lng = F.binary_cross_entropy_with_logits(2*r[...,0],(target_next[...,0]+1)/2,reduction='none')
        steer = F.smooth_l1_loss(p[...,1],target_next[...,1],beta=.05,reduction='none')
        step = torch.arange(self.k,device=z.device)
        weight = torch.where(step<3,1.,torch.where(step<6,.5,.25))
        w = mask.float()*weight
        future = (w[...,None]*torch.stack((lng,steer),-1)).sum(-2)/w.sum(-1,keepdim=True).clamp_min(1.e-6)
        return now,future,a
