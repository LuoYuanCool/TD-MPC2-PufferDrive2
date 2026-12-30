"""Independent, FP32 PyTorch reference functions for Pilot32. No trainer or I/O.
The caller controls replay sampling, tensor masks, target syncing and learning rates.
No gradients through simulator outcomes, archived actions or optimiser state.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


def extra_motion(p, tau):
    """p (...,4) = goal local x,y (m), signed speed (m/s), length. tau (...,1)."""
    gx, gy, speed, _ = p.unbind(-1)
    r = (gx.square()+gy.square()+1e-4).sqrt()
    t = (9*tau.squeeze(-1)).clamp_min(.5)
    need = F.relu(r-2.) / t
    closing = speed*gx / r
    return torch.stack((torch.tanh(need/15.), torch.tanh((closing-need)/10.)), -1)


class GoalPool(nn.Module):
    """Call per object type before max-pooling. Keep old max skip unchanged.
    inputs are [B,N,64], ORIGINAL [B,N,7] before OHE, and [B,8] context.
    """
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(8,32)
        self.k = nn.Linear(64,16,bias=False)
        self.v = nn.Linear(64,16,bias=False)
        self.out = nn.Linear(32,64,bias=False)
    def forward(self,tok,raw,context):
        mask = raw.ne(0).any(-1)[:,None,:]
        q = self.q(context).reshape(-1,2,16)
        score = (q @ self.k(tok).transpose(-2,-1)) / 4.
        att = torch.softmax(score.masked_fill(~mask, -1e4),dim=-1) * mask
        # Exact zero residual for an empty set, incl. the road type-0 one-hot pad.
        delta = self.out((att @ self.v(tok)).flatten(1))
        return tok.max(dim=1).values + .1*delta


def point(mu, target):
    target = target.detach()
    return torch.logaddexp(mu,-mu) - mu*target


def hold(mu, ref, widths, group):
    """mu, ref and half widths [B,2]. Group is nonnegative [B,G] phase membership.
    Omit padding by zero membership. Return scalar, equal per occupied group.
    """
    ref = ref.detach()
    widths = widths.detach()
    a = torch.tanh(mu)
    l, u = (ref-widths).clamp(-1,1), (ref+widths).clamp(-1,1)
    y = a.detach().maximum(l).minimum(u)
    q = (1+y)/2
    kl = (q*F.softplus(-2*mu)+(1-q)*F.softplus(2*mu)
          +torch.xlogy(q,q)+torch.xlogy(1-q,1-q))
    local = torch.where((a<l)|(a>u),kl.clamp_min(0),0.)
    group = group.detach().to(mu)
    count = group.sum(0)
    weights = group.T/count.clamp_min(1)[:,None]
    penalty = (weights @ local).mean(1) + .5*(weights @ (a-ref)).square().mean(1)
    return penalty.sum()/count.gt(0).sum().clamp_min(1)


def score3(pg, pn, alive, tail_logit):
    """Three outputs per root [B,3]. pg=P(goal without incident), pn=P(no event).
    alive is the clock mask AFTER each action, not a true-future event mask.
    """
    w = torch.ones_like(tail_logit.reshape(-1))
    y = torch.zeros_like(w)
    for t in range(3):
        y = y+w*pg[:,t]
        w = w*pn[:,t]*alive[:,t].to(w)
    return y+w*torch.sigmoid(tail_logit.reshape(-1))


def outcome_pair(score, label, mask):
    """[B,2], each row = releases d and d+3 with a common state.
    Only full 3-action pairs. The label concerns the target, NOT transfer to its peers.
    """
    y = label.detach().to(score)
    m = mask.detach().reshape(-1).to(score)
    flip = m*(y[:,1]!=y[:,0]).to(score)
    diff = (score[:,1]-score[:,0]) * (y[:,1]-y[:,0])
    absolute = (m*(score-y).square().mean(1)).sum()/m.sum().clamp_min(1)
    rank = (flip*F.softplus(-4*diff)/4).sum()/flip.sum().clamp_min(1)
    return absolute + .5*rank


def _grad(loss, w, retain=False):
    grad = torch.autograd.grad(loss,w,allow_unused=True,retain_graph=retain)
    return tuple(torch.zeros_like(p) if g is None else g for p,g in zip(w,grad))


def _dot(x,y):
    return torch.stack([(u*v).sum() for u,v in zip(x,y)]).sum()


def _norm(x):
    return _dot(x,x).sqrt()


def correct(blocks, old, before, after, gain, eta=.01, kappa=.8, cap=.5):
    """Reference on real AFTER-Adam parameters. No extra Adam step.
    blocks=(tuple(encoder params),tuple(actor params)), no overlaps.
    old=same structure of detached clones saved BEFORE either Adam.
    before=old hold score, after=differentiable hold at proposed parameters.
    gain=differentiable loss on new successes (or graph-connected zero).
    Call after all other gradients were consumed. FP32 tensors. No .item().
    """
    w = tuple(p for b in blocks for p in b)
    assert len({id(p) for p in w})==len(w) and len(blocks)==len(old)==2
    assert all(len(a)==len(b)>0 for a,b in zip(blocks,old))
    ref = _grad(after,w,retain=True)
    fresh = _grad(gain,w)
    with torch.no_grad():
        eps = 1e-20
        sizes = [_norm(tuple(p-q for p,q in zip(b,z))) for b,z in zip(blocks,old)]
        scale = tuple(s for s,b in zip(sizes,blocks) for p in b)
        g = tuple(s*r for s,r in zip(scale,ref))
        f = tuple(s*r for s,r in zip(scale,fresh))
        fn = _norm(f).clamp_min(eps)
        n = tuple(x/fn for x in f)
        conflict = kappa*_dot(g,n).clamp_max(0.)
        v = tuple(x-conflict*y for x,y in zip(g,n))
        need = (after-(1.-eta)*before).clamp_min(0.)
        slope = _dot(g,v).clamp_min(eps)
        alpha = torch.minimum(need/slope,cap/_norm(v).clamp_min(eps))
        for p,s,u in zip(w,scale,v):
            p.sub_((alpha*s)*u)
        return dict(old=before.detach(),proposed=after.detach(),need=need,
                    relative_bound=alpha*_norm(v),predicted_drop=alpha*_dot(g,v),
                    enc_step=sizes[0],head_step=sizes[1])

