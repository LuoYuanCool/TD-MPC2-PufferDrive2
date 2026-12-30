"""Pilot33 research prototype. No simulator, files, optimizers or pretrained weights.
Tensors use the raw mean logits before tanh. All targets are detached.
Last two dimensions are time and the two action axes, except for linear_band.
"""
import torch
import torch.nn.functional as F

def action_kl(mu, target):
    """KL(Ber((1+target)/2) || Ber(sigmoid(2*mu)))."""
    y=target.detach().clamp(-1,1)
    p=(1+y)*.5
    return p*F.softplus(-2*mu)+(1-p)*F.softplus(2*mu)+torch.xlogy(p,p)+torch.xlogy(1-p,1-p)

def point_band(mu, ref, widths):
    """Coordinatewise dead zone. Use zero widths for executed search actions."""
    a=mu.detach().tanh()
    lo=(ref-widths).clamp(-1,1);hi=(ref+widths).clamp(-1,1)
    y=a.minimum(hi).maximum(lo)
    return torch.where((a<lo)|(a>hi),action_kl(mu,y),0.)

def linear_band(mu, w, low, high, iterations=26):
    """One convex slab in ACTION space per row. Caller supplies L1-normalized w.
    mu,w [B,N], low,high [B]. Zero rows with a band containing zero are idle.
    Rows are solved independently. Summing overlapping rows is a soft penalty.
    This does not project a neural network update, or guarantee closed-loop safety.
    """
    with torch.no_grad():
        u=mu.detach()
        w=w.detach()
        value=(u.tanh()*w).sum(-1)
        need=(value<low)|(value>high)
        tgt=value.maximum(low).minimum(high)
        sgn=torch.where(value<low,1.,-1.).unsqueeze(-1)
        v=sgn*w
        # Cap brackets for FP32. The returned error diagnoses near-degenerate cases.
        upper=torch.full_like(value,1.)
        for _ in range(16):
            reached=((u+upper[:,None]*v).tanh()*v).sum(-1)>=sgn[:,0]*tgt
            upper=torch.where(reached|~need,upper,2*upper)
        lower=upper*0
        for _ in range(iterations):
            mid=(lower+upper)*.5
            below=((u+mid[:,None]*v).tanh()*v).sum(-1)<sgn[:,0]*tgt
            lower=torch.where(below,mid,lower)
            upper=torch.where(below,upper,mid)
        y=torch.where(need[:,None],(u+upper[:,None]*v).tanh(),u.tanh())
        err=((y*w).sum(-1)-tgt).abs()
    return torch.where(need,action_kl(mu,y).sum(-1),0.),y,err

def response_band(clean, disturbed, ref_clean, ref_disturbed, valid, tol=.30, min_rms=.02):
    """Executed feedback after release versus nominal controls at the same times.
    clean,disturbed,ref_* [batch,time,2]. valid [batch,time,2] marks valid tested axes.
    Only feed verified successes. External caller must filter prefixes, failed overrides
    and teacher identity. A mixed-axis intervention alone cannot identify a single axis.
    """
    with torch.no_grad():
        mask=valid.to(clean)
        d=(ref_disturbed-ref_clean)*mask
        n=mask.sum((1,2))
        rms=(d.square().sum((1,2))/n.clamp_min(1)).sqrt()
        use=(n>0)&(rms>=min_rms)
        df=d.flatten(1)
        w=df/(2*df.abs().sum(-1,keepdim=True).clamp_min(1e-8))
        w=w*use[:,None]
        target=(w*df).sum(1)
        vec=torch.cat([-w,w],-1)
    logits=torch.cat([clean.flatten(1),disturbed.flatten(1)],1)
    kl,y,err=linear_band(logits,vec,(1.-tol)*target,((1.+tol)*target).clamp(max=1.))
    return kl/(2*n).clamp_min(1),dict(used=use,ref=target,now=(vec*logits.detach().tanh()).sum(-1),error=err)

def cap(aux,main,fraction):
    """Separate cap for each parameter block before native global clipping."""
    def norm(gs):return torch.stack([x.detach().float().norm() for x in gs]).norm()
    q=(fraction*norm(main)/norm(aux).clamp_min(1.e-20)).clamp(max=1.)
    return [a*q for a in aux]

def wm_readout_loss(head, p_nom, z_pred0, z_pred1, z_real0, z_real1, valid):
    """One physical context for both branches, so the learned latent must carry the difference.
    State vectors z exclude the 4-d p sidecar. Freeze head params outside, keep input gradients.
    p_nom [B,4] is a real nominal physical state at horizon 1 or 3. valid [B] marks legal pairs.
    head is the raw actor head, returning concatenated mean and log-std logits.
    """
    def read(z):
        return head(torch.cat([p_nom.detach(),z],-1)).chunk(2,-1)[0].tanh()
    with torch.no_grad():y=read(z_real1)-read(z_real0)
    pred=read(z_pred1)-read(z_pred0)
    loss=F.smooth_l1_loss(pred,y,reduction='none',beta=.1).mean(-1)
    return (loss*valid).sum()/valid.sum().clamp_min(1)
