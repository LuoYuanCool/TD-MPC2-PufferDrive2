"""Guarded two-hot targets for the diagnostic and new learner only."""
import subprocess
import sys
from types import SimpleNamespace

import torch

from io05 import PROTOCOL, dump
from common import math


@torch.library.custom_op("fs_p1_spowl::require_finite", mutates_args=())
def require_finite(x: torch.Tensor) -> torch.Tensor:
    # Keeping the assertion behind an opaque op prevents Inductor from deleting it.
    torch._assert_async(torch.isfinite(x).all(), "nonfinite two-hot training target")
    return x.clone()


@require_finite.register_fake
def _(x):
    return torch.empty_like(x)


def two_hot(x, cfg):
    x = require_finite(x)
    if cfg.num_bins == 0:
        return x
    value = math.symlog(x)
    if cfg.num_bins == 1:
        return value
    value = value.clamp(cfg.vmin,cfg.vmax).squeeze(-1)
    position = ((value - cfg.vmin) / cfg.bin_size).clamp(0,cfg.num_bins-1)
    floor = position.floor()
    bin_index = floor.long().clamp(0,cfg.num_bins-1).unsqueeze(1)
    bin_next = ((bin_index + 1) % cfg.num_bins).clamp(0,cfg.num_bins-1)
    fraction = (position - floor).unsqueeze(-1)
    out = x.new_zeros((x.shape[0],cfg.num_bins))
    return out.scatter(1,bin_index,1-fraction).scatter(1,bin_next,fraction)


CFG = SimpleNamespace(vmin=-10., vmax=10., num_bins=101, bin_size=.2)


def fit_target(which, x, logit):
    f = math.two_hot if which.startswith("original") else two_hot
    if which.endswith("compile"):
        f = torch.compile(f,fullgraph=True,dynamic=False,options={"triton.cudagraphs":False})
    target = f(x,CFG)
    loss = -(logit.log_softmax(-1) * target).sum(-1).mean()
    (grad,) = torch.autograd.grad(loss, logit)
    torch.cuda.synchronize()
    return target, grad, loss


def malformed(mode):
    x = torch.zeros((1024,1),device="cuda")
    x[351] = float("nan")
    logits = torch.zeros((1024,101),device="cuda",requires_grad=True)
    fit_target(mode,x,logits)
    raise SystemExit("Uncaught nonfinite input")


def main():
    cfg = CFG
    generator = torch.Generator(device="cuda").manual_seed(1)
    centers = torch.linspace(cfg.vmin,cfg.vmax,cfg.num_bins,device="cuda")
    interior = centers[1:-1]
    low = centers[0]
    high = centers[-1]
    special = torch.cat((centers,torch.stack((torch.nextafter(low,high),torch.nextafter(high,low))),
                         torch.nextafter(interior,torch.full_like(interior,-torch.inf)),
                         torch.nextafter(interior,torch.full_like(interior,torch.inf))))
    random = torch.rand((1024-len(special),),generator=generator,device="cuda")*20-10
    x = math.symexp(torch.cat((special,random))).reshape(-1,1)
    logit = torch.randn((len(x),cfg.num_bins),generator=generator,device="cuda",requires_grad=True)
    ref = fit_target("original-eager",x,logit)
    result = {}
    for mode in ("safe-eager","safe-compile"):
        got = fit_target(mode,x,logit)
        keys = ("target_max_abs","downstream_logit_gradient_max_abs","loss_abs")
        result[mode] = {k:float((v.detach()-r.detach()).abs().max()) for k,v,r in zip(keys,got,ref,strict=True)}
    rejection = {}
    for mode,needle in (("original-compile","index out of bounds"),("safe-compile","nonfinite two-hot training target")):
        child = subprocess.run([sys.executable,__file__,mode],text=True,capture_output=True)
        matches = [s for s in child.stderr.splitlines() if needle in s]
        rejection[mode] = dict(exit_code=child.returncode,stderr_marker=matches[0] if matches else None,
                               expected_failure=bool(child.returncode and matches))
    comparable = all(max(v.values()) < PROTOCOL["two_hot_tolerance"] for v in result.values())
    rejected = rejection["safe-compile"]["expected_failure"]
    dump("two_hot.json",dict(status="PASS" if comparable and rejected else "FAIL",
        samples=len(x), tolerances=result, nonfinite_reproduction=rejection,
        historical_failure="Triton indexed the 101-bin scatter with an out-of-range index. Historical scalar feed was not saved; the isolated NaN reproduction tests that mechanism without asserting the historical scalar was NaN."))
    print("two-hot",result,rejection,flush=True)


if __name__=="__main__":
    if len(sys.argv)>1:
        malformed(sys.argv[1])
    else:
        main()
