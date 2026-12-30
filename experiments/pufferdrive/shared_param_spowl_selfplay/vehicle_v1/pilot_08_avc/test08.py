"""Verify isolated paths on a real train-only batch, with no optimizer steps."""
from pathlib import Path
import torch,numpy as np
import eval06
from objective08 import values,actor_loss,targets,teacher_pi
ROOT=Path(__file__).resolve().parent
eval06.ROOT=ROOT
old=eval06.runtime()
from C_v11.readout import load_for_eval
ag,_,saved=eval06.load(eval06.P05/'R0-LR/checkpoints/inference-ema-00350000.pt','R0-LR','ema',350000)
pi=teacher_pi(ag)
read=load_for_eval(saved['readout'],ag.device)
with np.load(ROOT/'data/pairs008.npz') as f:
    keep=(f['h']==3)
    x,a,b,y,r=(torch.as_tensor(f[k][keep][:64],device=ag.device) for k in ('x','plan','actor','y','yr'))
left,right=values(ag,read,pi,x,a,b)
assert torch.isfinite(left).all() and torch.isfinite(right).all()
diff=(left-right-targets(y,r)).square().mean(0)
def hasgrad(module):
    return any(p.grad is not None and p.grad.abs().max()>0 for p in module.parameters())
m=ag.model
diff[0].backward(retain_graph=True)
assert hasgrad(m._dynamics) and hasgrad(m.task_values)
assert not hasgrad(m.cost_values) and not hasgrad(m._pi)
m.zero_grad(set_to_none=True)
diff[1].backward()
assert hasgrad(m.cost_values) and not hasgrad(m._dynamics) and not hasgrad(m.task_values)
m.zero_grad(set_to_none=True)
bc=actor_loss(ag,x,a)
bc.backward()
assert hasgrad(m._pi) and not hasgrad(m._encoder) and not hasgrad(m.task_values)
m.zero_grad(set_to_none=True)
with torch.no_grad():
    assert torch.equal(pi(m.encode(x,None)),m._pi(m.encode(x,None)))
    torch.testing.assert_close(targets(y,r),-targets(r,y))
print('PASS actual three-step model, task vs risk isolation, Actor gradient, reference actions',diff.detach().tolist(),float(bc.detach()))
