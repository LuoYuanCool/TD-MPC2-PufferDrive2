"""CPU-only numerical checks, no optimizer, no training. Run from data/ with ../code/test35.py."""
from pathlib import Path
import json
import torch
from ops35 import point,secant,wm_response,mix_group,separate_by_age,descriptor,select,guard_score

torch.set_num_threads(1)
torch.manual_seed(35)
u=torch.tensor([[12.,-12.]],requires_grad=True)
y=torch.tensor([[-1.,1.]],requires_grad=True)
point(u,y,torch.ones_like(u)).backward()
assert torch.allclose(u.grad,torch.tensor([[1.,-1.]])) and y.grad is None
print('PASS point gradients at wrong saturated controls',u.grad.tolist())
b=torch.randn(12,2,2,requires_grad=True)
w=torch.ones(12,2,dtype=torch.bool)
secant(b,b.detach().tanh(),w).backward()
assert b.grad.abs().max()<1.e-6
a=torch.zeros(1,2,2,requires_grad=True)
y=torch.tensor([[[-.6,.2],[.6,-.2]]])
secant(a,y,w[:1]).backward()
assert torch.allclose(a.grad, -y/4)
print('PASS secant sign, zero residual, detached labels')
f=torch.nn.Linear(3,4)
head=torch.nn.Linear(4,2).requires_grad_(False)
t=torch.randn(12,2,2,requires_grad=True)
wm_response(head(f(torch.randn(12,2,3))),t,w).backward()
assert t.grad is None and head.weight.grad is None and f.weight.grad.norm()>0
print('PASS response gradients reach F through a fixed head, no target gradient')
state={}
g=mix_group([torch.tensor([2.,0.])],{'s':[torch.tensor([0.,10.])],'x':None},{'s':.05},state)
assert torch.allclose(g[0],torch.tensor([2.,.1]))
g=mix_group([torch.tensor([2.,0.])],{'s':[torch.tensor([0.,1000.])]},{'s':.05},state)
assert g[0][1] <= .20001
bins,holes=separate_by_age(50000,[(50000,i) for i in range(7)]+[(49000,7),(40000,8),(0,9),(0,9)])
assert holes==[0,3,3,3] and [x[0][0] for x in bins]==[50000,49000,40000,0]
bins,holes=separate_by_age(50000,[(50000,3),(0,3)])
assert holes==[4,4,4,3]
print('PASS one norm mix, spike cap, disjoint age bins, empty slots visible')
m=torch.ones(34,6,dtype=torch.bool)
old=torch.ones(34,dtype=torch.bool)
z=torch.zeros(34,2,2)
target=descriptor(z)
def trial(e,h):
    u=z.clone(); u[:,:,1]=.5*e;u[:,:,0]=.012*h
    return u
for f in [trial,lambda e,h:trial(h,e)]:
    a,b,s,r=select(f,target,m,old)
    assert r<=1. and s>1. and max(a,b)==1. and min(a,b)<1.
    assert float(guard_score(f(a,b),z,target,m,old))<=1.
    print('PASS measured step selective scaling E/H',a,b,'scores',round(s,5),round(r,5))
assert select(lambda e,h:trial(e/100,h/100),target,m,old)[:2]==(1.,1.)
a,b,s,r=select(lambda e,h:trial(e+7*e*(1-e),h),target,m,old)
assert r<=1. and a<.0625 and float(guard_score(trial(a+7*a*(1-a),b),z,target,m,old))<=1.
print('PASS nonlinear rescore and full-step pass',a,b,r)
# Use paired opposite pushes, only as a numerical fixture, not a training label.
rows=json.loads(Path('feedback_1.json').read_text())
pairs={}
for i in rows:
    if len(i['live_actions'])>=5:
        pairs.setdefault(i['m'],{})[i['sign']]=i['live_actions'][4]
real=torch.tensor([[v[-1],v[1]] for v in pairs.values() if len(v)==2])
u=real.clamp(-.99999,.99999).atanh()
n=len(u)
out=select(lambda e,h:u+e*.32+h*.01,descriptor(u),torch.ones(n,6,dtype=torch.bool),torch.ones(n,dtype=torch.bool))
assert out[2]>1. and out[3]<=1.
print('PASS historical paired actions as numerical input, synthetic logit offset',n,out)
