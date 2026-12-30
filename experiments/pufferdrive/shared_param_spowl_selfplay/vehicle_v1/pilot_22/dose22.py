from train import create_agent,base,restore_agent,route_spec
from extra20 import *
base.enforce_strict_fp32(1,label='P0.sameparent')
def get(p):return torch.load(root/p,weights_only=False,map_location='cpu',mmap=True)
p=get('F/pilot_01/common/checkpoints/resume-00100000.pt')
ag,_,_=create_agent(p['native_layout'],'D',seed=1,compile_flag=False)
learner=restore_agent(ag,route_spec('D'),p)
x=get('bulk/Old/replay22/100001.pt')
pars=list(ag.model.task_values.parameters())
shadow=Shadow(ag.optim,pars)
a,b=[get(f)['ce'] for f in ['../pilot_20/bulk/D/pairs/100000.pt','bulk/Common/pairs/100000.pt']]
for i in range(125):
 js=[[q for j in v[i::125] for q in j] for v in [a,b]]
 if all(torch.equal(r[1],s[1]) for r,s in zip(*[[w for _,_,t in g for w in t] for g in js],strict=True)):continue
 q=[]
 for r in js:
  h=list(torch.autograd.grad(from_windows(ag,r)*ag.cfg.value_coef*.1,pars))
  g=torch._foreach_add([u.to('cuda') for u in x['base']],torch._foreach_mul(h,(ag.cfg.grad_clip_norm/(norm(h)+1e-6)).clamp(max=1.)))
  q.append((vector(h),vector(shadow.calc(g)[0])))
 d=dict(first_changed_group=i,slot=100001+8*i,shadow_at=100000,grad=float((q[0][0]-q[1][0]).norm()),adam=float((q[0][1]-q[1][1]).norm()))
 print(d)
 assert d['adam']>1.e-9 and d['grad']>0
 write(root/'evidence/changed.json',d);break
else:raise ValueError
