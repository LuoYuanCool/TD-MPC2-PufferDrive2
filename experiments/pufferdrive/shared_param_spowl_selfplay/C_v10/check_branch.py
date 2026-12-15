"""One disposable call for M2 and for the projection, on a read-only prefix copy."""
from cv10_model import *
import coordinate as mod, io, json
base=cv4.base
base.enforce_strict_fp32(1,label='CV10 branch plumbing')
s=torch.load(ROOT/'shared/checkpoints/resume.pt',mmap=True,weights_only=False,map_location='cpu')
ag,cfg,_=create_agent(s['native_layout'],'R',compile_flag=False)
ag.load(s)
ag.scale.load_state_dict(s['scale'])
ag.optim.load_state_dict(s['optimizer'])
ag.pi_optim.load_state_dict(s['policy_optimizer'])
rep=Replay(cfg,200000,90,'fixed_length')
rep.restore(s['replay'])
data=rep.sample_updates(2)
def batch(j):
    return (*rep._prepare_batch(data[j]),(data[j]['initial_goal_distance'][:1,:,None]>=100).to(ag.device))
obs,a,_,pk,_,lg=batch(0)
mod.holdout=lambda ag:(obs[0],lg[0],pk[0,:,6:7])
m=mod.BranchLearner(ag,s['calibration'],[])
m.load_state_dict(s['learner'])
m.logs={k:io.StringIO() for k in ('m1','random','m2','projection')}
base.restore_rng(s['rng'])
for name,j in [('R',0),('G',1)]:
    m.route=name
    _,grad=m.update(batch(j),251999,compute_grad_diag=True)
    print(name,grad,flush=True)
rows=m.logs['random'].getvalue().splitlines()
assert len(rows)==20
print('M2',m.logs['m2'].getvalue(),'G',m.logs['projection'].getvalue())
for name in ['C','I']:
    ag.branch=name
    m=mod.BranchLearner(ag,s['calibration'],[])
    z=ag.model.encode(obs[0],None)
    t=ag.predictions(z,a[0],'cost_values')
    assert torch.autograd.grad(t.mean(),z,allow_unused=True)[0] is None
    q=ag.model.pi(z.detach(),None)[0]
    assert vec(safety_members(ag,z.detach(),q,detach=True)[0].mean(),m.pi_params).norm()>0
print('passed')
