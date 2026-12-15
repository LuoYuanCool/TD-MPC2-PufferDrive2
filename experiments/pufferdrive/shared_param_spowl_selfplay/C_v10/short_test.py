"""Disposable V9-D forward and full-Actor gradients, no training RNG shared."""
from cv10_model import *
import json
s=torch.load(v9.PARENT,map_location='cpu',weights_only=False,mmap=True)
fit=torch.load(ROOT.parent/'C_v9/artifacts/init_factor.pt',map_location='cpu',weights_only=False)
cv4.base.enforce_strict_fp32(1,label='CV10 check')
ag,cfg,_=create_agent(s['native_layout'],'shared',compile_flag=False)
load_parent(ag,s,fit)
r=Replay(cfg,200000,90,'fixed_length')
r.restore(s['replay'])
data=r.sample_updates(1)[0]
dist=data['initial_goal_distance']
assert dist.shape==(4,256) and (dist==dist[:1]).all()
long=(dist[:1,:,None]>=100).to(ag.device)
assert long.any() and (~long).any()
obs,act,_,packed,_=r._prepare_batch(data)
with torch.no_grad():
    zs=[ag.model.encode(obs[0],None)]
    for a in act: zs.append(ag.model.next(zs[-1],a,None))
    z=torch.stack(zs)
a,_=ag.model.pi(z,None)
clean=torch.cat([packed[...,5:6],packed[-1:,:,8:9]])
valid=valid_actor_states(packed[...,:1].bool()|packed[...,3:4].bool())
p=safety_members(ag,z,a,detach=True)[0].mean(0)*clean
goal=task_scores(ag,z,a)[0]*packed[:1,:,6:7]*clean
l=v9.Learner(ag,fit['calibration'],fit['history'])
b=l.pid.scale
def g(y):return vec(y,l.pi_params)
loss=parts(ag,goal,p,valid,l._rho_pi,long,b)
gr={k:g(x) for k,x in loss.items()}
c=masked_mean(p,valid)/b
t=-(masked_mean(ag.scale(goal),valid,(1,2))*l._rho_pi).mean()
lam=.3
q=projection(gr['CS'],gr['TL'],lam)
direct=(g(t)+lam*(g(c)+q['kappa']*gr['TL']))/(1+lam)
correct=g((t+lam*c)/(1+lam)+q['w'].detach()*loss['TL'])
err=dict(cost=(gr['CS']+gr['CL']-g(c)).abs().max(),task=(gr['TS']+gr['TL']-g(t)).abs().max(),
         projection=(direct-correct).abs().max(),actor_off=(g(t/(1+lam))-g(t)/(1+lam)).abs().max())
assert all(float(x)<1e-5 for x in err.values()) and g(c).norm()>0
for cs,tl in [(gr['CS'],gr['TL']),(-gr['TL'],gr['TL']),(gr['CS'],gr['TL']*0)]:
    for shuffle in (None,cs.new_tensor(.9)):
        d=projection(cs,tl,lam,shuffle)
        assert d['extra']<=d['bound']+1e-6 and torch.isfinite(d['w'])
        if not tl.any():assert d['w']==0
res=dict(max_abs={k:float(x) for k,x in err.items()},long=int(long.sum()),batch=cfg.batch_size,
    b_P=b,replay_capacity=r.capacity,source='initial_goal_distance',types='V9-D',rows=s['replay']['total_rows'])
cv4.base.atomic_write_json(ROOT/'reports/short_test.json',res)
print(res)
