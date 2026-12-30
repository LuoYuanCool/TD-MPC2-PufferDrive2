from base25 import *
import rule25 as R
from policy_rule import test
from types import SimpleNamespace
from torch import nn
from torch.nn import functional as F
test()
a,b=[get(w+'/fast/first_witness.pt') for w in ['T25A','T25B']]
for q in ('theta0','z','common','x','labels','noise'):assert torch.equal(a[q],b[q])
assert torch.equal(a['P'],b['R']) and torch.equal(b['grad'],b['common']) and not torch.equal(a['grad'],a['common'])
class Block(nn.Linear):
 def __init__(self,n):
    super().__init__(n,512);self.ln=nn.LayerNorm(512)
 def forward(self,x):return F.mish(self.ln(super().forward(x)))
model=SimpleNamespace(_pi=nn.Sequential(Block(544),Block(512),nn.Linear(512,4)),log_std_min=-10.,log_std_dif=12.)
o=SimpleNamespace(ag=SimpleNamespace(model=model),z=b['z'],noise=b['noise'],y=b['labels'],mask=torch.ones(160,dtype=torch.bool),roles=torch.arange(24)<4,weights=torch.ones(24))
R.init(o)
t=b['theta0'];q=R.view(o,t)
u=b['R'];v=R.view(o,u)
assert torch.isfinite(q[1]).all()
assert R.project(o,t,t,q,q)[2]==1
assert R.project(o,t,u,q,v)[2]==0
assert R.project(o,t,t+(u-t)*.25,q,R.view(o,t+(u-t)*.25))[2] in (.25,.5)
assert not R.protect(o,R.view(o,t+2),q)[0]
assert not torch.equal(q[2],R.view(o,t+R.maskrows(torch.ones_like(t)*1e-5))[2])
o.y=q[1][:160].clone()
o.y[:32]=-q[1][:32].sign()
o.y[32:56]=-q[1][32:56].sign()
o.mask[7]=False
q=R.view(o,t)
out,v1,meta=R.correction(o,t,q,q,(u-t).norm()*.002)
print(meta['gradients'],meta['selected'])
assert min(meta['gradients'])>0 and meta['selected']!=0 and not torch.equal(v1[1],q[1])
o.roles[:]=False;o.y=q[1][:160].clone()
q=R.view(o,t)
x,v2,noop=R.correction(o,t,q,q,0.)
assert noop['selected']==0 and torch.equal(x,t) and noop['gradients'][:3]==[0.]*3
print('CONTROL',meta['gradients'],meta['selected'])
res={}
for w in ('T25A','T25B'):
 d=Path(w);events=[json.loads(s) for s in open(d/'data/events.jsonl')]
 assert [r['step'] for r in events]==list(range(100001,100257))
 assert [r['adam_step'] for r in events]==list(range(100001,100257))
 assert all(r['guard']==int(w[-1]=='B') and r['slot']==int(i%16==0) for i,r in enumerate(events))
 sl=events[::16]
 snap=get(d/'fast/checkpoints/resume.pt');assert snap['gradient_updates']==100256
 report=dict(alpha=Counter(r['alpha'] for r in events),frozen=sum(r['submit_dp']==0 for r in events),aux=sum(r['effective'] for r in sl),action=sum(r['act_effective'] for r in sl),wall=snap['wall_seconds'],gpu=snap['peak_gpu_bytes'],main=get(d/'fast/next.pt')['policy'])
 assert snap['run_id'].startswith(w) and snap['extra20']['count']['seq_slots']==16
 if w[-1]=='B':
    report['components']={name:sum(r['search']['gradients'][i]>0 for r in sl) for i,name in enumerate(['Nx','Ny','K','M'])}
    report['trials']=[]
    for f in [1,1.5,2]:
        t=[next(j for j,ok,q in r['alpha_checks'] if np.all(np.array(q)<=np.array([.003,.02,.01,.15])*f)) for r in events]
        report['trials'].append(dict(f=f,alpha=Counter(t),zero=t.count(0.)/256))
        assert t.count(0.)>.2*256
    report['rejections']={label:np.sum([np.array(r['alpha_checks'][0][2])[:,i].max()>v for r in events]).item() for i,(label,v) in enumerate(zip(['peak_avg','max','noise_avg','noise_max'],[.003,.02,.01,.15]))}
    report['accepted']=Counter(r['search']['choices'][r['search']['selected']]['name'] for r in sl)
 res[w]=report
print(res)
write('evidence/qualification.json',dict(wire=res,factor=1,same_proposal=True,lock_risk=True,shadow_no_projection='retain original when no feasible correction',synthetic=meta))
