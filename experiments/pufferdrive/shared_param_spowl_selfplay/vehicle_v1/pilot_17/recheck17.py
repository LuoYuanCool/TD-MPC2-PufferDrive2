"""Confirm saved autonomous controls at update 768 and one recorded joint loss without training."""
import numpy as np
import torch
import torch.nn.functional as F
import collect17 as c
from traj17 import windows, errors, penalty
from core09 import mu,get,dump

c.enforce_strict_fp32(c.EVAL_SEED,label='Pilot17 consistency')
c.load_policy()
s=c.OUT
saved=get(s/'traces/auto2.pt')
a=get(s/'round2.pt')
ids=saved['mid'][:40].tolist()
t=c.drive(ids,a['head'],record=True)
assert saved['source']==c.digest(s/'round2.pt')
for k in ('a','end','y'):
    np.testing.assert_array_equal(t[k],saved[k][:40])
print('Identical CPU action tapes & outcomes',len(ids),t['end'].sum())
# Compare the native forward with the recorded CPU controls on the SAME real observations.
native=c.load_policy(where='cuda')
native._pi.load_state_dict({k[4:]:v for k,v in a['head'].items() if k.startswith('_pi.')})
valid=np.arange(90)[None,:]<t['end'][:,None]
with torch.inference_mode():
    x=torch.from_numpy(t['x'][valid]).cuda()
    z=native.encode(x,None)
    pred=native._pi(z).chunk(2,-1)[0].tanh().cpu().numpy()
    err=np.abs(pred-t['a'][valid])
    print('Native vs CPU controls',err.mean(),err.max())
# Sum the objective over the full set of windows. No sparse-window forward, no update.
prev=get(s/'round1.pt')
model={k:v.detach().clone().requires_grad_() for k,v in prev['head'].items()}
cfg=prev['traj_config']
info=get(s/'stats/block2.pt')
u,v=[get(s/f'data{j}.pt') for j in [0,1]]
d=v['demo']
w=windows(d)
cache=get(s/'cache.pt')
q={k:v[0] for k,v in info['samples'].items()}
z=[d['z'][q['demo']]]
y=[d['a'][q['demo']]]
for k in ('critical','new'):
    z.append(torch.cat([u[k]['z'],v[k]['z']])[q[k]])
    y.append(torch.cat([u[k]['a'],v[k]['a']])[q[k]])
z.append(cache['ref'][q['ordinary']])
y.append(cache['ref_act'][q['ordinary']])
b=F.binary_cross_entropy_with_logits(2*mu(torch.cat(z),model),(torch.cat(y)+1)*.5,reduction='none').mean(-1)
p=mu(d['z'],model).tanh()
e=penalty(errors(p[w['ix']],w),w,cfg)
per=torch.zeros(len(p)).scatter_add(0,w['ix'].flatten(),(w['weight']*e).flatten())
traj=per[q['demo']].mean()
loss=(b[:64].mean()+cfg['lambda_traj']*traj+32*b[64:].mean())/33
gn=torch.cat([g.flatten() for g in torch.autograd.grad(loss,list(model.values()))]).norm()
ref=info['updates'][0]
out=dict(step=ref['step'],replay_maps=len(ids),replay_action_steps=int(valid.sum()),cpu_exact=True,
    gpu_cpu_mean=float(err.mean()),gpu_cpu_max=float(err.max()))
for k,val in zip(['bce','keep','traj','loss','grad_pre'],[b[:64].mean(),b[64:].mean(),traj,loss,gn]):
    out[k]=[float(val.detach()),ref[k]]
    np.testing.assert_allclose(*out[k],rtol=1e-4,atol=1e-6)
print(out)
dump(s/'stats/recheck.json',out)
