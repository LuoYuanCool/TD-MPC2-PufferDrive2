"""CPU proof on the first authentic training response. All perturbations are restricted to detached logits."""
from sim33 import *
from pilot33_core import response_band
k=2000
d=load(J/f'packet/{k}.pt')
g=d['feedback'][0]
pi,h=get_actor(k)
assert d['actor']==h and g['necessary'] and not g['reserved'] and g['rms']>=.02
x=torch.tensor(g['x']);y=torch.tensor(g['a']);valid=torch.ones_like(y[:1],dtype=torch.bool)
u=pi(x).detach()
def probe(z):
    v=z.clone().requires_grad_(True)
    loss,info=response_band(v[:1],v[1:],y[:1],y[1:],valid)
    grad,=torch.autograd.grad(loss.sum(),v)
    return dict(loss=float(loss.detach()),ratio=float(info['now']/info['ref']),norm=float(grad.norm()),
          along=float(((grad[1]-grad[0])*(y[1]-y[0])).sum()),projection=float(info['error']))
p=dict(run=RUN,k=k,m=g['m'],track=g['track'],ids=g['idx'],rms=g['rms'],outcomes=g['y'],teacher_max=float((u.tanh()-y).abs().max()),
       on_policy=probe(u),reversed_logits=probe(u.flip(0)),first={})
assert p['on_policy']['norm']==0 and p['reversed_logits']['along']<0 and p['reversed_logits']['projection']<2e-5
for line in (J/'logs/steps.jsonl').open():
    if not line.endswith('\n'):break
    r=json.loads(line)
    if r['step']>3000:break
    for tag in ('E_resp','A_resp'):
        if r.get(tag+'_written',0)>0 and tag not in p['first']:
            p['first'][tag]=[r['step'],r[tag+'_written']]
assert len(p['first'])==2
atom(J/'proof/first_response.json',p,True);print(p)
