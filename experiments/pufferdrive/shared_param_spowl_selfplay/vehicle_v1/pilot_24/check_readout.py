"""Execute with the companion module available, from pilot_23. CPU only, no fitting."""
import csv, json, torch, math
import torch.nn.functional as F
from pilot24_readout import Pilot24Plan, transport, log_density
torch.set_num_threads(1)
torch.manual_seed(2401)
def load_cpu(f): return torch.load(f,weights_only=False,mmap=True,map_location="cpu")
pt=load_cpu('bulk/point.pt')
ck=load_cpu('bulk/parent/resume-00100000.pt')
w=ck['model']
for name in pt['model']:
    if name.startswith('_pi.'): assert torch.equal(w[name],pt['model'][name])
z=pt['z'].reshape(-1,544).float()
nreal=len(z)
z=torch.cat((z,torch.randn(127,544)),dim=0)
def lin(x,key):return F.linear(x,w[key+'.weight'],w[key+'.bias'])
h=z
for name in ['_pi.0','_pi.1']:
    h=F.mish(F.layer_norm(lin(h,name),(512,),w[name+'.ln.weight'],w[name+'.ln.bias']))
raw=lin(h,'_pi.2')
u,rstd=raw.chunk(2,dim=-1)
ls=w['log_std_min']+.5*w['log_std_dif']*(torch.tanh(rstd)+1)
eps=torch.randn_like(u)
act=(u+eps*ls.exp()).tanh()
det=u.tanh()
lp=(-.5*eps.square()-ls-.91893851757).sum(-1,keepdim=True)-torch.log((1-act.square()).relu()+1.e-6).sum(-1,keepdim=True)
with torch.random.fork_rng(devices=[]):
    r=Pilot24Plan()
d,p,rp=r(z)
assert torch.equal(det,transport(det,d)) and torch.equal(act,transport(act,d))
assert torch.equal(lp,log_density(lp,d)) and torch.isfinite(lp).all()
a0,b0=transport(det,d),transport(act,d)
now,future,acts=r.supervised(z,raw,torch.zeros_like(det),torch.zeros_like(p),torch.ones_like(p[...,0],dtype=torch.bool))
assert torch.equal(acts,a0)
loss=(now+.25*future).mean()
loss.backward()
assert all(torch.isfinite(a.grad).all() for a in r.parameters() if a.grad is not None)
assert all(torch.count_nonzero(t.weight.grad)>0 for t in r.read)
assert all(torch.count_nonzero(t[-1].weight.grad)>0 for t in r.p)
nparam=sum(v.numel() for v in r.parameters())
print('parent pi equals P0 pi, z first row is post-WM, before 100001 Actor step')
print('real latent rows',nreal,'shape test extra rows',len(z)-nreal,'new trainable params',nparam)
print('identical at initialization',{'deterministic':torch.equal(det,a0),'sample':torch.equal(act,b0),'lp':torch.equal(lp,log_density(lp,d))})
print('initial nonzero read and plan grads on dummy targets; identity does not test training')
assert torch.isfinite(r.supervised(z,raw,det,p.detach(),torch.zeros_like(p[...,0],dtype=torch.bool))[1]).all()
with torch.no_grad():
    for f in r.read: f.weight.uniform_(-.15,.15)
d,_,_=r(z)
det2=transport(det,d)
assert (det2.abs()<=1).all() and (d.abs()<.981).all()
assert torch.allclose(log_density(lp,d)-lp,-(1-d.abs()).log().sum(-1,keepdim=True),atol=1.e-5)
diff=(det2-det).abs().max().item()
assert diff>0
parts=r.supervised(z,raw,torch.zeros_like(det),torch.zeros_like(p),torch.ones_like(p[...,0],dtype=torch.bool))
offaxis=torch.autograd.grad(parts[0][:,0].sum(),r.p[1][-1].weight,allow_unused=True)[0]
assert offaxis is None or not torch.count_nonzero(offaxis)
print("nonzero synthetic weights, action interval, additional log Jacobian and auxiliary axis isolation PASS")
with open('tables/axis.csv') as fh:
    pairs=[(int(t["map_id"]),float(t["action"]),float(t["target"])) for t in csv.DictReader(fh) if t["method"]=="R" and t["axis"]=="long" and int(t["sat"]) and float(t["error"])>.1]
for m,old,y in pairs:
    x=torch.tensor(old)
    v=torch.tensor(0.,requires_grad=True)
    fn=lambda j:transport(x,.98*j*torch.rsqrt(1+j.square()))
    slope=float(torch.autograd.grad(fn(v),v)[0])
    s=math.copysign(.01,y-old)
    after=float(fn(torch.tensor(s)))
    assert abs(after-y)<abs(old-y)
    print("local sensitivity only",m,old,y,'subgrad',round(slope,3),'v change',s,'probe result',round(after,6))
assert len(pairs)==3
print('No model update, simulator, training or evaluation')
