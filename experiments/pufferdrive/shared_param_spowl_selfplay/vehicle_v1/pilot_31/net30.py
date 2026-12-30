"""P31 shared network. No simulation or project imports needed for inference."""
import torch,copy,os,json,hashlib
from torch import nn
from torch.nn import functional as F
from pathlib import Path
HOME=Path(__file__).resolve().parent
ARM=os.environ['ARM']
assert ARM in ('D','B')
RUN=f'P31-{ARM}-20261228-seed1'
J=HOME/'job'/ARM
assert J.resolve()==Path('/mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/pilot_31')/ARM
assert (J/'run_id').read_text().strip()==RUN
def atom(path,record,js=False):
 tmp=path.with_suffix('.tmp.'+str(os.getpid()))
 if js: tmp.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False,default=str))
 else: torch.save(record,tmp)
 os.replace(tmp,path)
def load(path):
 assert path.resolve().is_relative_to(J.resolve()),path
 return torch.load(path,weights_only=False,map_location='cpu')
def digest(module):
 h=hashlib.sha256()
 for n,t in module.state_dict().items():
    h.update(n.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes() if torch.is_tensor(t) else str(t).encode())
 return h.hexdigest()
from operators30 import state_from_obs,kinematics,add_motion,midpoint
import time,fcntl
def lock(name):
 f=(J/(name+'.lock')).open('a+')
 fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 f.seek(0);f.truncate();f.write(str(os.getpid()));f.flush()
 return f
def status(role,k,stage,**extra):
 atom(J/(role+'.json'),dict(run=RUN,pid=os.getpid(),k=k,stage=stage,when=time.time(),local=time.ctime(),**extra),True)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
    for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
 return h.hexdigest()
def log(name,record):
 with (J/'logs'/name).open('a') as f:f.write(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n')
def guard():
 original=torch.load
 def audited(f,*a,**kw):
    if isinstance(f,(str,Path)):
        path=Path(f).resolve()
        assert path.is_relative_to(J.resolve()),('prior weight read denied',path)
    return original(f,*a,**kw)
 torch.load=audited
def state_from_obs(obs):
 # CUDA graph-safe slices. No host-side index tensor or new_tensor in capture.
 return torch.cat((obs[...,:2]*200.,obs[...,2:3]*100.,obs[...,4:5]*30.),-1)
class Inject(nn.Module):
 """The first four coordinates are a sidecar. All old maps see native z only."""
 def __init__(self,layer,seed):
    super().__init__()
    self.layer=layer
    g=torch.Generator().manual_seed(seed)
    self.B=nn.Parameter((torch.randn(layer.out_features,5,generator=g)*.005).to(layer.weight.device))
 def forward(self,x):
    l=self.layer
    t=add_motion(F.linear(x[...,4:],l.weight,l.bias),self.B,x[...,:4])
    return l.act(l.ln(l.dropout(t) if l.dropout else t))
class Transition(nn.Module):
 def __init__(self,old,dt):
    super().__init__()
    self.net=old.physical
    self.dt=dt
    self.net[0]=Inject(self.net[0],29003)
    self.cut=''
 def forward(self,x):
    p=x[...,:4];z=x[...,4:-2];a=x[...,-2:]
    tau=(z[...,-1:]-1./90).clamp_min(0)
    tau=torch.where(tau<=.5/90,0.,tau)
    f=torch.cat([self.net(x),z[...,512:543],tau],-1)
    live=(p[...,3:]>0)&(z[...,-1:]>.5/90)
    q=torch.where(live,kinematics(p,a,self.dt),0.)
    return torch.cat([q.detach() if self.cut=='p' else q,f.detach() if self.cut=='z' else f],-1)
class Actor(nn.Module):
 def __init__(self,m):
    super().__init__();self.e=m._encoder['state'];self.head=m._pi
 def forward(self,x):
    return self.head(torch.cat([state_from_obs(x),self.e(x)],-1)).chunk(2,-1)[0]
def extend(ag,dt):
 m=ag.model
 assert dt==.1 and not ag.optim.state and not ag.pi_optim.state
 for net,opt,seed in ((m._pi,ag.pi_optim,29002),(m._dynamics.physical,ag.optim,29003)):
    original=net[0].weight
    group,=[g for g in opt.param_groups if any(p is original for p in g['params'])]
    if net is m._pi:net[0]=Inject(net[0],seed)
    else:m._dynamics=Transition(m._dynamics,dt)
    group['params'].append(net[0].B)
 params=[p for opt in (ag.optim,ag.pi_optim) for g in opt.param_groups for p in g['params']]
 ids=set(map(id,params))
 assert len(ids)==len(params) and ids=={id(p) for p in m.parameters() if p.requires_grad and not p.is_meta}
 # The old 544-vector is passed unchanged to all critics, termination and readout.
 enc=m.encode
 m.encode=lambda x,t:torch.cat((state_from_obs(x),enc(x,t)),-1)
 def native(fn):
    def call(z,*args,**kw):return fn(z[...,4:],*args,**kw)
    return call
 for key in ['Q','reward','termination']:setattr(m,key,native(getattr(m,key)))
 ag.predictions=native(ag.predictions)
 m.eval()
 return Actor(m)
def freeze_dynamics(dyn,k):
 d=digest(dyn)
 dst=J/f'snap/f{k}.pt'
 if dst.exists():
    v=load(dst);assert v['run']==RUN and v['k']==k and v['hash']==d and digest(v['model'])==d
 else:atom(dst,dict(k=k,run=RUN,model=copy.deepcopy(dyn).cpu().eval(),hash=d))
 return d
def freeze_actor(pi,k,ema=None):
 name='ema' if ema is not None else str(k)
 dst=J/f'snap/{name}.pt'
 model=copy.deepcopy(pi).to('cpu').eval()
 if ema is not None:
    with torch.no_grad():
        for n,p in model.named_parameters():p.copy_(ema[n])
 d=digest(model)
 if dst.exists():
    a=load(dst);assert a['run']==RUN and a['hash']==d and a['k']==k
 else:atom(dst,dict(k=k,run=RUN,model=model,hash=d))
 return d
def get_actor(k):
 a=load(J/f'snap/{k}.pt')
 assert a['run']==RUN and str(k) in ('ema',str(a['k'])) and digest(a['model'])==a['hash']
 return a['model'].eval(),a['hash']
def middle(c,o):
 v=copy.deepcopy(c)
 v.load_state_dict(midpoint(c.state_dict(),o.state_dict(),dict(c.named_parameters())))
 return v.eval()
