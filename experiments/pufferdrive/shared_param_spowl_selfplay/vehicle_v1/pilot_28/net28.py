"""P28 shared network. No simulation or project imports needed for inference."""
import torch,copy,os,json,hashlib
from torch import nn
from torch.nn import functional as F
from pathlib import Path
HOME=Path(__file__).resolve().parent
J=HOME/'job'
RUN='Pilot28-scratch-1'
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
def fc(old,act=False):
 # Preserve the native initializer and LN of a NormedLinear.
 new=nn.Linear(old.in_features,old.out_features,device=old.weight.device)
 new.weight=old.weight;new.bias=old.bias
 return nn.Sequential(new,old.ln,nn.Mish() if act else nn.Identity())
class Encode(nn.Module):
 def __init__(self,e):
    super().__init__()
    p=e.physical
    self.ego=p.ego_encoder;self.road=p.road_encoder;self.other=p.partner_encoder
    self.merge=p.shared_embedding;self.proj=fc(p.projection)
    self.behavior=e.behavior;self.register_buffer('ranges',e.half_range)
    self.qroad=nn.Linear(64,64)
    self.qcar=nn.Linear(128,64)
    self.mix=nn.Linear(128,256,bias=False)
    with torch.no_grad(): self.mix.weight.mul_(.08)
    self.register_buffer('eye',torch.eye(7))
 def pool(self,q,tokens,mask):
    b,t,_=tokens.shape
    v=tokens.reshape(b,t,2,32)
    scores=(q.reshape(b,1,2,32)*v).sum(-1)*(32**-.5)
    w=scores.masked_fill(~mask[...,None],-1e4).softmax(1)*mask[...,None]
    return (v*w[...,None]).sum(1).reshape(b,64)
 def forward(self,x):
    u=x.reshape(-1,1126)
    p=u[:,8:225].reshape(-1,31,7);r=u[:,225:1121].reshape(-1,128,7)
    eg=self.ego(u[:,:8])
    c=self.other(p);t=self.road(torch.cat([r[:,:,:6],self.eye[r[:,:,6].long()]],-1))
    rt=self.pool(self.qroad(eg),t,(r!=0).any(-1))
    ct=self.pool(self.qcar(torch.cat([eg,rt],-1)),c,(p!=0).any(-1))
    body=self.merge(torch.cat([eg,t.max(1).values,c.max(1).values],-1))
    h=self.proj(body+self.mix(torch.cat([rt,ct],-1))).view(-1,64,8).softmax(-1).view(-1,512)
    ctx=self.behavior(torch.cat([(u[:,1121:1124]-1)/self.ranges,u[:,-1:]],-1))
    return torch.cat([h,ctx,u[:,-2:-1]],-1).reshape(*x.shape[:-1],544)
class Policy(nn.Module):
 def __init__(self,e,head):
    super().__init__();self.e=e;self.head=head
 def forward(self,x):
    return self.head(self.e(x))
class Dynamics(nn.Module):
 def __init__(self,old):
    super().__init__()
    m=old.physical
    self.net=nn.Sequential(fc(m[0],True),fc(m[1],True),fc(m[2]))
    self.tag=nn.Parameter(torch.zeros(546))
 def logits(self,z,a,domain=1.):
    return self.net(torch.cat([z,a],-1)+domain*self.tag).view(*z.shape[:-1],64,8)
 def forward(self,x,domain=0.):
    h=self.net(x+domain*self.tag).reshape(*x.shape[:-1],64,8).softmax(-1).flatten(-2)
    t=(x[...,543:544]-1./90.).clamp_min(0)
    return torch.cat([h,x[...,512:543],torch.where(t<=.5/90,0.,t)],-1)
class Event(nn.Module):
 def __init__(self,old):
    super().__init__();self.drive=old.drive;self.joint=old.joint
    self.tag=nn.Parameter(torch.zeros(546))
 def forward(self,z,a,dom=1.):
    x=torch.cat([z,a],-1)+dom*self.tag
    return self.drive(x),self.joint(x)
def configure(ag,readout):
 m=ag.model;d=ag.device
 ec=Encode(m._encoder['state']).to(d)
 m._encoder['state']=ec
 head=nn.Sequential(fc(m._pi[0],True),fc(m._pi[1],True),nn.Linear(512,2)).to(d)
 with torch.no_grad():
    head[-1].weight.copy_(m._pi[-1].weight[:2]);head[-1].bias.copy_(m._pi[-1].bias[:2])
 m._pi=head
 pi=Policy(ec,head)
 old={id(p) for p in m._dynamics.parameters()}
 params=[p for g in ag.optim.param_groups[1:] for p in g['params'] if id(p) not in old]
 m._dynamics=Dynamics(m._dynamics).to(d)
 ev=Event(readout).to(d)
 rest=params+list(m._dynamics.parameters())+list(ev.parameters())
 p0=list(head.parameters());p1=list(ec.parameters());p=p0+p1
 assert len(set(p+rest))==len(p)+len(rest)
 ag.optim=torch.optim.Adam(rest,lr=.0003,fused=True)
 ag.pi_optim=torch.optim.Adam([dict(params=p0,lr=.00025),dict(params=p1,lr=.00003)],fused=True)
 return pi,ev
@torch.no_grad()
def snapshot(k,ag,pi,ev):
 actor=copy.deepcopy(pi).cpu().eval().requires_grad_(False)
 ar=dict(run=RUN,k=k,model=actor,hash=digest(actor))
 atom(J/f'actors/{k}.pt',ar)
 m=copy.deepcopy(ag.model._dynamics).cpu().eval().requires_grad_(False)
 event=copy.deepcopy(ev).cpu().eval().requires_grad_(False)
 atom(J/'state'/'proposal.pt',dict(k=k,run=RUN,dyn=m,read=event))
 return ar['hash']
