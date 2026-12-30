"""A single C0-native trainable Actor. Frozen online model and readout. No optimizer step."""
from sampling27 import *
import copy
from torch import nn
from torch.func import jvp,functional_call

def vec(items):return torch.cat([i.reshape(-1) for i in items])
def norm(t):return float(t.norm())
def angle(x,y):
 u=x.reshape(-1).double();v=y.reshape(-1).double();n=u.norm()*v.norm()
 return float(torch.rad2deg(torch.acos((u@v/n).clamp(-1,1)))) if n>0 else None
def stats(g):
 n=g.norm(dim=1);j=int(n.argmax());s=g.sum(0);mid=g[n>0].chunk(2)
 return dict(norm=norm(s/len(g)),rows=n.tolist(),nonzero=int((n>0).sum()),max_index=j,
     max_fraction=float(n.max()/n.sum()) if n.sum()>0 else 0.,without_top_deg=angle(s,s-g[j]),
     halves_deg=angle(mid[0].sum(0),mid[1].sum(0)) if len(mid)>1 else None)

class Actor(nn.Module):
 def __init__(self,model):
    super().__init__();self._encoder=copy.deepcopy(model._encoder);self._pi=copy.deepcopy(model._pi)
    self.requires_grad_(True);self.eval()
 def forward(self,x):return self._pi(self._encoder['state'](x))[...,:2]
 def export(self):return graph(self.state_dict())

class Driver:
 def __init__(self):
    from pilot_model import create_agent,cv4,task_scores,safety_members,integrate
    from C_v11.readout import load_for_eval
    from common import math as tm
    os.chdir(H);cv4.base.enforce_strict_fp32(1,label='P27v3/solver')
    assert sha(WM)==init['inputs'][str(WM)] and sha(EMA)==init['inputs'][str(EMA)]
    saved=get(WM)
    ag,_,_=create_agent(saved['native_layout'],'D',1,False)
    self.ag=ag;self.dev=ag.device
    ag.model.load_state_dict(saved['model'],strict=True)
    ag.model.eval().requires_grad_(False)
    self.read=load_for_eval(saved['readout'],ag.device)
    self.goal=task_scores;self.safe=safety_members;self.integrate=integrate;self.tm=tm
    self.act=Actor(ag.model);self.act.load_state_dict(get(I/'parent.pt')['model'])
    self.names=list(dict(self.act.named_parameters()));self.par=list(self.act.parameters())
    self.d=sum(p.numel() for p in self.par)
    self.ec=sum(p.numel() for p in self.act._encoder.parameters())
    assert len(self.par)==38 and len(self.names)==38 and not ag.optim.state and not ag.pi_optim.state
    assert digest(self.act.export())==init['model']
    for k,x in ag.model.state_dict().items():
        if torch.is_tensor(x):assert torch.equal(x.cpu(),saved['model'][k]),k
    assert all(torch.equal(x.cpu(),saved['readout']['params'][k]) for k,x in self.read.state_dict().items())
    self.frozen=self.freeze_digest()
 def freeze_digest(self):
    assert not any(p.requires_grad or p.grad is not None for n in (self.ag.model,self.read) for p in n.parameters())
    return digest({k:v for n in (self.ag.model,self.read) for k,v in n.state_dict().items() if torch.is_tensor(v)})
 def load(self,st):
    self.act.load_state_dict(st);self.parent=st;self.theta=vec(self.par).detach()
    assert digest(self.act.export())==digest(st)
 def tensor(self,x):return torch.as_tensor(x,device=self.dev,dtype=torch.float32)
 def unpack(self,d):return dict(zip(self.names,[q.view_as(p) for p,q in zip(self.par,d.split([x.numel() for x in self.par]),strict=True)],strict=True))
 def candidate(self,step):
    assert torch.isfinite(step).all()
    st={**self.parent,**self.unpack((self.theta.double()+step.double()).float().cpu())}
    for k in ['_pi.2.bias','_pi.2.weight']:assert torch.equal(st[k][2:],self.parent[k][2:])
    return st
 def vjp(self,x,g,multi=False):
    return vec(torch.autograd.grad(x,self.par,grad_outputs=g,retain_graph=multi))
 def real(self,data,info,extra=False):
    # g_i in parameter coordinates before conditioning. Include negative feedback from K.
    G=self.theta.new_zeros(len(info),self.d);parts={};mx=0.
    for i,row in enumerate(info):
        segs=[x for x in data[i*16:i*16+16] if x['coef']!=0 or (x['w']==0 and bool(x['y']==0)!=row['K'])]
        if not segs:continue
        x=self.tensor(np.vstack([t['x'] for t in segs]));mu=self.act(x)
        dif=(mu.detach()-self.tensor(np.vstack([t['mu'] for t in segs]))).abs().max(0).values
        mx=max(mx,float(dif.max()))
        g=self.tensor(np.vstack([t['score']*t['coef'] for t in segs]))
        if extra:
            for n in ['S','extra','is']:
                def factor(t):
                    j=t['j']
                    if n=='S':return t['coef'] if j<4 else 0.
                    if n=='extra':return t['coef'] if j>=12 else 0.
                    return (.25/12)*(int(t['y']==0)-int(row['K']))*(t['w']-1)
                if any(factor(t)!=0 for t in segs):
                    parts.setdefault(n,{})[i]=self.vjp(mu,self.tensor(np.vstack([t['score']*factor(t) for t in segs])),True)
        G[i]=self.vjp(mu,g)
    assert torch.isfinite(G).all()
    return G,parts,mx

 def predict(self,z,a,full,diag=False):
    model=self.ag.model;steps=[];future=[];start=self.ag.before_deadline(z)
    for i in range(3):
        d,e=self.read(z,a);nxt=model.next(z,a,None)
        z=nxt if full else nxt.detach().requires_grad_(True)
        alive=self.ag.before_deadline(z)
        z=torch.where(alive,z,0.)
        a=model._pi(z)[:,:2].tanh();future.append(a)
        steps.append((d,e,alive))
    def tail():
        q=self.tm.two_hot_inv(model.Q(z,a,None,return_type='all'),self.ag.cfg).mean(0) if diag else 0.
        risk=self.safe(self.ag,z,a,detach=True)[0].mean(0) if diag else 0.
        return q,self.goal(self.ag,z,a)[0],risk
    d,t,p=self.integrate(steps,start,torch.ones_like(start),tail)
    return t,d,p,torch.stack(future,1)

 def model_rows(self,bases,F,diag):
    ix=np.flatnonzero(F);g=self.theta.new_zeros(len(F),self.d);stop=torch.zeros_like(g)
    roots=[];future=[];stats0=dict(F=len(ix),roots=0)
    if not len(ix):return g,stop,stats0
    for i in ix:
        a=bases[i];T=a['T']
        for t in np.linspace(0,T-1,min(T,8)).round().astype(int):
            roots.append((int(i),int(t)))
            for h in range(1,4):
                if t+h<T:future.append((len(roots)-1,h-1,a['mu'][t+h]))
    X=self.tensor(np.stack([bases[i]['x'][t] for i,t in roots]))
    assert (X[:,-2]>0).all()
    z=self.ag.model.encode(X,None);assert not z.requires_grad
    mu=self.act(X);a=mu.tanh()
    full,dr,risk,acts=self.predict(z,a,True,diag)
    short=self.predict(z,a,False)[0]
    assert torch.equal(full,short) and full.isfinite().all()
    ga,gm=torch.autograd.grad(full.sum(),(a,mu),retain_graph=True)
    st=torch.autograd.grad(short.sum(),mu,retain_graph=True)[0]
    stats0.update(roots=len(roots),indices=roots,forward_max=float((full-short).detach().abs().max()),
        score=float(full.detach().mean()),grad_action=norm(ga),grad_mu=norm(gm),stop_mu=norm(st),
        sat=(a.detach().abs()>=.999).float().mean(0).tolist(),per_axis=gm.norm(dim=0).tolist(),
        path_delta=norm(gm-st),mu_angle=angle(gm,st))
    if future:
        b,h,c=zip(*future);diff=acts.detach()[list(b),list(h)]-self.tensor(np.array(c)).tanh()
        stats0.update(future_n=len(b),future_mae=diff.abs().mean(0).tolist())
    if diag:
        for name,y in [('process',dr),('risk',-risk)]:
            t=torch.autograd.grad(y.sum(),mu,retain_graph=True)[0]
            stats0[name]=dict(norm=norm(t),angle=angle(gm,t))
    # Frozen rollout gradients are cotangents; only the real root network has trainable parameters.
    indexes=np.array([i for i,_ in roots])
    for i in ix:
        select=self.tensor(indexes==i)[:,None]
        g[i]=self.vjp(mu,gm*select/select.sum(),True)
        stop[i]=self.vjp(mu,st*select/select.sum(),True)
    assert torch.isfinite(g).all() and torch.isfinite(stop).all()
    stats0.update(full_stop_angle=angle(g.sum(0),stop.sum(0)),stop_norm=norm(stop),g_norm=norm(g))
    return g,stop,stats0

 @torch.no_grad()
 def jac(self,x,V):
    def run(t):return functional_call(self.act,self.unpack(t),(x,))
    return torch.stack([jvp(run,(self.theta,),(v,))[1] for v in V],-1)
 @torch.no_grad()
 def metric(self,bases,V):
    w=self.tensor(np.concatenate([np.full(a['T'],1/len(bases)/a['T']) for a in bases])).double()
    x=self.tensor(np.vstack([a['x'] for a in bases]))
    m=torch.zeros(len(V),len(V),device=self.dev,dtype=torch.float64)
    for a,b in zip(x.split(768),w.split(768)):
        d=self.jac(a,V).double();u=self.act(a).tanh().double()
        f=self.tensor(sig).double()**(-2)+((1-u*u)/self.tensor([.20,.04]).double())**2
        m+=torch.einsum('tad,ta,tak->dk',d,b[:,None]*f,d)
    return m.cpu().numpy()
 @torch.no_grad()
 def actions(self,x,st):
    ps={k:v.to(self.dev) for k,v in st.items()}
    return torch.cat([functional_call(self.act,ps,(v,)).tanh() for v in x.split(1024)])
