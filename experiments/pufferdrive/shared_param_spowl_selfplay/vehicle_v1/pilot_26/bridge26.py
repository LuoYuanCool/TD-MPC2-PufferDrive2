"""Only valid pre-terminal, same-life, unassisted transitions enter the fit."""
from base26 import *
from core26 import fit_delta,control_next
class Bridge:
 def __init__(self,ag,st):
    self.ag=ag;d=ag.device
    self.M=torch.zeros(512,512,device=d);self.b=torch.zeros(512,device=d);self.version=0
    if st:
        self.M.copy_(st['M']);self.b.copy_(st['b']);self.version=st['version']
    ag.bridge=self
    q=get(root/'packets/watch.pt');assert set(q)==roster()[1]
    parts=[]
    for m,r in q.items():
        ii=np.arange(0,r['T']-1,4)
        parts.extend([(r['x'][i],r['a'][i],r['x'][i+1]) for i in ii])
    self.test=[torch.tensor(np.stack(a),device=d) for a in zip(*parts)]
    self.watch=self.test[0][:64]
 def state(self):return dict(M=self.M,b=self.b,version=self.version,following=self.version+64 if self.version else 1)
 @torch.no_grad()
 def fit(self,rep,s,exclude,col):
    f=rep._buffer._storage._storage;d=f['episode'].device
    n=rep.total_rows;cap=rep.capacity
    allowed=torch.ones(10000,dtype=torch.bool,device=d);allowed[list(exclude)]=False
    ix=torch.arange(max(0,n-cap),n-1,device=d);i=ix%cap;j=(ix+1)%cap
    good=allowed[f['map_id'][i].long()]&(f['episode'][i]==f['episode'][j])&(f['map_id'][i]==f['map_id'][j])
    good&=f['clean'][j].bool()&~f['terminated'][j].bool()&~f['truncated'][j].bool()&~f['time_limit'][j].bool()
    good&=(f['collection_world_step'][j]-f['collection_world_step'][i]==16)
    if hasattr(col,'ring'):
        flags=torch.as_tensor(col.ring.mark,device=d)
        good&=((flags[j]&8)==0)&((flags[i]&8)==0)
    usable=ix[good].cpu().numpy();g=rng(s,0,26)
    recent=usable[usable>=n-rep.recent_rows]
    assert len(usable)>=4096 and len(recent)>=2048,(s,len(usable),len(recent))
    first=g.choice(recent,2048,replace=False);second=g.choice(usable[~np.isin(usable,first)],2048,replace=False)
    sample=np.r_[first,second];i=torch.as_tensor(sample%cap,device=d);j=(i+1)%cap
    obs=lambda index:torch.cat([f[k][index] for k in ('obs','condition','task_clock')],-1).to(self.ag.device)
    x,x1=obs(i),obs(j);a=f['action'][j].to(self.ag.device)
    assert torch.isfinite(a).all() and (a.abs()<=1).all() and ((x[:,-2]-x1[:,-2])*90-1).abs().max()<1e-4
    ag=self.ag
    def states(x,a,nxt):
        w=ag.model.encode(x,None);p=ag.model.next(w,a,None)
        return w,p,ag.ec['state'](x),ag.ec['state'](nxt)
    w,p,c,y=states(x,a,x1)
    m,b=fit_delta(w,p,c,y,torch.ones(len(x),device=x.device,dtype=torch.bool))
    self.M.copy_(m);self.b.copy_(b);self.version=s
    X=(p-w)[:,:512].double();X-=X.mean(0);gram=X.T@X
    ridge=.01*gram.diag().mean().clamp_min(1e-12);gram.diagonal().add_(ridge)
    cond=torch.linalg.matrix_norm(gram,ord=float('inf'))*torch.linalg.matrix_norm(torch.linalg.inv(gram),ord=float('inf'))
    def quality(w,p,c,y):
        pred=control_next(c,w,p,self.M,self.b)
        rms=(pred[:,:512]-y[:,:512]).square().mean().sqrt()
        ref=ag.model._pi(y)[:,:2].tanh();a=ag.model._pi(pred)[:,:2].tanh()
        return dict(rms=float(rms),mae=(a-ref).abs().mean(0).tolist(),opposite=float((a[:,0]*ref[:,0]<-.81).float().mean()))
    maps=f['map_id'][i].unique().tolist();age=s-1+10000-f['collection_world_step'][j]
    assert not set(maps)&exclude and age.min()>=-16
    return dict(s=s,total=len(usable),recent=len(recent),n=len(sample),unique=len(set(sample)),maps=maps,
        sample=sample.tolist(),age=[int(age.min()),float(age.float().mean()),int(age.max())],ridge=float(ridge),cond_inf=float(cond),
        train=quality(w,p,c,y),watch=quality(*states(*self.test)),M_norm=float(m.norm()),b_norm=float(b.norm()))
