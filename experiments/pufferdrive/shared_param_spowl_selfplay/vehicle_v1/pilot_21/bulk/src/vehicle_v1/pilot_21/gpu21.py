"""Test the FP32 GPU solver and the NumPy reference on the stored preflight batch."""
import numpy as np,torch,math,json
from pathlib import Path
from joint_readout import joint,logits
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32=False
inp=np.load('Twin/data/first_guard.npz')
H,W,i,t,p,g,v,b=[inp[k] for k in 'HWitpgvb']
def gpu(H,W,i,t,p,g,v,b,weight,skip):
 d=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float32)
 x=d(H);w=d(W);s=x.norm(dim=1).quantile(.5).clamp_min(1.)
 X=x/s
 G=X@X.T
 u=x@w.T
 q=lambda x:torch.atanh(d(x).clamp(-.999,.999))
 a=q(g);delta=q(v)-a
 n=delta/delta.norm(dim=1,keepdim=True)
 offset=((u[p]-a)*n).sum(1)-.25*delta.norm(dim=1)
 target=(q(t)-u[i]).clamp(-.15,.15)
 target[:,skip]=0
 wi=weight;wp=4/len(p);wb=.25/len(b)
 lips=.1+wi*G.diag()[i].sum()+wp*G.diag()[p].sum()+wb*G.diag()[b].sum()
 C=Y=torch.zeros_like(u);q0=1.
 for it in range(250):
  z=G@Y;grad=.1*Y
  grad[i]+=wi*(z[i]-target)
  grad[p]+=wp*n*torch.relu(offset+(z[p]*n).sum(1))[:,None]
  grad[b]+=wb*z[b]
  N=Y-grad/lips
  N=N*(.25/(N*(G@N)).sum().clamp_min(1.e-24).sqrt()).clamp(max=1.)
  q1=(1+math.sqrt(1+4*q0*q0))/2
  Y=N+(q0-1)/q1*(N-C)
  C,q0=N,q1
 return (w+C.T@X/s).cpu().numpy()
kw=dict(entry_weight=float(inp['coeff']),skip=inp['invalid'])
a,m=joint(H,W,i,t,p,g,v,b,**kw)
u=gpu(H,W,i,t,p,g,v,b,kw['entry_weight'],kw['skip'])
err=float(np.max(np.abs(H@(u-a).T)))
assert err<1e-4
# Isolated perturbation of the same real witness. No optimizer or live network in this process.
j=0
q=logits(g)[j];delta=logits(v)[j]-q;h=H[p[j]].astype(float)
Z=W.astype(float)+np.outer(q+.4*delta-h@W.T,h)/(h@h)
z,d0=joint(H,Z,[],[],p,g,v,b,old_weight=0)
y,d1=joint(H,Z,[],[],p,g,v,b)
dd=float(h@(z-y).T@delta)
combined=dict(projection=dd,before=d1['before'],after=d1['after'])
alone=lambda wt:joint(H,Z,[],[],p[:1],g[:1],v[:1],b,old_weight=wt)
z,d0=alone(0);y,d1=alone(4)
dd=float(h@(z-y).T@delta)
assert dd>0 and d1['after']<d1['before']
r=dict(combined=combined,fp32_error=err,radius=m['norm'],controlled_relief=dd,source='isolated_only',applied_to_training=False)
Path('evidence/solver.json').write_text(json.dumps(r,indent=2))
print('GPU_OK',r)
