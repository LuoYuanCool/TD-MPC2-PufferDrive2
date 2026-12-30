"""CPU unit checks only, no training."""
from pilot33_core import *
from torch import nn
import json
torch.manual_seed(33)
torch.set_num_threads(1)
u=torch.tensor([[-12.,12.,.1,0.]],requires_grad=True)
ref=torch.tensor([[1.,-1.,.12,.15]])
g,=torch.autograd.grad(action_kl(u,ref).sum(),u)
torch.testing.assert_close(g,u.detach().tanh()-ref)
b=point_band(u,ref,.2)
g,=torch.autograd.grad(b.sum(),u)
assert g[0,0]<-1.7 and g[0,1]>1.7 and g[0,2:].abs().sum()==0
u=(torch.randn(90,24,dtype=torch.float64)*1.7).requires_grad_()
w=F.normalize(torch.randn_like(u),p=1.,dim=1)
a=torch.rand(90,dtype=u.dtype)*1.6-.8
lo=a-.09;hi=a+.09
L,y,err=linear_band(u,w,lo,hi,44)
assert err.max()<1e-8
g,=torch.autograd.grad(L.sum(),u)
torch.testing.assert_close(g,u.detach().tanh()-y)
d=torch.randn_like(u);eps=1.e-5
fd=(linear_band(u+eps*d,w,lo,hi,44)[0]-linear_band(u-eps*d,w,lo,hi,44)[0])/(2*eps)
diff=(fd-(g*d).sum(1)).abs().max().item()
assert diff<1.e-6
base=torch.zeros(5,6,2);r=base.clone();r[:,:,1]=torch.tensor([.4,.25,-.3,-.25,.1,.02])
v=torch.ones_like(base,dtype=torch.bool)
c=base.clone().requires_grad_();p=torch.atanh(r).requires_grad_()
L,info=response_band(c,p,base,r,v);assert L.sum()==0
p=(-12*r.sign()).requires_grad_()
L,info=response_band(c,p,base,r,v);assert L.min()>0
gc,gp=torch.autograd.grad(L.sum(),(c,p))
assert (gp*r).sum()<0 and (gc*r).sum()>0 and gp[:,:,0].abs().max()==0
assert info['error'].max()<2.e-5
zero,stats=response_band(c,p,base,r,v&False);assert zero.sum()==0 and not stats['used'].any()
same,stats=response_band(c,p,base,base,v);assert same.sum()==0
head=nn.Linear(11,4).requires_grad_(False)
p0=torch.randn(9,4,requires_grad=True);z=[torch.randn(9,7,requires_grad=True) for _ in range(4)]
wm=wm_readout_loss(head,p0,*z,torch.ones(9));wm.backward()
assert all(t.grad is not None and t.grad.norm()>0 for t in z[:2])
assert all(t.grad is None for t in z[2:]+[p0]) and head.weight.grad is None
q=cap([torch.tensor([6.,8.])],[torch.tensor([0.,2.])],.1);torch.testing.assert_close(q[0].norm(),torch.tensor(.2))
# Verify matching a temporal mean does not match a reversed control response.
ll,_=response_band(c,torch.atanh(r.flip(1)),base,r,v)
assert ll.min()>0
print(json.dumps(dict(test='PASS',torch_version=torch.__version__,device='cpu',finite_difference_max_error=diff,projection_fp64_max_error=float(err.max()),reversed_saturated_response_grad=float(gp.norm()),wm_input_grad=float(z[0].grad.norm()),reversed_time_loss=float(ll.detach().mean()))))
