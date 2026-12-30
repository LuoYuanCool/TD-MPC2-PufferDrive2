from loss29 import paired_behavior
import torch
from operators29 import test
test()
u=torch.zeros(1,2,2,dtype=torch.float64,requires_grad=True)
y=torch.tensor([[[.4,0],[.2,0]]],dtype=u.dtype,requires_grad=True)
mask=torch.tensor([[[1,0],[1,0]]],dtype=u.dtype)
p,h=paired_behavior(u,y,mask,mask[:,:1])
g,t=torch.autograd.grad(p+.5*h,(u,y),allow_unused=True)
assert t is None and not torch.cuda.is_initialized()
torch.testing.assert_close(g,torch.tensor([[[-.225,0],[-.075,0]]],dtype=u.dtype))
print("PASS actual loss29",g)
