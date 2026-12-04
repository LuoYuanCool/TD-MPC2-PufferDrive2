"""Fuse the frozen tensor operations for large candidate batches."""
import torch
from graybox import assemble,history_next

def kernels(agent,net):
    if hasattr(agent,'candidate_kernels'): return agent.candidate_kernels
    ph=agent.physical
    def p0(x,a): return ph.step(x,a)[:2]
    def step1(x,a,b,y,s):
        p,v,_=assemble(ph,x,a,b,y,s)
        valid=p[:,8:225].unflatten(-1,(31,7))[...,3]>1e-6
        past=history_next(b,y,s,x[:,8:225].unflatten(-1,(31,7))[...,6])
        return p,v,torch.where(valid[...,None],past,0.)
    def learn(x,past,valid,mover):
        return net(*ph.split(x),past,valid,mover)[:3]
    opts={'triton.cudagraphs':False}
    funcs=[torch.compile(f,dynamic=False,options=opts) for f in (p0,step1,learn,ph.costs)]
    agent.candidate_kernels=funcs
    return funcs

