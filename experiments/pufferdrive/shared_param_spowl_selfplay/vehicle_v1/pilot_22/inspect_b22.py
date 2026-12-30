"""Side replay only through the first uncommitted vector. Fail before any possible optimizer save."""
import train,torch,os
from pilot22 import Extra,root,norm,delta,host
from proof import flat
act=Extra.policy
read=Extra.readenc
def tap(self,p):
 f=read(self,p)
 if self.k==102016 and not torch.is_grad_enabled():
  self.last_p=p
  print('PRE',self.net.training,float(f.norm()),float((read(self,p)-f).abs().max()),float((self.read_real_raw()-read(self,self.enc)).abs().max()))
 return f
def peek(self,optim,args,kwargs):
 if self.k==102016:
  with torch.no_grad():
   real=self.real()
   same=self.readenc(self.enc).tanh()
   nocopy=read(self,self.old).tanh()
   act_now=read(self,[p.detach().clone() for p in self.enc]).tanh()
   print('COMPARE',self.net.training,'exact',delta(self.old,self.enc),'max',float((flat(self.old)-flat(self.enc)).abs().max()))
   for name,a in [('real',real),('func',same),('replay',nocopy),('clone',act_now),('again',self.real())]:
    print(name,'vs preview',float((a-self.eexpected).abs().max()),'vs current',float((a-real).abs().max()))
   print('different weights',[(n,float((x-y).norm())) for x,y,n in zip(self.old,self.enc,self.names) if not torch.equal(x,y)])
   torch.save(dict(enc=self.net._encoder.state_dict(),pi=self.net._pi.state_dict(),x=self.ex,old=self.old,actual=real,expected=self.eexpected),root/'evidence/compareFail.pt')
   print('layout',[(n,p.stride(),p.data_ptr()%256,p.storage_offset(),p.requires_grad) for n,p in zip(self.names,self.enc)])
   for key,p in [('require',[v.detach().requires_grad_() for v in self.old]),('parameter',[torch.nn.Parameter(v) for v in self.old]),('detach',[v.detach() for v in self.enc])]:
    print('test',key,float((read(self,p).tanh()-real).abs().max()))
   for i,n in enumerate(self.names):
    p=list(self.old);p[i]=self.enc[i]
    d=float((read(self,p).tanh()-real).abs().max())
    if d!=float((real-self.eexpected).abs().max()):print('sensitive',n,d)
   print('caps',float(self.escale),self.row['protect']['tests'])
   raise SystemExit(0)
 return act(self,optim,args,kwargs)
pre=Extra.preview
def look(self,opt):
 pre(self,opt)
 if self.k==102016:self.old=self.last_p
Extra.read_real_raw=lambda self:self.net._pi(self.net.encode(self.ex,None))[:,:2]
Extra.readenc=tap;Extra.policy=peek;Extra.preview=look
assert (root/'E/pilot_01/D/logs/last_boundary.json').is_file()
assert __import__('json').loads((root/'E/pilot_01/D/logs/last_boundary.json').read_text())['step']==102000
train.run('D',120000)
