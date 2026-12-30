"""Materialize the isolated F pre-Adam point. No Actor step and no training state commits."""
import os,sys,json,hashlib,fcntl
from pathlib import Path
import train
from train_optim import check_equal
from pilot22 import *
import pilot22
lock=(root/'logs/prepare.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert os.environ['ARM']=='P0' and os.environ['MODE']=='D' and not (root/'evidence/point.json').exists()
assert train.route_spec('D')['parallel_envs']==16
class EndPreview(Exception): pass
class Preview(Extra):
 def __init__(self,learner,replay,saved,out):
  assert saved['replay']['total_rows']==499540 and saved['extra20']['count']['ranking']==1600
  assert saved['extra20']['last']==99961 and saved['gradient_updates']==100000
  assert saved['offsets']==json.loads((root/'evidence/parent.json').read_text())['offsets']
  super().__init__(learner,replay,saved,out)
 @torch.enable_grad()
 def policy(self,optim,args,kwargs):
  assert self.k==100000 and self.id=='F' and not self.e and not self.u
  super().policy(optim,args,kwargs)
  pre=torch.load(root/'evidence/pre.pt',map_location='cpu',mmap=True,weights_only=False)
  inputs=dict(self.sample,pi=self.pshadow.p,pm=self.pshadow.state,pg=self.pg,pfull=self.pfull,sep=self.sep,z=self.z,target=self.rescue[1],base=self.base,ce=self.buf,rk=torch._foreach_mul(self.rb,self.scale),full=self.total,task_after=vector(self.params))
  for key,v in inputs.items():check_equal(v,pre[key],key)
  ref=pre['row'];assert self.row['ids']==ref['ids'] and self.row['sha']==ref['sha']
  assert all(int(s['step'])==100000 for s in self.pshadow.state)
  assert Path(root/'P0/pilot_01/D/logs/samples.jsonl').read_text().splitlines()[0]==Path(root/'evidence/Fsamples.jsonl').read_text().splitlines()[0]
  rank=self.shadow.measure(self.total,torch._foreach_add(self.base,self.buf),100001)[0]
  ce=self.shadow.measure(self.total,torch._foreach_add(self.base,inputs['rk']),100001)[0]
  assert abs(rank-ref['impact'])<1.e-9 and abs(ce-ref['ce_effect'])<1.e-9
  trace={k:v.detach().cpu() for k,v in self.net.state_dict().items() if k.startswith(('_encoder.','_pi.'))}
  state=dict(model=trace,base=self.pg,keep=self.parts['pi'],F=self.pfull,optim=optim.state_dict(),target=self.rescue[1],z=self.z,k=100000)
  torch.save(state,root/'bulk/point.tmp')
  (root/'bulk/point.tmp').replace(root/'bulk/point.pt')
  rec=dict(step=100001,simulation_only=True,submitted=0,exact=list(inputs),ids=self.row['ids'],sha=self.row['sha'],rank=rank,ce=ce,pid=ref['pid'],parallel=16,actor_adam_step=100000,model_post_wm=digest(trace),modules={m:sys.modules[m].__file__ for m in sys.modules if m.endswith(('C_v12.learner','C_v11.imagination','world_model','pilot_model'))})
  write(root/'evidence/point.json',rec)
  print('F_MATCH',rec)
  raise EndPreview
pilot22.Extra=Preview
try:train.run('D',100016)
except EndPreview:print('P0 only, closed scratch copy')
else:raise RuntimeError('missing actor preview')
