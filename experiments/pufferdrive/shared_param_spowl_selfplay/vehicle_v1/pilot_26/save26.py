from runtime26 import *
import shutil
KEEP={0,16,32,256,1000,5000,10000,50000,100000,140000,200000,250000,300000,310000,330000,350000}
dest=root/'restore'
def from_file(n):
 name=('seed0' if n==0 else str(n))+'.pt';p=dest/name
 c=root/'checkcache'/name
 if n==16 and c.is_file() and sha(c)==rd(dest/'16.json')['hash']:return c
 if n==0 and c.is_file() and sha(c)==rd(root/'proof/zero.json')['hash']:return c
 return p
def latest():
 if (dest/'latest.json').exists():
    t=rd(dest/'latest.json');assert t['run']==RUN
    p=from_file(t['s']) if t['s'] else dest/'0.pt'
    if p.stat().st_size!=t['size'] or sha(p)!=t['hash']:raise RuntimeError(('invalid latest',str(p)))
    return p
 return from_file(0)
class Sink:
 def __init__(self,f):self.f=f;self.h=hashlib.sha256()
 def write(self,b):
    self.h.update(b);return self.f.write(b)
 def flush(self):self.f.flush()
def checkpoint(o,reason):
 s=o.k;r=o.rep.save_state()
 assert s==int(o.ag.model.actor_update_count)==o.l.online.updates==o.l.pid.total['n']==int(o.value.seq)
 assert s==0 or o.bridge.version==(s-1)//64*64+1
 for opt in [o.ag.optim,o.ag.pi_optim]:
    assert all(int(v['step'])==s for v in opt.state.values())
 for f in o.logs.values():f.flush()
 if s==0 or s in KEEP or s%10000==0 or r['total_rows']-o.anchor[1]>=r['capacity']:
    o.anchor=(str(s),r['total_rows'])
 else:
    r['anchor']=o.anchor
    ix=torch.arange(o.anchor[1],r['total_rows'])%r['capacity']
    r['fields']={n:a.index_select(0,ix) for n,a in r['fields'].items()}
 b=o.packet_version
 packet={f:sha(root/f'packets/{b}.{f}') for f in ['pt','auto.pt','solutions.pt','json']}
 if s==0:packet.update(initial=sha(root/'packets/initial.pt'),watch=sha(root/'packets/watch.pt'))
 obj=dict(run=RUN,arm=ARM,contract=sha(HOME/'contract.json'),gradient_updates=s,warm=o.warm,layout=o.layout,
    spec=spec_for(s),**state(o.ag,o.l),bridge=o.bridge.state(),value=o.value.state(),aux=o.aux,ema=o.ema,ema_count=max(0,s-330000),
    simulator=o.env.save(),collector=o.col.save(),assignment=o.col.assignment_state() if o.planner else None,
    replay=r,rng=base.rng_state(),offsets={k:v.tell() for k,v in o.logs.items()},vstep=o.vstep,
    data=o.data.cpu() if o.data is not None else None,packet=b,packet_hash=packet,history=o.history,version=o.source)
 path=dest/f'{s}.pt';temp=tmp(path)
 if path.exists():
    path.rename(dest/f'orphan-{s}-{time.time_ns()}.pt')
 with temp.open('wb') as h:
    sink=Sink(h);torch.save(obj,sink);sink.flush()
 test=get(temp)
 assert test['gradient_updates']==s and test['run']==RUN and set(test)==set(obj)
 temp.replace(path)
 meta=dict(run=RUN,s=s,stage=stage(max(1,s)),path=str(path.resolve()),size=path.stat().st_size,hash=sink.h.hexdigest(),
    anchor=o.anchor,packet=b,reason=reason,at=time.time(),version=o.source)
 prev=dest/'latest.json';old=dest/'previous.json'
 outdated=rd(old) if old.exists() else None
 if prev.exists():write(old,rd(prev))
 write(dest/f'{s}.json',meta);write(prev,meta)
 if outdated and outdated['s'] not in KEEP and outdated['s']%10000!=0 and str(outdated['s']) not in [o.anchor[0],rd(old)['anchor'][0]]:
    (dest/f"{outdated['s']}.pt").unlink(missing_ok=True)
 print('CHECKPOINT',s,meta['hash'],meta['size'],time.ctime(),flush=True)
 return meta
