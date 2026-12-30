from net34 import *
from clock34 import tick,early
import subprocess
def choose34(scores):
    eligible=[i for i,q in enumerate(scores) if q['deltaS']>0 and q['deltaS']>q['deltaI']]
    def score(i):
        q=scores[i];return q['deltaS']-q['deltaI'],q['deltaS'],-q['cost'],-i
    return max(eligible,key=score) if eligible else 0
@torch.no_grad()
def offset(pi,i,c):
    if i:pi.head.K[516 if i==1 else 512,0].add_(i*c)
@torch.no_grad()
def gate(pi,bank,row):
    s=row['step'];d=row['drift_d']
    c=max(-.35,min(.35,d))-d
    tx=bank.mem['gate'];extra=early(s,d,tx['used'])
    row.update(gate_decision=0,gate_accept=0,extra_gate=0,proposal=c,post_d=d,gate_action=0.,gate_rolls=0)
    if not (tick(s).fixed_gate or extra):return
    assert not any(h['s']==s for h in tx['decisions'])
    version=digest(pi);mv=bank.d['gates'][0:32] if s%1000 else bank.d['gates'][32:]
    assert set(mv).isdisjoint(m for m,i,t in bank.drift['keys'])
    sig=hashlib.sha256(json.dumps([RUN,s,bank.sha,version,d,c,mv]).encode()).hexdigest()
    root=J/f'gates/{s}';request=root.with_suffix('.request');result=root.with_suffix('.result')
    if not result.exists():
        if s==1 or c:
            atom(request,dict(run=RUN,s=s,signature=sig,maps=mv,pi=copy.deepcopy(pi).eval().cpu(),x=bank.drift['x'],base=version,c=c))
            status('train',s-1,'comparing',pending=s,drift=d,c=c)
            with (J/'logs/gate.log').open('a') as f:
                subprocess.run(['bash','cmd34.sh','gate34.py',str(s)],cwd=HOME,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),
                     stdout=f,stderr=subprocess.STDOUT,check=True)
        else:
            atom(result,dict(run=RUN,s=s,signature=sig,win=0,real=0,versions=[version]*3,scores=[],vehicles=0),True)
    z=json.loads(result.read_text())
    assert (z['run'],z['s'],z['signature'])==(RUN,s,sig)
    i=z['win'];base=pi(bank.dx);offset(pi,i,c)
    applied=digest(pi);assert applied==z['versions'][i] and (applied!=version)==bool(i)
    now=pi(bank.dx);act=(now.tanh()-base.tanh()).abs().mean(0).tolist()
    assert act[1]==0
    residual=float(torch.quantile(now[:,0]-bank.du[:,0],.5))
    if i:bank.mem['cumulative'][i-1]+=i*c
    record=dict(run=RUN,s=s,extra=extra,signature=sig,refs=bank.drift['keys'],maps=mv,base=version,final=applied,d=d,c=c,post=residual,action=act,
        scores=z['scores'],win=i,identical=not c,real=z['real'],vehicles=z['vehicles'],written=bool(i),cumulative=list(bank.mem['cumulative']))
    tx['decisions'].append(record)
    if extra or s==1:tx['used']=True
    atom(root.with_suffix('.json'),record,True)
    log('gates.jsonl',record)
    if request.exists():request.unlink()
    row.update(gate_decision=1,gate_accept=int(i>0),extra_gate=extra,win=i,post_d=residual,gate_action=act[0],gate_rolls=z['real'])
