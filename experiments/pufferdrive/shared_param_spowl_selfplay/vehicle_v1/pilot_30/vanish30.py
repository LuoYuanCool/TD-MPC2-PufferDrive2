"""No extra rollout. Isolate action saturation from a broken temporal derivative on stored roots."""
import sim30
from net30 import *
from segment30 import roll,derivative
from collections import Counter
import numpy as np,sys
def diagnose(k):
    actor,d=get_actor(k)
    f=load(J/f'snap/f{k}.pt')
    assert f['run']==RUN and f['k']==k
    dyn=f['model'];dyn.requires_grad_(False)
    ref=load(J/'packet/0.pt')['teach'][0]
    obs=torch.tensor(np.stack([ref['x'][ref['desc'].index((r['idx'],r['t'])):][:4] for r in ref['windows']]))
    def check(x):
        loss,h,e,acts,tape=roll(actor,dyn,x,None,'P')
        cr=derivative(h[:,2],acts[0]);g=torch.autograd.grad(loss.mean(),list(actor.head.parameters()))
        return dict(grad=float(torch.cat([v.flatten() for v in g]).norm()),cross=float(cr.norm()),zero_tanh=int((acts[0].abs()==1).sum()))
    report=dict(k=k,actor=d,initial_N=check(obs))
    path=J/f'packet/raw_{k}.pt'
    if path.exists():
        trajectories=load(path)
        c=[r for r in trajectories if r['category']=='center']
        x=torch.from_numpy(np.concatenate([r['x'] for r in c]))
        with torch.no_grad():mu=torch.cat([actor(xx) for xx in x.split(48)])
        report.update(n=len(c),frames=len(x),outcomes=Counter(r['y'] for r in c),
          exact=(mu.tanh().abs()==1).float().mean(0).tolist(),sat99=(mu.tanh().abs()>=.99).float().mean(0).tolist(),
          logits=torch.quantile(mu,torch.tensor([0.,.1,.5,.9,1.]),dim=0).tolist())
        teach=load(J/f'packet/{k}.pt')['teach']
        wins=[r for r in teach if r['windows']]
        if wins:
            v=torch.tensor(np.stack([trajectories[q['idx']]['x'][q['t']:q['t']+4] for r in wins for q in r['windows'][:1]]))
            report['current']=check(v)
    report['fp64_N']=None
    actor.double();dyn.double()
    report['fp64_N']=check(obs.double())
    atom(J/f'proof/saturation_{k}.json',report,True)
    print(report)
if __name__=='__main__':
    for v in sys.argv[1:]:diagnose(int(v))
