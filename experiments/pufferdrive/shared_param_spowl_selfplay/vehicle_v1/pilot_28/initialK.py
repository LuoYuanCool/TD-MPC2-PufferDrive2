"""Add only genuine autonomous initial successes, no train gradients or old records."""
from sim28 import *
f=J/'packets/0.pt';q=load(f);h=load(J/'packets/0.hist');log=json.loads((J/'packets/0.json').read_text())
assert not q['old'] and not (J/'state/latest.json').exists()
d=Driver(0)
ids=sorted(pool-set(h),key=lambda m:initial(HOME/'maps',m)['initial_distance'])[:48]
rs=d.drive([free(m) for m in ids]);works=[r for r in rs if r['y']==0]
stress=[];ts=[]
for r in works:
 r.update(group='K',origin=0,begin=0);q['old'].append(r)
 h[r['m']]=dict(ok=True,ever=True,lost=False,pending=None,streak=1,last=0,visit=0,prev=r['a'].copy())
 for i in range(4):
    t=max(0,r['T']//3-1)
    v=np.zeros((90,2),'f');v[t,i//2]=[.1,.02][i//2]*(1 if i%2 else -1)
    stress.append((r['m'],None,None,v));ts.append(t)
for r,t in zip(d.drive(stress),ts):
 if r['y']==0 and r['T']>t+1 and abs(r['a'][t]-r['p'][t]).max()>1e-6:
    r.update(group='K',origin=0,begin=t+1,stress=True);q['old'].append(r)
log.update(supplement_counts=np.bincount([r['y'] for r in rs],minlength=4).tolist(),supplement_calls=d.count,supplement_K=len(works),supplement_recover=len(q['old'])-len(works),supplement_ids=ids)
print({k:v for k,v in log.items() if k.startswith('supplement')})
atom(J/'packets/0.hist',h);atom(f,q);atom(J/'packets/0.json',log,True)
