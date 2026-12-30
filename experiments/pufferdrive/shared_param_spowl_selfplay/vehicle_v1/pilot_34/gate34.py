"""Training-only comparisons. run by a CPU worker with immutable candidate A."""
from sim34 import *
from calibrate34 import offset,choose34
def compare(s):
    root=J/f'gates/{s}'
    a=load(root.with_suffix('.request'));assert (a['run'],a['s'])==(RUN,s)
    pi=a['pi'];assert digest(pi)==a['base']
    maps=a['maps'];assert len(set(maps))==32 and set(maps)<=pool
    raw=[];cost=[];versions=[]
    with torch.inference_mode():
        y=pi(a['x']).tanh()
        for i in range(3 if a['c'] else 1):
            actor=copy.deepcopy(pi);offset(actor,i,a['c'])
            versions.append(digest(actor))
            cost.append(float((actor(a['x']).tanh()-y)[:,0].abs().mean()))
            sim=Sim({'C':actor})
            runs=list(sim.drive([job(m) for m in maps]))
            raw.append([dict(m=r['m'],ids=r['ids'].tolist(),y=r['y'].tolist(),T=r['T'].tolist()) for r in runs])
    if len(raw)==1:raw*=3;versions*=3;cost*=3
    assert all((r['m'],r['ids'])==(q['m'],q['ids']) for group in raw[1:] for r,q in zip(raw[0],group))
    Y=np.asarray([sum((z['y'] for z in v),[]) for v in raw])
    ok=Y==0;I=(Y==1)|(Y==2);S=ok.sum(-1)
    scores=[]
    for i in range(3):
        scores.append(dict(ok=int(S[i]),collision=int((Y[i]==1).sum()),offroad=int((Y[i]==2).sum()),timeout=int((Y[i]==3).sum()),
           gained=int((ok[i]&~ok[0]).sum()),lost=int((~ok[i]&ok[0]).sum()),deltaS=int(S[i]-S[0]),deltaI=int(I[i].sum()-I[0].sum()),cost=cost[i]))
    result=dict(run=RUN,s=s,signature=a['signature'],versions=versions,scores=scores,win=choose34(scores),
        real=96 if a['c'] else 32,vehicles=int(Y.shape[1]),raw=raw)
    atom(root.with_suffix('.result'),result,True)
if __name__=='__main__':compare(int(sys.argv[1]))
