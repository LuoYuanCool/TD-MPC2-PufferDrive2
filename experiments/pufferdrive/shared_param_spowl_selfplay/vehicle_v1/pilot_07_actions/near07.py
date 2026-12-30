"""Repeat successful interventions and test local action sensitivity without ranking on outcome."""
import csv
import numpy as np
from roll07 import ROOT,cases,load,candidates,roll
data=cases()
def successes():
    with (ROOT/'scores.csv').open() as f:
        for r in csv.DictReader(f):
            if int(r['y']):continue
            m,t,h,j=map(int,(r['mid'],r['t'],r['h'],r['j']))
            seq=dict(candidates(data[m][1][t:],h))[j]
            yield (m,t,h,'single',j,seq)
    for width in [5,10]:
        with (ROOT/f'two{width}.csv').open() as f:
            for j,r in enumerate(csv.DictReader(f)):
                if int(r['y']):continue
                seq=np.array([[r['a1'],r['s1']],[r['a2'],r['s2']]],np.float32)
                yield (int(r['mid']),0,2*width,'two',j,np.repeat(seq,width,axis=0))

def neighborhood(seq):
    ds=np.array([[0.,0.],[.05,0.],[-.05,0.],[0.,.05],[0.,-.05]],np.float32)
    plans=np.clip(seq[None]+ds[:,None],-1,1)
    return [(i,x) for i,x in enumerate(plans) if not i or abs(x-seq).max()>1e-5]

ag,cfg,_=load('ema')
jobs=list(successes())
print('successes',len(jobs))
with (ROOT/'near.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['mid','t','h','stage','plan','delta','y','end'])
    for k in range(0,len(jobs),24):
        sub=jobs[k:k+24]
        group=[(m,t,h,neighborhood(seq)) for m,t,h,stage,j,seq in sub]
        out=roll(ag,cfg,group,data)
        n=0
        for (m,t,h,stage,j,seq),(_,_,_,pool) in zip(sub,group):
            for direction,x in pool:
                w.writerow([m,t,h,stage,j,direction,out['y'][n],out['end'][n]])
                n+=1
        f.flush()
        print(k,n,(out['y']==0).sum())
