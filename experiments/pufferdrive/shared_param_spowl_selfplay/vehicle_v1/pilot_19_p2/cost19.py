import json,sys
from pathlib import Path
import numpy as np
from locate import root,base
from cohorts17 import read,write
tables=root/'tables'
tables.mkdir(exist_ok=True)
readj=lambda p:json.loads(p.read_text())
stages=readj(root/'manifest.json')['chain']
dev=set(readj(root/'split.json')['dev'])
held=set(readj(root/'split.json')['diagnostic'])
timing=[];supply=[];branch=[]
init=(root/'initial.pt').stat().st_mtime-(root/'split.json').stat().st_mtime
for a in ['H','B0','B1','C0','C1']:
    wall=train=io=0.
    exposure=set()
    extra=0 if a=='H' else init
    add={}
    if a.startswith('C'):
        for i in (10000,20000,30000,40000):
            p=root/'branches'/('shared' if i==10000 else a)/f'{i}.json'
            info=readj(p)
            add[i]=info['seconds']
            labels=read(p.with_suffix('.csv'))
            Y=np.array([int(v['y']) for v in labels]).reshape(-1,3)
            T=np.array([int(v['end'])-int(v['t']) for v in labels]).reshape(-1,3)
            V=T>3
            mask=V[:,:1]&V[:,1:]
            flips=(Y[:,0:1]==0)^(Y[:,1:]==0)
            branch.append(dict(arm=a,k=i,seconds=add[i],missing=info['missing'],steps=info['steps'],used=int(V.any(1).sum()),
                early=int(((T>0)&~V).sum()),safe0=int(((Y[:,0]==0)&(T[:,0]>0)).sum()),safe1=int(((Y[:,1]==0)&(T[:,1]>0)).sum()),
                safe2=int(((Y[:,2]==0)&(T[:,2]>0)).sum()),pairs=int(mask.sum()),flip=int((mask&flips).sum()),
                maps_flip=int((mask&flips).any(1).sum()),all_flip=int((flips&(T[:,0:1]>0)).sum())))
    for stage in stages:
        d=base(a)/stage/'logs'
        if not (d/'training.jsonl').exists():continue
        j=[json.loads(l) for l in (d/'training.jsonl').open()]
        if (d/'milestones.jsonl').is_file():
            j+=[json.loads(l) for l in (d/'milestones.jsonl').open() if 'gradient_updates' in l]
        if (d/'complete.json').exists():j.append(readj(d/'complete.json'))
        timeline={int(r['gradient_updates']):r for r in j if 'wall_seconds' in r}
        for k in sorted(timeline):
            file=root/'dev'/a/f'{k}.json'
            if not file.is_file():continue
            s=timeline[k]
            seconds=extra+sum(t for i,t in add.items() if k>i)
            c=readj(file)['counts']
            timing.append(dict(a=a,k=k,stage=stage,compute=train+s['train_seconds'],wall=wall+s['wall_seconds'],
                io=io+s['checkpoint_seconds'],sample=seconds,budget=wall+s['wall_seconds']+seconds,
                safe=c[0],acc=c[1]+c[2],timeout=c[3]))
        done=j[-1]
        wall+=done['wall_seconds'];train+=done['train_seconds'];io+=done['checkpoint_seconds']
        if a=='H':continue
        exposure.update(json.loads(l)['map_id'] for l in (d/'episodes.jsonl').open())
        x=[json.loads(l) for l in (d/'aux.jsonl').open()]
        assert all(not (set(row['mids'])&(dev|held)) for row in x)
        age=[v for r in x for v in r['ages']]
        c=[v for v in x if v.get('cmaps')]
        b=[r for r in x if r['nt']]
        assert all(len(l['cmaps'])<=16 for l in c) and all(r['nt']<=16 for r in b)
        assert not set([v for r in c for v in r['cmaps']])&(dev|held)
        supply.append(dict(a=a,stage=stage,first=x[0]['step'],last=x[-1]['step'],active=len(x),b=len(b),
            graph=sum(r['graph'] for r in x),traj=sum(r['nt'] for r in b),windows=len(age),planned=sum(v>0 for r in b for v in r['planner_calls']),
            age50=float(np.median(age)),age95=float(np.percentile(age,95)),ageMax=max(age),mids=len(set(v for r in b for v in r['mids'])),
            grad50=float(np.median([r['grad'] for r in x])),gradMax=max(r['grad'] for r in x),clipped=sum(r['grad']>r['clipped'] for r in x),
            loss50=float(np.median([r['loss'] for r in x])),c=len(c),ce=sum(r['ce'] for r in c),flip=sum(r['flip'] for r in c),
            same=sum(r['same'] for r in c),delta_grad=sum(r['g_delta'] for r in c),ce_grad=sum(r['g_ce'] for r in c),
            nz=sum(r['grad']>0 for r in x),dev_overlap=len(exposure&dev),held_overlap=len(exposure&held)))
write(tables/'supply.csv',supply);write(tables/'branches.csv',branch);write(tables/'timing.csv',timing)
print('SPLIT-TIME',init)
for a in ['H','B0','B1','C0','C1']:
    v=[i for i in timing if i['a']==a]
    print(a,len(v),v[-1])
for t in [3000,6000,9000,11000,12000,13000]:
    print(t,[[a,i['k'],i['safe'],i['acc']] for a in ['H','C0','C1'] for i in [max([i for i in timing if i['a']==a and i['budget']<=t],key=lambda i:i['k'])]])
