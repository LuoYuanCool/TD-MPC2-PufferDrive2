"""Reproduce I's additional probe. Same commands for matched and short random controls."""
import sys
from sim15 import *
name,mode=sys.argv[1:3]
seed=int(name[1:])
path=OUT/name/mode
path.mkdir(exist_ok=True,parents=True)
base=dict(np.load(OUT/'base'/(name+'.npz')))
rows=read(OUT/'base'/(name+'.csv'))
ids=np.flatnonzero(base['y'])
models=load([name]+TCH)
plans={}
for i in ids:
    mid=int(rows[i]['map_id'])
    end=int(base['end'][i])
    rng=np.random.default_rng([seed,mid,0])
    ts=rng.permutation([0,end//3,max(0,end-12)])
    teachers=np.random.default_rng([15003,mid]).permutation(4)+2
    plans[i]=[(int(t),d,p,int(teachers[(k+j)%4]),rng.uniform(-1,1,2).astype('f'))
              for k,(d,p) in enumerate(zip([3,6,10,15],[30,6,40,15])) for j,t in enumerate(np.roll(ts,k))]
meta=[]
tracks=[]
def batch(tasks,tag):
    ids2=np.array([u[0] for u in tasks])
    ref=base['a'][ids2].copy()
    route=np.ones((len(tasks),90),np.int8)
    for j,(i,rank,m) in enumerate(tasks):
        t,d,p,k,a=plans[i][rank]
        h=d if m in ['random','hist'] else p
        route[j,:t]=0
        if m in ['hist','random','matched']:
            route[j,t:t+h]=0
            ref[j,t:t+h]=a
            if m=='hist' and t+h<90:route[j,t+h]=5
        else:
            route[j,t:t+h]=2 if m=='single' else k
    u=simulate([rows[i] for i in ids2],models,path,tag,route,ref)
    common(u,ids2,base,[plans[i][rank][0]+1 for i,rank,m in tasks])
    wins=[]
    for j,(i,rank,m) in enumerate(tasks):
        t,d,p,k,a=plans[i][rank]
        h=d if m in ['random','hist'] else p
        b=rows[i].copy()
        stop=u['end'][j]
        y=u['y'][j]
        if y==0:wins.append(i)
        change=np.any(u['a'][j,t:stop]!=base['a'][i,t:stop])
        assert change or (y==base['y'][i] and stop==base['end'][i])
        meta.append(dict(b,idx=i,orig=b.pop('y'),orig_end=b.pop('end'),method=m,rank=rank,
                         teacher=TCH[k-2] if m=='multi' else 'D300' if m=='single' else 'rand',
                         start=t,h=h,y=y,end=stop,changed=int(change),hand=int(stop>t+h+(m=='hist')),
                         a0=u['a'][j,t,0],s0=u['a'][j,t,1]))
        tracks.append(u['a'][j])
    return wins
if mode=='hist':
    remaining=ids.tolist()
    for r in range(12):
        solved=batch([(i,r,mode) for i in remaining],f'hist{r}')
        remaining=[i for i in remaining if i not in solved]
else:
    tasks=[(i,r,mode) for i in ids for r in range(12)]
    if mode=='multi':tasks.sort(key=lambda task:plans[task[0]][task[1]][3])
    if mode=='single':tasks=[u for u in tasks if plans[u[0]][u[1]][3]!=2]
    if mode=='matched':tasks=[u for u in tasks if plans[u[0]][u[1]][1]!=plans[u[0]][u[1]][2]]
    batch(tasks,mode)
write(path/'rows.csv',meta)
np.save(path/'actions.npy',np.stack(tracks))
print('done',name,mode,len(meta),len({r['idx'] for r in meta if r['y']==0}))
