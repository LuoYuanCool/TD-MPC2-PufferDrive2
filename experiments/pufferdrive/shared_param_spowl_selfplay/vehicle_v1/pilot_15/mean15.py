"""Post-selection diagnostic. Replace only the first command by an equal teacher mean."""
import sys
from sim15 import *
name=sys.argv[1]
path=OUT/name
base=dict(np.load(OUT/'base'/f'{name}.npz'))
groups={}
for r in read(path/'candidates.csv'):
    if r['method'] not in ('single','multi') or r['y']!='0':continue
    d=groups.setdefault((int(r['idx']),int(r['start'])),{})
    # Keep the earliest ranked successful duration per distinct teacher.
    if r['teacher'] not in d or int(r['rank'])<int(d[r['teacher']]['rank']):d[r['teacher']]=r
tasks=[]
for (i,t),d in groups.items():
    if len(d)<2:continue
    a=np.array([[v['a0'],v['s0']] for v in d.values()],float)
    avg=a.mean(0)
    for v in d.values():
        tasks.append(dict(v,n_teacher=len(d),avg_acc=avg[0],avg_steer=avg[1],
                          accel_opposite=int(a[:,0].min()<-.2 and a[:,0].max()>.2),
                          steer_opposite=int(a[:,1].min()<-.2 and a[:,1].max()>.2)))
tasks.sort(key=lambda v:v['teacher'])
idx=np.array([int(v['idx']) for v in tasks])
start=np.array([int(v['start']) for v in tasks])
h=np.array([int(v['h']) for v in tasks])
teacher=np.array([TCH.index(v['teacher'])+2 for v in tasks])
tape=base['a'][idx]
tape[np.arange(len(idx)),start]=np.array([[v['avg_acc'],v['avg_steer']] for v in tasks])
ts=np.arange(90)
route=np.where(ts<=start[:,None],0,np.where(ts<(start+h)[:,None],teacher[:,None],1))
tr=simulate(tasks,load([name]+TCH),path,'avg_first',route,tape)
common(tr,idx,base,start+1)
write(path/'mean.csv',[dict(v,avg_y=y,avg_end=e) for v,y,e in zip(tasks,tr['y'],tr['end'])])
