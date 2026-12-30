"""Train-side attribution only; the autonomous rows never receive tape actions."""
from sim15 import *
import sys
name,arm=sys.argv[1:3]
path=OUT/name
r=read(path/'chosen.csv')
ref=dict(np.load(path/'ref.npz'))
n=len(r)
T=np.array([int(v['T']) for v in r])
s=np.array([int(v['start']) for v in r])
ix=np.arange(n)
tape=ref['a']
models=load([name])
ag=models[1]
ck=torch.load(path/(arm+'.pt'),map_location='cpu',weights_only=True)
assert ck['step']==2816 and ck['seed']==int(name[1:])
ag.model._pi.load_state_dict({k[4:]:v for k,v in ck['head'].items()})
base=simulate(r,models,path,arm+'_auto',1,record=True)
# Goal vectors are in the ego's local frame. Differences measure orientation
# and position together; speed is compared separately.
live=s<base['end']
delta=base['x'][ix,s]-ref['x'][ix,s]
gap=np.linalg.norm(delta[:,:2],axis=1)*200
rows=[]
def put(j,method,k,y,e):
    v=r[j]
    rows.append(dict(map_id=v['map_id'],scenario_id=v['scenario_id'],track_id=v['track_id'],
        teacher=v['teacher'],orig=v['orig'],arm=arm,start=s[j],T=T[j],method=method,k=k,
        y=y,end=e,entered=int(e>s[j]),hand=int(e>s[j]+k),goal_vector_gap=gap[j] if live[j] else '',
        speed_gap=abs(delta[j,2])*100 if live[j] else ''))
jobs=[]
for j in ix:
    y,e=base['y'][j],base['end'][j]
    put(j,'auto',0,y,e)
    if not s[j]:
        put(j,'exact',0,y,e)
    if not live[j]:put(j,'free',T[j],y,e)
    elif s[j]:jobs.append((j,'free',T[j]))
    for k in sorted({0,1,3,6,10,15,T[j]//2,T[j]}):
        if k<=T[j] and (k or s[j]):jobs.append((j,'exact',k))
i=np.array([j for j,b,k in jobs])
k=np.array([k for j,b,k in jobs])
free=np.array([b=='free' for j,b,k in jobs])
ts=np.arange(90)
route=((ts>=(s[i]+k)[:,None])|((ts<s[i,None])&free[:,None])).astype(int)
tr=simulate([r[j] for j in i],models,path,arm+'_handoff',route,tape[i])
for is_free,source in [(True,base),(False,ref)]:
    sel=free==is_free
    limit=s[i]+(0 if is_free else k)+1
    mask=sel[:,None]&(ts<np.minimum(limit,source['end'][i])[:,None])
    assert np.array_equal(tr['crc'][mask],source['crc'][i][mask])
for (j,b,h),y,e in zip(jobs,tr['y'],tr['end']):
    put(j,b,h,y,e)
    if not s[j] and h==T[j]:put(j,'free',h,y,e)
assert sum(z['method']=='free' for z in rows)==n
save(path/(arm+'_learn.npz'),dict(a=tr['a'],crc=tr['crc'],auto=base['a'],auto_crc=base['crc'],i=i,k=k,free=free))
write(path/(arm+'_learn.csv'),rows)
print('done',arm,'auto / entry / free / exact',[(tag,sum(v['y']==0 for v in rows if v['method']==tag and
      (v['k']==0 if mode==0 else v['k']==v['T']))) for tag,mode in [('auto',0),('exact',0),('free',1),('exact',1)]])
