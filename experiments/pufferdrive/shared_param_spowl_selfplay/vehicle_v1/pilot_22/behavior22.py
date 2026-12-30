from audit22 import *
from gate22 import boot,stats
arms=['F','U','E']+(['UE'] if Path('scores/dev/UE/panel/120000.csv').exists() else [])
dest=Path('tables');dest.mkdir(exist_ok=True)
cost=[];rows=[];effect=[];stage=[]
for a in arms:
 rr=[json.loads(l) for l in open(Path(a)/'data/events.jsonl')]
 rr=[x for x in rr if x['step']<=120000]
 checks=[x for x in rr if 'protect' in x]
 acts=[x for x in rr if 'axis' in x]
 q=J('evidence/'+a+'/mechanism.json')['cycles'][:20]
 for k in range(100000,120000,1000):
  info=J(Path(J(Path(a)/'data'/f'{k}.json')['packet']).with_suffix('.json'))
  er=info.get('protect',{}) if 'E' in a else {}
  cost.append(dict(a=a,k=k,world_updates=1000,regular=info['runs']-info['extra'],extra=info['extra'],steps=info['steps'],seconds=info['seconds']-info['protect'].get('seconds',0),short=er.get('short',0),recheck=er.get('repeat',0),follow=er.get('follow',0),etime=er.get('seconds',0),esteps=er.get('steps',0),shared=int(k==100000)))
 for start,end in [(100000,110000),(110000,120000),(100000,120000)]:
  sl=[c for c in q if start<=c['k']<end]
  assert len(sl)==(end-start)//1000
  attr={n:sum(c[n] for c in sl) for n in ('rank','ce','checks','real','remain','risk','prop','guard','U','states','bg','no0','allwm0','allpi0','no1','allwm1','allpi1')}
  dec=[r for r in rr if start<r['step']<=end and 'ids' in r]
  e=[r['protect'] for r in checks if start<r['step']<=end]
  ar=[r['axis'] for r in acts if start<r['step']<=end]
  stage.append(dict(a=a,start=start,end=end,**attr,ratio=np.median([t['ratio'] for t in dec]),mx=max(t['ratio'] for t in dec),maps=len({r['m'] for r in ar if axisok(r)}),increase=sum(axisok(r) and r['du']<0 for r in ar),decrease=sum(axisok(r) and r['du']>0 for r in ar),zero_derivative=sum(abs(r['du'])>.1 and r['old']==0 for r in ar),maxdiff=max([p['maxdiff'] for p in e]+[0]),noise=max(t['noise'] for t in dec)))
 for side in ('fixed','recap','old_fixed','old_recap'):
  for g in ('all','sat','sat_first'):
   u=[x['axis'] for x in acts]
   if g!='all':u=[z for z in u if abs(z['du'])>.1 and abs(z['a'][0])==1]
   if g.endswith('first'):u=[z for z in u if z['first']]
   rawchange=[(z[side]['raw'][0]-z['raw_after'][0])*np.sign(z['du']) for z in u]
   change=[abs(z[side]['a'][0]-z['target'][0])-abs(z['after'][0]-z['target'][0]) for z in u]
   effect.append(dict(a=a,off=side,group=g,n=len(u),maps=len({r['m'] for r in u}),changed=sum(valid(z[side]) for z in u),raw_help=sum(i>1e-6 for i in rawchange),raw_hurt=sum(i< -1e-6 for i in rawchange),act_help=sum(i>1e-6 for i in change),act_hurt=sum(i< -1e-6 for i in change),mean_mae_gain=np.mean(change),median_impact=np.median([z[side]['impact'] for z in u])))
 if not checks:continue
 for kind in ('all','accept'):
  er=[r['protect'] for r in checks if kind=='all' or r['protect']['take']]
  dic=defaultdict(list);sums=Counter()
  for p in er:
   A,N,W,P=[np.array(p[name]) for name in ('a0','no','wm','actor')]
   for name,v in [('no',N-A),('wm',W-A),('pi',P-W),('end',P-A)]:
    for ix in range(2):
     sums[name+str(ix)+'_bg']+=int((abs(v[-16:,ix])>1).sum())
     sums[name+str(ix)+'_guard']+=int((abs(v[:-16,ix])>1).sum())
   if not p['active']:continue
   c=0
   for m,L in zip(p['maps'],p['lengths']):
    sl=slice(c,c+L);c+=L
    mask=np.array(p['axes'])[sl]
    if not mask.any():continue
    y=np.array(p['target'])[sl]
    v=[np.mean(abs(x[sl]-y)[mask]) for x in (N,W,P)]
    dic[m].append([v[0]-v[1],v[0]-v[2]])
  gains=np.array([np.mean(v,axis=0) for v in dic.values()])
  rows.append(dict(a=a,kind=kind,checks=len(er),maps=len(dic),guard=sum(p['n'] for p in er),background=len(er)*16,wm=gains[:,0].mean(),end=gains[:,1].mean(),pos_maps=int((gains[:,1]>1e-6).sum()),neg_maps=int((gains[:,1]< -1e-6).sum()),wm_ci=boot(gains[:,0]),end_ci=boot(gains[:,1]),**sums))
tab(dest/'ablation.csv',effect);tab(dest/'background.csv',rows);tab(dest/'stages.csv',stage);tab(dest/'cost.csv',cost)
print('behavior',len(cost),len(stage),len(effect))
