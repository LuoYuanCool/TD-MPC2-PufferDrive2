from audit22 import *
from gate22 import boot,stats
arms=['D20','F','U','E']
if Path('scores/dev/UE/raw/120000.json').exists():arms.append('UE')
K=[110000,120000];out=Path('tables');out.mkdir(exist_ok=True)
key=lambda r:(int(r['map_id']),r['scenario_id'],int(r['track_id']))
def val(rows):
 r=sorted(rows,key=key)
 assert [key(a) for a in r]==ref
 return np.array([int(a['y']) for a in r])
ref=sorted(map(key,read('dev/D20/100000.csv')))
past=np.stack([val(read(f'dev/D20/{k}.csv')) for k in range(10000,100001,10000)],1)
S=(past[:,-3:]==0).all(1);L=(past[:,-2]==0)&(past[:,-1]!=0);N=(past!=0).all(1);O=~(S|L|N)
groups=dict(stable=S,lost=L,never=N,other=O,weak=O|N)
assert [int(g.sum()) for g in groups.values()]==[518,40,33,177,210]
def acc(x):return np.isin(x,[1,2])
def ci(d):
 lo,hi=boot(d);return [100*lo,100*hi]
scores=[];changes=[];strata=[];ranks=[];res=[]
for mode in ['raw','param']:
 results={}
 for a in arms:
  if a=='D20':
   params=read('evidence/param20.csv')
   data=[read(f'dev/D20/{k}.csv') if mode=='raw' else [r for r in params if int(r['k'])==k] for k in K]
  else:data=[stats(a,mode,k) for k in K]
  results[a]=Y=np.stack([val(t) for t in data],1)
  for k,x in zip(K+[0],[Y[:,0:1],Y[:,1:2],Y]):
   q=dict(a=a,mode=mode,k=k,n=x.size,ok=int((x==0).sum()),collision=int((x==1).sum()),offroad=int((x==2).sum()),acc=int(acc(x).sum()),timeout=int((x==3).sum()))
   scores.append(q)
   if k:continue
   for name,m in groups.items():
    y=x[m];g=(y==0);strata.append(dict(a=a,mode=mode,group=name,n=len(y),first=int(g[:,0].sum()),second=int(g[:,1].sum()),both=int(g.all(1).sum()),any=int(g.any(1).sum()),acc=int(acc(y).any(1).sum()),timeout=int((y==3).any(1).sum())))
 def compare(x,y,b,a,k):
  m=np.array([[np.sum((x==i)&(y==j)) for j in range(4)] for i in range(4)])
  g=(y==0).astype(int)-(x==0);d=acc(y).astype(int)-acc(x)
  lo,hi=ci(g.mean(1));l,r=ci(d.mean(1))
  changes.append(dict(mode=mode,ref=b,a=a,k=k,gain=m[1:,0].sum(),lost=m[0,1:].sum(),net=g.sum(),lo=lo,hi=hi,acc=d.sum(),alo=l,ahi=r,**{'y%d%d'%(i,j):m[i,j] for i in range(4) for j in range(4)}))
 for a,Y in results.items():
  if mode=='raw':compare(past[:,[-1]],Y[:,[0]],'parent',a,110000)
  compare(Y[:,[0]],Y[:,[1]],'previous',a,120000)
  for b in ('D20','F'):
   if a==b or a=='D20':continue
   X=results[b]
   for j,k in enumerate(K):compare(X[:,[j]],Y[:,[j]],b,a,k)
   compare(X,Y,b,a,0)
 for a,Y in results.items():
  for i,k in enumerate(ref):res.append(dict(arm=a,mode=mode,map_id=k[0],scenario_id=k[1],track_id=k[2],pre=past[i,-1],y110=Y[i,0],y120=Y[i,1]))
tab(out/'scores.csv',scores);tab(out/'changes.csv',changes);tab(out/'groups.csv',strata);tab(out/'paired.csv',res)
for a in arms:
 for k in K:
  for src in ('50000',f'{a}_{k}'):
   f=Path('diag')/a/f'{k}_diagnostic_{src}.csv'
   if not f.exists():continue
   rows=read(f)
   assert H(f)==J(f.with_suffix('.json'))['csv']
   for name in ('real_P','record_P','free_P'):
    t=[r for r in rows if r[name+'_good']!='']
    p=np.array([[float(r[name+'_'+i]) for i in ('good','bad')] for r in t])
    actual=np.array([[int(r['yg'])==0,int(r['yb'])==0] for r in t])
    rescue=np.array([r['side']=='rescue' for r in t]);better=p[:,0]>p[:,1]
    ranks.append(dict(a=a,k=k,src='old' if src=='50000' else 'current',value=name,n=len(t),rescue=rescue.sum(),hit=(better&rescue).sum(),bad=(~rescue).sum(),allow=((p[:,1]>p[:,0])&~rescue).sum(),ties=(p[:,1]==p[:,0]).sum(),brier=((p-[1.,0.])**2).mean(),current_brier=((p-actual)**2).mean(),still_flip=(actual[:,0]!=actual[:,1]).sum()))
tab(out/'values.csv',ranks)
pan=[];axis=[];evol=[];detail=[];budget=[];prot=[];length=[];ur=[]
for a in arms:
 for j in (K if a=='D20' else [109000,110000,119000,120000]):
  rows=stats(a,'panel',j)
  f=stats('F','panel',j)
  for name in ['saturated','ordinary','fragile','stable','other']:
   rr=[(r,b) for r,b in zip(rows,f) if r['group']==name]
   pan.append(dict(a=a,k=j,group=name,n=len(rr),maeu=np.mean([float(r['eu']) for r,b in rr]),maes=np.mean([float(r['es']) for r,b in rr]),escape=sum(abs(float(r['a']))<1 and float(r['eu'])<abs(np.tanh(float(r['u']))-float(r['tu']))-1e-6 for r,b in rr),ok=sum(int(r['y'])==0 for r,b in rr),acc=sum(int(r['y']) in [1,2] for r,b in rr),gain=sum(int(r['y'])==0 and int(b['y'])!=0 for r,b in rr),lost=sum(int(r['y'])!=0 and int(b['y'])==0 for r,b in rr),both=sum(int(r['y'])==int(b['y'])==0 for r,b in rr),still_help=sum(int(r['teach'])==0 and int(r['release'])>0 for r,b in rr),u_win=sum(float(r['eu'])<float(b['eu'])-1e-6 for r,b in rr),s_worse=sum(float(r['es'])>float(b['es'])+1e-6 for r,b in rr),u_win_s_worse=sum(float(r['eu'])<float(b['eu'])-1e-6 and float(r['es'])>float(b['es'])+1e-6 for r,b in rr)))
 if a=='D20':continue
 d=Path(a)/'data'
 rr=[json.loads(l) for l in open(d/'events.jsonl')]
 fl={(r['id'],r['start'],r['lag']):r for v in rr for r in v.get('follow',[])}
 for r in rr:
  if 'axis' not in r:continue
  z=r['axis'];t=r['step'];y=z['target'][0];err=abs(z['a'][0]-y)
  for lag in [0,64,1000]:
   later=fl.get((z['id'],t,lag))
   if lag and later is None:assert t+lag>120000;continue
   u=z['after'][0] if not lag else later['a'][0];new=z['raw_after'][0] if not lag else later['raw'][0]
   axis.append(dict(a=a,step=t,m=z['m'],lag=lag,sid=z['id'],first=z['first'],sat=abs(z['a'][0])==1 and err>.1,large=err>.1,actual=axisok(z),delta=err-abs(u-y),raw_gain=(z['raw'][0]-new)*np.sign(z['a'][0]-y),escape=abs(u)<1 and err>abs(u-y)+1e-6,conditional=z['conditional'],before=err,after=abs(u-y)))
 for ch,cond in [('rank',lambda r:'ids' in r),('CE',lambda r:'ce_g' in r),('axis',lambda r:'axis' in r and axisok(r['axis'])),('E',lambda r:r.get('protect',{}).get('impact',0)>1e-9)]:
  idx=[r['step'] for r in rr if cond(r)]
  if idx:detail.append(dict(a=a,channel=ch,n=len(idx),first=idx[0],last=idx[-1],gap=max(np.diff([100000]+idx+[120000]))))
 cv=J(f'evidence/{a}/mechanism.json')['cycles']
 cost={key:sum(r[key] for r in cv) for key in ('rank','ce','windows','illegal','replaced','empty','rescue','U','checks','runs','steps','extra','extra_steps','E_runs','E_steps','seconds','success','guard','risk','prop','take','effect','real','remain','states','bg','allwm0','allwm1','no0','no1','allpi0','allpi1')}
 budget.append(dict(a=a,**cost))
 for k in range(100000,120000,1000):
  p=J(d/f'{k}.json')['packet'];info=J(Path(p).with_suffix('.json'))
  q=J(Path(J(d/f'{k+1000}.json')['packet']).with_suffix('.json')) if k<119000 else None
  def autos(P):
   return {p['m']:p['y'] for p in J(Path(P).with_suffix('.trace.json')) if p['how']=='auto'}
  base=autos(J(d/f'{k+1000}.json')['packet']) if q else {}
  if q and a in ('E','UE'):base.update({v['m']:v['y'] for v in q['protect']['autonomous']})
  for z in info['pairs']:
   if z['side']=='rescue':
    ur.append(dict(a=a,k=k,m=z['m'],conditional=int(z['t']>z['entry']),source=z['source'],auto_next=base.get(z['m'],-1)))
  if a not in ('E','UE'):continue
  for r in info['protect']['trials']:length.append(dict(a=a,k=k,**r))
  for w in info['protect']['checks']:
   prot.append(dict(a=a,k=k,m=w['m'],kind=w['kind'],L=w['L'],next=base.get(w['m'],-1),layer=w['layer']))
 for group,fn in [('all',lambda r:True),('large',lambda r:r['large']),('sat',lambda r:r['sat'])]:
  for first in [0,1]:
   for lag in [0,64,1000]:
    b=[r for r in axis if r['a']==a and r['lag']==lag and (not first or r['first']) and fn(r)]
    if b:evol.append(dict(a=a,group=group,first=first,lag=lag,n=len(b),maps=len(set(r['m'] for r in b)),ind=sum(r['actual'] for r in b),closer=sum(r['delta']>1e-6 for r in b),worse=sum(r['delta']< -1e-6 for r in b),escape=sum(r['escape'] for r in b),improve=np.mean([r['delta'] for r in b]),raw=np.mean([r['raw_gain'] for r in b])))
for name,data in [('budget',budget),('panel',pan),('longitudinal',axis),('lags',evol),('evidence',detail),('short',length),('guard',prot),('rescue',ur)]:tab(out/(name+'.csv'),data)
print('tables',len(pan),len(ranks),len(axis))
