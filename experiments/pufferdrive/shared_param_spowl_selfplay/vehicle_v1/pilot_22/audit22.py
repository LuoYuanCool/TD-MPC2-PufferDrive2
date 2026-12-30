"""Independent reconstruction from committed steps, event and simulator logs."""
from pathlib import Path
import json,csv,sys,hashlib,math,statistics,os
from collections import Counter,defaultdict
import numpy as np
import audit20
root=Path(__file__).resolve().parent
def H(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def J(p):return json.loads(Path(p).read_text())
def save(p,o):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
 t=p.with_suffix('.tmp');t.write_text(json.dumps(o,allow_nan=False,indent=1,default=lambda x:x.item()));t.replace(p)
def tab(p,rows):
 if not rows:return
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def read(p):return list(csv.DictReader(open(p)))
def flags(a):return a in ('U','UE'),a in ('E','UE')
def require(z,m):
 if not z:raise ValueError(m)
def valid(t):return t['impact']>max(5*t['noise'],1e-9) and 0<=t['noise']<=1e-6
def slot(k,a,rs):
 u,e=flags(a)
 require(all(r['mode']=='D' and r['experiment_id']==a and (r['enable_u'],r['enable_e'])==(u,e) and k<r['step']<=k+1000 and r['step']==r['merge'] for r in rs),'branch or prefix')
 ss=[r['step'] for r in rs];require(ss==sorted(set(ss)),'duplicate')
 ranking=[r for r in rs if 'ids' in r]
 require(12<=len(ranking)<=16 and all(valid(r) for r in ranking),'disconnected')
 require(all('axis' in r for r in ranking if 'g_rescue' in r),'axis absent')
 q=[r for r in rs if 'protect' in r]
 require([r['step'] for r in q]==(list(range(k+1,k+1001,16)) if e and k%16==0 else list(range(k+9,k+1001,16)) if e else []),'missed E clock')
 require(all(r['eager_e'] and r['protect']['maxdiff']<=2e-6 for r in q),'E bypass')
 require(any(r.get('ce_effect',0)>max(1e-9,5*r.get('ce_noise',1)) for r in ranking),'CE effect')
 if k==100000:require(ss[0]==k+1 and 'axis' in rs[0] and abs(rs[0]['axis']['du'])>1e-6,'first')
def future(c):
 mask=np.array([v=='1' for v in c['mask']]);T=c['T']
 require(len(mask)==T and np.array_equal(mask,(np.arange(T)>=c['t'])&(np.arange(T)<c['t']+c['L'])),'mask')
 for i in c['used']:require(0<=i<=T-4 and not mask[i+4:].any(),'future')
 for i in c['bad']:require(mask[i+4:].any(),'bad filter')
 require(len(c['used'])==len(c['kept'])+len(c['bad']),'conservation')
def axisok(z):
 return abs(z['du'])>1e-6 and z['gx']>0 and z['fixed']['grad']>0 and valid(z['fixed'])
def decade(a,C):
 u,e=flags(a)
 require(len(C)==10 and [x['k'] for x in C]==list(range(C[0]['k'],C[0]['k']+10000,1000)),'omitted cycle')
 if u:
  require(sum(r['U'] for r in C)>=40 and all(r['U'] for r in C) and len(set(m for r in C for m in r['um']))>=5,'inactive U')
  require(sum(r['ubetter'] for r in C)>0,'U no physical improvement')
 if e:
  require(sum(r['checks'] for r in C)==625,'clock')
  if any(r['risk'] for r in C):require(sum(r['real'] for r in C)>0,'sham E')
def audit(a,end):
 u,e=flags(a);d=root/a/'data';pool=set(J('split.json')['uniform'])
 st=np.fromfile(d/'steps.bin',dtype='4i4,4f4')
 assert len(st)>=end-100000
 ii=np.arange(100001,end+1)
 assert np.all(st['f0'][:len(ii)]==ii[:,None]) and np.isfinite(st['f1'][:len(ii)]).all()
 assert (st['f1'][:len(ii),:2]>0).all()
 ev=[json.loads(l) for l in open(d/'events.jsonl') if l.endswith('\n') and json.loads(l)['step']<=end]
 D=[];ud=[];ed=[];cycles=[];raw=[];follow=[];ranksteps=[]
 for k in range(100000,end,1000):
  v=J(d/f'{k}.json');rs=v['rows'];assert rs==ev[:len(rs)];ev=ev[len(rs):]
  slot(k,a,rs)
  path=root/v['packet'];info=J(path.with_suffix('.json'))
  assert path.parent.parent.name==('Common' if k==100000 else a)
  verify=audit20.cycle(k,rs,info,'D');assert verify==v['audit']
  cycles.append(verify);ranksteps.extend(verify['steps'])
  tr=J(path.with_suffix('.trace.json'));ce=J(path.with_suffix('.ce.json'))
  assert len(tr)==info['runs'] and len(ce)==info['ce_branches']
  assert all(r['m'] in pool for r in tr)
  excluded=set(sum((v for name,v in J('split.json').items() if name!='uniform'),[]))
  assert all(set(r.get('ce_maps',[]))<=set(range(10000))-excluded and set(r.get('keep_maps',[]))<=pool for r in rs)
  for c in ce:
   future(c);i,j=divmod(-c['uid']-1,3);t=tr[i+j*128]
   assert all(t[n]==c[n] for n in ('m','t','L','T','y')) and t['hash']==c['trace']
  assert sum(len(c['bad']) for c in ce)==info['illegal']==info['replaced']
  assert sum(len(c['used']) for c in ce)==info['original']==info['clean_w']
  ex=info['protect'] if e else {}
  assert ex.get('follow',0)<=24 and ex.get('short',0)<=48 and ex.get('repeat',0)<=24 and info['extra']<=2400
  assert not ex or all(t['m'] in pool for t in ex['autonomous']+ex['trace'])
  for w in ex.get('checks',[]):
   assert w['verified'] and w['win']!=w['fail'] and w['L'] in (1,3,6) and w['k']==k and w['sha']==info['sha']
   assert {w['win'],w['fail']}<={t['hash'] for t in ex['trace'] if t['kind']=='repeat'}
  pre=len(ud);preE=len(ed);stats=Counter();emaps=[]
  for r in rs:
   s=r['step']
   for f in r.get('follow',[]):follow.append(dict(step=s,**f))
   if 'axis' in r:
    z=r['axis'];m=z['m'];err=z['a'][0]-z['target'][0]
    assert z['id'] in r['ids'] and abs(err-z['du'])<3e-7 and m in pool
    ae=abs(z['after'][0]-z['target'][0]);da=abs(err)-ae
    ok=axisok(z)
    if u and abs(err)>.1 and z['old']==0:require(ok,'BCE error')
    if u and ok:emaps.append(m)
    stats.update(ubetter=int(da>1e-6),uworse=int(da< -1e-6))
    ud.append(dict(k=k,step=s,m=m,sid=z['id'],first=z['first'],sat=int(abs(err)>.1 and abs(z['a'][0])==1),large=int(abs(err)>.1),err=err,better=da,actual=int(ok),raw=z['raw'][0],after=z['raw_after'][0],sign=np.sign(err),steer=abs(z['a'][1]-z['target'][1])-abs(z['after'][1]-z['target'][1]),independent=abs(z['fixed']['a'][0]-z['target'][0])-ae,**{n:z[n] for n in ('du','old','factor','gx','gy','go','hx','hy','cos','m0','m1')},**{n:z[n]['impact'] for n in ('fixed','recap','old_fixed','old_recap')}))
   if 'protect' not in r:continue
   p=r['protect'];n=p['n'];assert p['maps']==[w['m'] for w in ex['checks']]
   take=bool(p['take']);effect=valid(p);assert take==effect
   A,N,W,P=[np.array(p[l]) for l in ['a0','no','wm','actor']]
   assert A.shape==N.shape==W.shape==P.shape==(16+n,2)
   stats.update(evidence=int(n>0),risk=int(p['active']>0),prop=p['prop'],take=int(take),effect=int(effect),states=n,bg=16)
   for side,step in [('allwm',W-A),('allpi',P-W),('no',N-A)]:
    for j in [0,1]:stats[side+str(j)]+=int((abs(step[:,j])>1).sum())
   if not n:continue
   y=np.array(p['target']);mask=np.array(p['axes'],bool)
   assert mask.sum()==p['active']
   if not mask.any():continue
   assert np.all((abs(N[:n]-y)>.04999)[mask])
   stats.update(real=int(take and p['post']<p['before']),remain=int(take and p['end']<p['before']))
   c=0
   for m,L in zip(p['maps'],p['lengths']):
    sl=slice(c,c+L);c+=L
    if not mask[sl].any():continue
    h=np.array(p['d'])[sl][0];h=h/np.linalg.norm(h)
    er=[np.mean(abs(v[sl]-y[sl])[mask[sl]]) for v in (A,N,W,P)]
    ed.append(dict(k=k,step=s,m=m,L=L,accepted=int(take),gain=er[1]-er[2],net=er[1]-er[3],impact=p['impact'],**dict(zip(('a0','no','wm','actor'),er)),**{'proj_'+j:float((v[sl][0]-y[sl][0])@h) for j,v in zip(('a0','no','wm','actor'),(A,N,W,P))}))
  C=dict(k=k,rank=len(verify['steps']),ce=verify['ordinary'],windows=verify['windows'],illegal=info['illegal'],replaced=info['replaced'],empty=info['empty_ce'],rescue=len(ud)-pre,U=len(emaps),um=emaps,
    checks=sum('protect' in r for r in rs),runs=info['runs'],steps=info['steps'],extra=info['extra'],extra_steps=info['extra_steps'],E_runs=sum(ex.get(f,0) for f in ['short','repeat','follow']),E_steps=ex.get('steps',0),seconds=info['seconds'],success=info['uniform_success'],guard=len(ex.get('checks',[])),expired=v['count']['expired'])
  C.update({key:stats[key] for key in ['ubetter','uworse','evidence','risk','prop','take','effect','real','remain','states','bg','allwm0','allpi0','no0','allwm1','allpi1','no1']})
  if u:require(C['U']>=1,'U outage')
  if e and D and any(not C[j] and not D[-1][j] for j in ('evidence','real')):
   C.update(recheck=dict(guards=C['guard'],actual=C['real'],reasons=dict(Counter(r['protect']['reason'] for r in rs if 'protect' in r)),maxdiff=max(r['protect']['maxdiff'] for r in rs if 'protect' in r)))
  D.append(C)
  if len(D)%10==0:
   decade(a,D[-10:]);raw.append(audit20.summary(cycles[-10:]))
 assert not ev
 assert max(np.diff([100000]+ranksteps+[end]))<=128
 d=Path('evidence')/a;d.mkdir(exist_ok=True,parents=True)
 for name,rr in [('cycle',D),('axis',ud),('protection',ed),('follow',follow)]:tab(d/f'{name}.csv',rr)
 save(d/'mechanism.json',dict(end=end,version=H(__file__),raw=raw,cycles=D,first=ranksteps[0],last=ranksteps[-1],passed=True))
 print('AUDIT22',a,end,len(ranksteps),len(ud),len(ed),flush=True)
 return D,ud,ed
if __name__=='__main__':audit(sys.argv[1],int(sys.argv[2]))
