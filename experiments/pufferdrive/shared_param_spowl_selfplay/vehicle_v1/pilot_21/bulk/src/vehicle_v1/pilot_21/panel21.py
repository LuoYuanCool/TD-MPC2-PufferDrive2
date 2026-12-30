"""Pilot21 descriptive paired tables. Counts remain separate from the validation gate."""
import json,csv,sys,itertools,math,collections
from pathlib import Path
from cohorts17 import read,write,key,digest
from locate import root as R,base
import numpy as np
out=R/'evidence'
def get(p):return json.loads(p.read_text())
def dump(name,x): (out/name).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item()))
def lines(p):return [json.loads(l) for l in p.read_text().splitlines()]
arms=['D20','A','D']
def acc(y):return (y==1)|(y==2)
def ys(a,k):
 p=R/'dev'/a/f'{k}.csv'
 r=read(p)
 assert list(map(key,r))==keys and digest(p)==get(p.with_suffix('.json'))['csv']
 return np.array([int(x['y']) for x in r])
keys=list(map(key,read(R/'eval/rosters/dev.csv')))
assert len(set(keys))==len(keys)==768
def vals(t):
 n=len(t);ct=np.bincount(t.ravel(),minlength=4)
 return dict(n=t.size,**{s+u:float(v/t.size) if u else int(v) for s,v in zip(['success','collision','road','timeout','accident'],[*ct,ct[1]+ct[2]]) for u in ('','_rate')})
def changes(x,y):
 assert x.shape==y.shape
 t=np.bincount((4*x+y).ravel(),minlength=16).reshape(4,4)
 return dict(n=x.size,retain=t[0,0],gain=t[1:,0].sum(),loss=t[0,1:].sum(),net=(y==0).sum()-(x==0).sum(),hurt=t[0,1:3].sum(),delay=t[0,3],net_accident=acc(y).sum()-acc(x).sum(),**{'y'+str(i)+str(j):t[i,j] for i,j in np.ndindex(4,4)})
def ci(v):
 r=np.random.default_rng(20261223)
 v=np.asarray(v,float)
 x=np.concatenate([v[r.integers(len(v),size=(125,len(v)))].mean(1) for _ in range(80)])
 return [v.mean(),*np.percentile(x,[2.5,97.5])]
def panel(end):
 nodes=list(range(110000,end+1,10000))
 past=np.stack([ys('D20',k) for k in range(10000,100001,10000)],1)
 ok=past==0;st=ok[:,-3:].all(1);lost=ok[:,-2]&~ok[:,-1];nv=~ok.any(1)
 groups=dict(stable=st,lost=lost,never=nv,other=~(st|lost|nv))
 assert [v.sum() for v in groups.values()]==[518,40,33,177]
 by={};b=[];c=[];g=[];m=[];budget=[];risk=[];weakdata=[];weakstat={};firm={};metrics={}
 for a in arms:
  allnodes=list(range(110000 if a=='D20' else 105000,end+1,10000 if a=='D20' else 5000))
  by[a]=np.stack([ys(a,k) for k in nodes],1)
  x=by[a]
  tot=collections.Counter()
  side=R.parent/'pilot_20/bulk/D/pairs' if a=='D20' else R/'bulk'/a/'pairs'
  folder=base(a)/'pilot_01/D/logs'
  tr={r['gradient_updates']:r for r in lines(folder/'training.jsonl')}
  info={k:get(side/f'{k}.json') for k in range(100000,end,1000)}
  for k,row in info.items():
    tot.update({s:row.get(s,0) for s in ['runs','extra','steps','extra_steps','added','added_steps','seconds','verified','rescue']})
    if k+1000 in allnodes:
     node=k+1000;v=ys(a,node)
     b.append(dict(a=a,node=node,**vals(v)))
     budget.append(dict(a=a,node=node,combined=tot['steps']+node-100000,**tot))
  b.append(dict(a=a,node='all',**vals(x)))
  q=0
  for i,k in enumerate(nodes):
    p=tr[k];v=p['pid_post'];e=p['metrics'];d=p['grad_diag']
    assert v['n']==k-100000
    risk.append(dict(a=a,k=k,zero=10000-(v['active']-q),lambda_eff=e['lambda_eff'],obs=e['p_obs'],pred_P=e['pred_P'],J_P=e['J_P'],P_safe=e['p_safe'],
      raw_grad=d['safety_full'],applied=d['safety_applied'],rl=d['reward_applied'],cos=d['cos_selected'],adam=d['adam_step'],actual=acc(x[:,i]).sum(),success=(x[:,i]==0).sum(),train_s=p['train_seconds'],ck_s=p['checkpoint_seconds'],wall_s=p['wall_seconds'],stamp=p['timestamp']))
    q=v['active']
    c.append(dict(comparison=a+'-previous',node=k,**changes(x[:,i-1] if i else past[:,-1],x[:,i])))
  for label,z in groups.items():
    y=x[z]
    g.append(dict(a=a,group=label,maps=len(y),ever=(y==0).any(1).sum(),all_ok=(y==0).all(1).sum(),
        last_three=(y[:,-3:]==0).all(1).sum() if len(nodes)>=3 else None,any_crash=acc(y).any(1).sum(),any_timeout=(y==3).any(1).sum(),
        ok_then_lost=((y[:,1:]!=0)&(y[:,:-1]==0)).any(1).sum(),end_ok=(y[:,-1]==0).sum(),**vals(y)))
  for i,ix in enumerate(keys):
    m.append(dict(map_id=ix[0],scenario_id=ix[1],track_id=ix[2],group=next(k for k,z in groups.items() if z[i]),a=a,
         **{str(j):v for j,v in zip(range(10000,100001,10000),past[i])},**{str(j):v for j,v in zip(nodes,x[i])}))
  metrics[a]=dict(success=(x==0).mean(1),accident=acc(x).mean(1),stable_hurt=st&acc(x).any(1),
                new=(groups['other']|nv)&(x[:,-3:]==0).all(1),lost=((x[:,:-1]==0)&(x[:,1:]!=0)).any(1))
  firm[a]=dict(minimum=int((x==0).sum(0).min()),success=int((x==0).sum()),accident=int(acc(x).sum()),gain=int(metrics[a]['new'].sum()),hurt=int(metrics[a]['stable_hurt'].sum()))
 contrasts={}
 for a,ref in [('D','D20'),('D','A'),('A','D20')]:
    label=a+'-'+ref
    x,y=by[ref],by[a]
    for j,k in enumerate(nodes):
        c.append(dict(comparison=label,node=k,**changes(x[:,j],y[:,j])))
    c.append(dict(comparison=label,node='all',**changes(x,y)))
    contrasts[label]={u:ci((v.astype(float)-metrics[ref][u])*(100 if u in ('success','accident') else 768)) for u,v in metrics[a].items()}
 if end<140000:
    for a in arms:firm[a].pop('gain')
    for entry in contrasts.values():entry.pop('new')
 for name,data in [('development',b),('changes',c),('groups',g),('panel',m),('budget',budget),('risk',risk)]:
    write(out/f'{name}_{end}.csv',data)
 match=[]
 for a in ['A','D20']:
    for k in nodes:
        cost=lambda b,j:next(r['combined'] for r in budget if r['a']==b and r['node']==j)
        target=min(cost('D',k),cost(a,k))
        u,v=[max(r['node'] for r in budget if r['a']==z and r['combined']<=target) for z in (a,'D')]
        match.append(dict(reference=a,k=k,ratio=cost('D',k)/cost(a,k),ref_node=u,d_node=v,ref_sim=cost(a,u),d_sim=cost('D',v),**changes(ys(a,u),ys('D',v))))
 write(out/f'cost_match_{end}.csv',match)
 dump(f'contrast_{end}.json',dict(groups=firm,paired=contrasts))
 print('PANEL',end,firm,contrasts)
 if end==140000:
    lock=get(R/'stage1_gate.json')
    for a in arms:assert all(lock['stats'][a][s]==int(v) for s,v in firm[a].items())
    for a in ['A','D20']:
        for u,v in lock['dev_diff'][a].items():
            assert np.allclose(v,contrasts['D-'+a][{'gain':'new','hurt':'stable_hurt'}.get(u,u)])
if __name__=='__main__':panel(int(sys.argv[1]))
