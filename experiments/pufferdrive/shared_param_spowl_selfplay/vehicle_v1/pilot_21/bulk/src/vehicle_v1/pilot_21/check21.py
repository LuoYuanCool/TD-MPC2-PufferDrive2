"""Independent count from committed individual steps, original actor hashes and evidence records."""
import math,json,sys,csv,hashlib
from pathlib import Path
import numpy as np
from collections import Counter
from audit20 import require as need,cycle,summary,accepted,test as old_tests
R=Path(__file__).resolve().parent
def load(f):return json.loads(f.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def slots(k):
 a=list(range(k+1,k+1001,64));b=[i+1 for i in range(k,k+1000) if i%16==0]
 for t in a:
  if t not in b:b[b.index(t+8)]=t
 return a,b
def receipt(r):
 t=r['step']
 need(r['merge']==t and r['adam_pi']==t,'optimizer or graph skipped')
 need(not r.get('buffer_stale') and r.get('planned',0)==0,'stale buffer or assisted labels')
 need(r['entries']==int('g_rescue' in r),'unmatched segment')
 need(r['accepted']==(r['readout_change']>1e-9 and r['action_change']>1e-8),'false acceptance')
 a=np.array(r['actions'])
 need(a.shape==(4,16+r['guards']+r['entries'],2) and np.isfinite(a).all() and abs(a).max()<=1.000001,'actions')
 need(abs(np.linalg.norm(a[-1]-a[-2])-r['action_change'])<2e-6,'output mismatch')
 s=r['solve']
 need(s['norm']<=.25001 and s['after']<=s['before']+1e-8,'infeasible')
 if r['entries']:
  need(r['segment'] in r['ids'] and r['frames']==min(r['exit']-r['entry'],8),'wrong bridge')
  need(all(a<=.10001*b+1e-12 for a,b in zip(r['axis_applied'],r['axis_base'])) and r['rescue_applied']<=.10001*r['hidden_base']+1e-10,'clip')
  need(r['closer']==(r['accepted'] and r['distance0']-r['distance1']>1e-8),'false gain')
 if r['protect_effective']:need(r['protection_effect']>1e-9 and r['relief']>1e-7 and r['guards']>0,'protection')
def joint_cycle(k,rows,info,start):
 a,b=slots(k);j=[r for r in rows if r.get('joint')]
 need([r['step'] for r in j]==b,'joint schedule')
 need(info['legal_suffix'] and info['cover']['checked']>0 and info['credits'].get('protect',0)>0,'no search or assisted CE')
 need(not any(r.get('keep_n') or r.get('teacher_dist') for r in rows),'old auxiliaries')
 need(all(p['verified'] and p['autonomous'] and p['sha']==info['sha'] and p['k']==k and p['y'] and len(set(p['hashes']))==2 for p in info['guards']),'false guard')
 for r in j:
  receipt(r)
  need(r['guard_ids']==list(dict.fromkeys(r['guard_ids'])) and set(r['guard_ids'])<={g['m'] for g in info['guards']},'bad direction')
  if r['entries']:
   s=info['bridges'][r['segment']]
   need(s['verified'] and s['sha']==info['sha'] and s['k']==k and s['m']==r['mid'] and s['win']==0 and s['left'] and s['right'] and s['autonomous'] and s['r']>s['l'] and s['first']==0 if r['independent'] else
      s['verified'] and s['sha']==info['sha'] and s['k']==k and s['m']==r['mid'] and s['win']==0 and s['left'] and s['right'] and s['autonomous'] and s['r']>s['l'] and s['first']!=0,'unverified segment')
   need(r['entry']==s['l'] and r['exit']==s['r'] and r['seg_weight']==(1. if s['first']==0 else .25),'condition mix')
 if k==start:
  r=j[0]
  need(r['step']==k+1 and r['ce_effect']>1e-9 and r['impact']>1e-9 and r.get('closer') and r['rescue_effect']>1e-9 and r['hidden_action_diff']>0,'first')
 effective=[r for r in j if r.get('rescue_effect',0)>max(1.e-9,5*r.get('rescue_noise',0))]
 close=[r for r in j if r.get('closer')]
 need(effective and close,'only checks, no measurable effect')
 return dict(joint=len(j),entry=sum(r['entries'] for r in j),hidden=len(effective),corrections=sum(r['accepted'] for r in j),
    closer=len(close),directed=sum(r['guards']>0 for r in j),activated=sum(r['old_violations']>0 for r in j),
    protected=sum(r['protect_effective'] for r in j),guard_maps=len(info['guards']),guard_search=info['cover']['checked'],
    unexplored=not any(p['source']!='old' for p in info['proposals']),extra=info['extra'])
def decade(items,root):
 rs=[r for z in items for r in z['rows'] if r.get('rescue_effect',0)>max(1e-9,5*r.get('rescue_noise',0))]
 mp={r['mid'] for r in rs}
 infos=[load((root/z['packet']).with_suffix('.json')) for z in items]
 gp={p['m'] for v in infos for p in v['guards']}
 need(len(rs)>=80 and len(mp)>=20 and len(gp)>=20,('decade shortage',len(rs),len(mp),len(gp)))
 return dict(seg=len(rs),seg_maps=len(mp),guard_maps=len(gp),closer_maps=len({r['mid'] for r in rs if r['closer']}))
def audit(arm,end):
 full=arm in ('D','Formal');start=0 if arm=='Formal' else 100000
 path=R/arm/'data';ds=[];allrows=[];tot=Counter();pieces=[];steps=[];records=[];missing=0
 for k in range(start,end,1000):
  raw=load(path/f'{k}.json');rows=raw['rows'];pieces.append(raw)
  src=R/raw['packet'];need(src.parent.name=='pairs' and src.parent.parent.name==('zero' if not k else arm) and src.name==f'{k}.pt','packet location')
  info=load(src.with_suffix('.json'))
  need(info['legal_suffix'] and all(p['sha']==info['sha'] for p in info['pairs']),'version')
  c=cycle(k,rows,info,'C' if full else 'D')
  need(c==raw['audit'],'changed cycle')
  need(c['steps']==slots(k)[0] and c['first']==k+1 and c['last']==k+961,'missing slot')
  rr=[r for r in rows if r.get('ids')]
  busy=any(p['source']!='old' for p in info['proposals'])
  missing=0 if busy else missing+1
  need(missing<2,'no exploration')
  stat=joint_cycle(k,rows,info,start) if full else {}
  stat.update(rank=len(rr),runs=c['runs'],sim=c['sim_steps'],extra=c['extra'],ordinary=c['ordinary'],windows=c['windows'],graphs=c['graph'],added=info.get('added',0),added_steps=info.get('added_steps',0))
  tot.update(stat);records.append(dict(k=k,sha=info['sha'],first=c['first'],last=c['last'],**stat))
  allrows+=rows;steps+=c['steps']
  if (k+1000)%10000==0:
   d=summary([p['audit'] for p in pieces[-10:]])
   if full:d.update(decade(pieces[-10:],R))
   ds.append(d)
 ev=[json.loads(s) for s in (path/'events.jsonl').read_text().splitlines() if json.loads(s)['step']<=end]
 need(ev==allrows and len(set(steps))==len(steps) and max(np.diff(steps))<=128 and end-steps[-1]<=128,'ledger gap/repeated')
 need(tot['graphs']>0 and tot['graphs']<tot['rank'],'eager / captured evidence')
 if full:need(tot['joint']==(end-start)//16,'joint total')
 if end==350000:need(tot['rank']>=4200 and sum(t>250000 for t in steps)>=1200,'late')
 for title,data in [('cycles',records),('decades',ds)]:
  with (R/f'evidence/{arm}_{title}_{end}.csv').open('w') as f:
   w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
 res=dict(arm=arm,start=start,end=end,totals=dict(tot),first=steps[0],last=steps[-1],max_gap=int(max(np.diff(steps))),first_evidence=ev[0],events=sha(path/'events.jsonl'),decades=ds)
 (R/f'evidence/{arm}_audit_{end}.json').write_text(json.dumps(res,indent=2))
 print('AUDITED',arm,end,tot)
 return res
def test():
 old_tests()
 first=json.loads((R/'Twin/data/events.jsonl').read_text().splitlines()[0])
 receipt(first)
 for case,wrong in [('skipped',dict(adam_pi=0)),('no correction',dict(action_change=0.)),('mixed',dict(planned=1)),('stale',dict(buffer_stale=True)),('reset',dict(merge=1)),('forged',dict(segment='other')),('miss',dict(entries=0))]:
  try:receipt(dict(first,**wrong))
  except ValueError:print('REJECT',case)
  else:raise AssertionError(case)
 import csv
 lines=list(csv.reader((R/'schedule.csv').open()))[1:]
 assert len(lines)==350
 for i,row in enumerate(lines):
  a,b=slots(i*1000);assert set(a)<=set(b) and len(b)==int(row[6]) and int(row[0])==1000*i and a[-1]==int(row[3])
 assert sum(len(slots(i*1000)[1]) for i in range(350))==21875
 print('SCHEDULE_OK')
if __name__=='__main__':
 if sys.argv[1]=='test':test()
 else:audit(sys.argv[1],int(sys.argv[2]))
