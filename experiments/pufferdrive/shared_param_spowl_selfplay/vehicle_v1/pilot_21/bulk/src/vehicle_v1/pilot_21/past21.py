"""Lock the common past, never read a post-fork outcome here."""
import json,collections,hashlib
from pathlib import Path
from cohorts17 import digest,read,key
R=Path(__file__).resolve().parent
old=R.parent/'pilot_20'
freq=collections.Counter();last={};recent={};early={}
for k in range(0,100000,1000):
 p=old/'bulk'/('D' if k else 'zero')/'pairs'/f'{k}.json'
 j=json.loads(p.read_text())
 hist=json.loads((old/f'D/data/{k}.json').read_text())
 assert j['k']==k and hist['rows'][0]['sha']==j['sha'] and set(hist['audit']['reuse'])=={a['id'] for a in j['pairs']}
 for a in j['pairs']:
  if a['side']=='rescue':freq[a['m']]+=1;last[a['m']]=k
 for r in json.loads(p.with_suffix('.trace.json').read_text()):
  if r['how']!='auto':continue
  m=r['m'];recent[m]=(recent.get(m,[])+[r['y']])[-5:]
  if r['y']==0:early.setdefault(m,k)
pool=set(json.loads((R/'split.json').read_text())['uniform'])
assert set(recent)<=pool
weak=sorted(m for m,y in recent.items() if m not in early or (y[-1] and len(y)>1))
out=dict(freq=freq,last=last,recent=recent,weak=weak,past_success=sorted(early))
(R/'evidence/past.json').write_text(json.dumps(out))
print('HISTORY',len(recent),len(weak),len(early),sum(freq.values()))
